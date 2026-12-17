"""Fully parameterized DDPM for Simulation Family 6.

Only quantities explicitly fixed by ``main.tex`` are constants here.  Every
other convention enters through a required argument; this module intentionally
does not define a publication configuration.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Callable, Literal

import numpy as np
import torch
from torch import nn

from .family6_dgp import ContinuousSample


DATA_DIMENSION = 3
HIDDEN_LAYERS = 3
HIDDEN_WIDTH = 128
DIFFUSION_STEPS = 200
VARIANCE_START = 1.0e-4
VARIANCE_END = 2.0e-2
PUBLICATION_ADAM_UPDATES = 5_000
PUBLICATION_LEARNING_RATE = 2.0e-3
PUBLICATION_BATCH_SIZE = 512

PredictionParameterization = Literal["epsilon", "x0", "v"]
ReverseVarianceConvention = Literal["posterior", "forward_beta"]
SamplingAlgorithm = Literal["ddpm_ancestral"]

TimeEmbeddingFactory = Callable[[], nn.Module]
WeightInitializer = Callable[[nn.Module], None]
LearningRateMultiplier = Callable[[int, int], float]
BatchIndexSampler = Callable[
    [int, int, torch.Generator, torch.device], torch.Tensor
]
TimestepSampler = Callable[
    [int, int, torch.Generator, torch.device], torch.Tensor
]
NoiseSampler = Callable[
    [tuple[int, ...], torch.Generator, torch.device, torch.dtype], torch.Tensor
]
LossFunction = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
GradientTransform = Callable[[nn.Module], None]
SamplingInitializer = Callable[
    [tuple[int, ...], torch.Generator, torch.device, torch.dtype], torch.Tensor
]
DenoisedDataTransform = Callable[[torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class DataStandardization:
    """Caller-supplied forward and inverse data transformations."""

    transform: Callable[[np.ndarray], np.ndarray]
    inverse_transform: Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class AdamSettings:
    """Every Adam argument not fixed by the manuscript's learning rate."""

    betas: tuple[float, float]
    epsilon: float
    weight_decay: float
    amsgrad: bool
    foreach: bool | None
    maximize: bool
    capturable: bool
    differentiable: bool
    fused: bool | None


class DenoisingMlp(nn.Module):
    """The stated three-hidden-layer width-128 SiLU denoiser."""

    def __init__(self, time_embedding: nn.Module, time_embedding_dimension: int):
        super().__init__()
        if time_embedding_dimension < 1:
            raise ValueError("time_embedding_dimension must be positive")
        self.time_embedding = time_embedding
        layers: list[nn.Module] = []
        input_width = DATA_DIMENSION + time_embedding_dimension
        for _ in range(HIDDEN_LAYERS):
            layers.extend((nn.Linear(input_width, HIDDEN_WIDTH), nn.SiLU()))
            input_width = HIDDEN_WIDTH
        layers.append(nn.Linear(HIDDEN_WIDTH, DATA_DIMENSION))
        self.network = nn.Sequential(*layers)

    def forward(self, noisy_data: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        embedded = self.time_embedding(timestep)
        if embedded.ndim != 2 or embedded.shape[0] != noisy_data.shape[0]:
            raise ValueError("time embedding must return a batch-by-features tensor")
        return self.network(torch.cat((noisy_data, embedded), dim=1))


@dataclass
class FittedDdpm:
    model: nn.Module
    standardization: DataStandardization
    prediction_parameterization: PredictionParameterization
    betas: torch.Tensor
    alpha_bars: torch.Tensor
    device: torch.device
    dtype: torch.dtype
    training_losses: list[float]
    use_amp: bool
    initialization_seconds: float
    training_seconds: float

    def generate(
        self,
        size: int,
        *,
        sampling_algorithm: SamplingAlgorithm,
        reverse_variance_convention: ReverseVarianceConvention,
        sampling_initializer: SamplingInitializer,
        reverse_noise_sampler: NoiseSampler,
        denoised_data_transform: DenoisedDataTransform,
        random_seed: int,
    ) -> ContinuousSample:
        """Generate records with every unstated sampling choice explicit."""

        if size < 1:
            raise ValueError("size must be positive")
        if sampling_algorithm != "ddpm_ancestral":
            raise ValueError("the implemented sampling algorithm is 'ddpm_ancestral'")
        generator = torch.Generator(device=self.device).manual_seed(random_seed)
        standardized = _sample_ancestral(
            fitted=self,
            size=size,
            reverse_variance_convention=reverse_variance_convention,
            sampling_initializer=sampling_initializer,
            reverse_noise_sampler=reverse_noise_sampler,
            denoised_data_transform=denoised_data_transform,
            generator=generator,
        )
        if not torch.all(torch.isfinite(standardized)):
            raise ValueError("DDPM sampling produced nonfinite values")
        matrix = self.standardization.inverse_transform(
            standardized.detach().cpu().numpy()
        )
        matrix = np.asarray(matrix, dtype=float)
        if matrix.shape != (size, DATA_DIMENSION):
            raise ValueError("inverse standardization returned an invalid shape")
        return ContinuousSample.from_matrix_xyz(matrix)


def linear_variance_schedule(
    *, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """The manuscript's 200-step linear schedule from 1e-4 to .02."""

    return torch.linspace(
        VARIANCE_START, VARIANCE_END, DIFFUSION_STEPS, device=device, dtype=dtype
    )


def _training_target(
    parameterization: PredictionParameterization,
    clean: torch.Tensor,
    noise: torch.Tensor,
    alpha_bar: torch.Tensor,
) -> torch.Tensor:
    if parameterization == "epsilon":
        return noise
    if parameterization == "x0":
        return clean
    if parameterization == "v":
        return torch.sqrt(alpha_bar) * noise - torch.sqrt(1.0 - alpha_bar) * clean
    raise ValueError("prediction_parameterization must be 'epsilon', 'x0', or 'v'")


def _prediction_to_x0(
    parameterization: PredictionParameterization,
    noisy: torch.Tensor,
    prediction: torch.Tensor,
    alpha_bar: torch.Tensor,
) -> torch.Tensor:
    if parameterization == "epsilon":
        return (noisy - torch.sqrt(1.0 - alpha_bar) * prediction) / torch.sqrt(
            alpha_bar
        )
    if parameterization == "x0":
        return prediction
    if parameterization == "v":
        return torch.sqrt(alpha_bar) * noisy - torch.sqrt(1.0 - alpha_bar) * prediction
    raise ValueError("prediction_parameterization must be 'epsilon', 'x0', or 'v'")


def fit_ddpm(
    real_sample: ContinuousSample,
    *,
    standardization: DataStandardization,
    time_embedding_factory: TimeEmbeddingFactory,
    time_embedding_dimension: int,
    prediction_parameterization: PredictionParameterization,
    weight_initializer: WeightInitializer,
    adam_settings: AdamSettings,
    cosine_decay_multiplier: LearningRateMultiplier,
    batch_index_sampler: BatchIndexSampler,
    timestep_sampler: TimestepSampler,
    training_noise_sampler: NoiseSampler,
    loss_function: LossFunction,
    gradient_transform: GradientTransform,
    random_seed: int,
    optimization_updates: int,
    device: str | torch.device,
    dtype: torch.dtype,
    use_amp: bool = False,
    compile_model: bool = False,
    float32_matmul_precision: Literal["highest", "high", "medium"] | None = None,
) -> FittedDdpm:
    """Train a DDPM with fixed manuscript architecture and explicit conventions.

    Publication use must pass ``optimization_updates=5000``.  The update count
    remains an argument solely so a separately labeled smoke test can be small.
    """

    if optimization_updates < 1:
        raise ValueError("optimization_updates must be positive")
    torch_device = torch.device(device)
    if torch_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if use_amp and torch_device.type != "cuda":
        raise ValueError("float16 AMP is supported only when device='cuda'")
    if float32_matmul_precision is not None:
        torch.set_float32_matmul_precision(float32_matmul_precision)

    def synchronize() -> None:
        if torch_device.type == "cuda":
            torch.cuda.synchronize(torch_device)

    synchronize()
    initialization_started = time.perf_counter()
    matrix = np.asarray(
        standardization.transform(real_sample.matrix_xyz()), dtype=np.float64
    )
    if matrix.shape != (real_sample.x.size, DATA_DIMENSION):
        raise ValueError("standardization transform returned an invalid shape")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("standardized training data must be finite")
    training_data = torch.as_tensor(matrix, device=torch_device, dtype=dtype)

    # Isolate initialization from unrelated torch RNG use while honoring the
    # caller-supplied seed and initializer.
    fork_devices = [] if torch_device.type == "cpu" else [torch_device.index or 0]
    with torch.random.fork_rng(devices=fork_devices):
        torch.manual_seed(random_seed)
        time_embedding = time_embedding_factory().to(device=torch_device, dtype=dtype)
        model = DenoisingMlp(time_embedding, time_embedding_dimension).to(
            device=torch_device, dtype=dtype
        )
        model.apply(weight_initializer)
    if compile_model:
        model = torch.compile(model)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=PUBLICATION_LEARNING_RATE,
        betas=adam_settings.betas,
        eps=adam_settings.epsilon,
        weight_decay=adam_settings.weight_decay,
        amsgrad=adam_settings.amsgrad,
        foreach=adam_settings.foreach,
        maximize=adam_settings.maximize,
        capturable=adam_settings.capturable,
        differentiable=adam_settings.differentiable,
        fused=adam_settings.fused,
    )
    betas = linear_variance_schedule(device=torch_device, dtype=dtype)
    alphas = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)
    generator = torch.Generator(device=torch_device).manual_seed(random_seed)
    loss_tensors: list[torch.Tensor] = []
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    model.train()
    synchronize()
    initialization_seconds = time.perf_counter() - initialization_started
    training_started = time.perf_counter()

    for update in range(optimization_updates):
        multiplier = float(cosine_decay_multiplier(update, optimization_updates))
        if not np.isfinite(multiplier) or multiplier < 0.0:
            raise ValueError("cosine_decay_multiplier must return a finite nonnegative value")
        for group in optimizer.param_groups:
            group["lr"] = PUBLICATION_LEARNING_RATE * multiplier

        indices = batch_index_sampler(
            training_data.shape[0], PUBLICATION_BATCH_SIZE, generator, torch_device
        )
        indices = torch.as_tensor(indices, device=torch_device, dtype=torch.long)
        if indices.shape != (PUBLICATION_BATCH_SIZE,):
            raise ValueError("batch_index_sampler must return exactly 512 indices")
        timesteps = timestep_sampler(
            PUBLICATION_BATCH_SIZE, DIFFUSION_STEPS, generator, torch_device
        )
        timesteps = torch.as_tensor(timesteps, device=torch_device, dtype=torch.long)
        if timesteps.shape != (PUBLICATION_BATCH_SIZE,) or torch.any(
            (timesteps < 0) | (timesteps >= DIFFUSION_STEPS)
        ):
            raise ValueError("timestep_sampler returned invalid timesteps")
        clean = training_data[indices]
        noise = training_noise_sampler(
            tuple(clean.shape), generator, torch_device, dtype
        )
        noise = torch.as_tensor(noise, device=torch_device, dtype=dtype)
        if noise.shape != clean.shape:
            raise ValueError("training_noise_sampler returned an invalid shape")
        alpha_bar = alpha_bars[timesteps].unsqueeze(1)
        noisy = torch.sqrt(alpha_bar) * clean + torch.sqrt(1.0 - alpha_bar) * noise
        target = _training_target(
            prediction_parameterization, clean, noise, alpha_bar
        )

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=torch_device.type, dtype=torch.float16, enabled=use_amp
        ):
            prediction = model(noisy, timesteps)
            loss = loss_function(prediction, target)
        if loss.ndim != 0:
            raise ValueError("loss_function must return one scalar tensor")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        gradient_transform(model)
        scaler.step(optimizer)
        scaler.update()
        loss_tensors.append(loss.detach())

    synchronize()
    training_seconds = time.perf_counter() - training_started
    stacked_losses = torch.stack(loss_tensors)
    if not torch.all(torch.isfinite(stacked_losses)):
        raise ValueError("DDPM training produced a nonfinite loss")
    losses = stacked_losses.cpu().tolist()

    return FittedDdpm(
        model=model.eval(),
        standardization=standardization,
        prediction_parameterization=prediction_parameterization,
        betas=betas,
        alpha_bars=alpha_bars,
        device=torch_device,
        dtype=dtype,
        training_losses=losses,
        use_amp=use_amp,
        initialization_seconds=initialization_seconds,
        training_seconds=training_seconds,
    )


@torch.no_grad()
def _sample_ancestral(
    *,
    fitted: FittedDdpm,
    size: int,
    reverse_variance_convention: ReverseVarianceConvention,
    sampling_initializer: SamplingInitializer,
    reverse_noise_sampler: NoiseSampler,
    denoised_data_transform: DenoisedDataTransform,
    generator: torch.Generator,
) -> torch.Tensor:
    if reverse_variance_convention not in {"posterior", "forward_beta"}:
        raise ValueError(
            "reverse_variance_convention must be 'posterior' or 'forward_beta'"
        )
    shape = (size, DATA_DIMENSION)
    current = sampling_initializer(
        shape, generator, fitted.device, fitted.dtype
    )
    current = torch.as_tensor(current, device=fitted.device, dtype=fitted.dtype)
    if current.shape != shape or not torch.all(torch.isfinite(current)):
        raise ValueError("sampling_initializer returned an invalid tensor")

    alphas = 1.0 - fitted.betas
    for step in range(DIFFUSION_STEPS - 1, -1, -1):
        timestep = torch.full(
            (size,), step, device=fitted.device, dtype=torch.long
        )
        with torch.autocast(
            device_type=fitted.device.type,
            dtype=torch.float16,
            enabled=fitted.use_amp,
        ):
            prediction = fitted.model(current, timestep)
        alpha_bar_t = fitted.alpha_bars[step]
        x0 = _prediction_to_x0(
            fitted.prediction_parameterization, current, prediction, alpha_bar_t
        )
        x0 = denoised_data_transform(x0)
        if x0.shape != current.shape:
            raise ValueError("denoised_data_transform returned an invalid tensor")
        alpha_bar_previous = (
            fitted.alpha_bars[step - 1]
            if step > 0
            else torch.ones((), device=fitted.device, dtype=fitted.dtype)
        )
        beta_t = fitted.betas[step]
        alpha_t = alphas[step]
        denominator = 1.0 - alpha_bar_t
        mean = (
            torch.sqrt(alpha_bar_previous) * beta_t / denominator * x0
            + torch.sqrt(alpha_t)
            * (1.0 - alpha_bar_previous)
            / denominator
            * current
        )
        if step == 0:
            current = mean
            continue
        variance = (
            beta_t * (1.0 - alpha_bar_previous) / denominator
            if reverse_variance_convention == "posterior"
            else beta_t
        )
        noise = reverse_noise_sampler(
            shape, generator, fitted.device, fitted.dtype
        )
        noise = torch.as_tensor(noise, device=fitted.device, dtype=fitted.dtype)
        if noise.shape != shape:
            raise ValueError("reverse_noise_sampler returned an invalid shape")
        current = mean + torch.sqrt(variance) * noise
    return current
