"""Generators for the five-variable California Housing experiment."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Protocol

import numpy as np
import torch
from sklearn.mixture import GaussianMixture
from torch import nn

from Simulations.plm.family6_ddpm import (
    DIFFUSION_STEPS,
    HIDDEN_LAYERS,
    HIDDEN_WIDTH,
    PUBLICATION_ADAM_UPDATES,
    PUBLICATION_BATCH_SIZE,
    PUBLICATION_LEARNING_RATE,
    VARIANCE_END,
    VARIANCE_START,
)

from .data import TabularSample
from .nuisance import NuisanceSettings, make_nuisance_learner


class FittedGenerator(Protocol):
    def generate(self, size: int, seed: int) -> TabularSample: ...


@dataclass(frozen=True)
class GeneratorSettings:
    kernel_coordinate_sd_ddof: int = 0
    gmm_standardization_ddof: int = 0
    gmm_init_params: str = "kmeans"
    gmm_n_init: int = 3
    gmm_tolerance: float = 1.0e-3
    gmm_covariance_regularization: float = 1.0e-6
    gmm_max_iterations: int = 300
    conditional_z_bandwidth: float = 0.01
    conditional_z_noise: str = "Gaussian"
    conditional_reflection: str = "triangle-wave reflection into [0,1]"


@dataclass
class KernelGenerator:
    matrix: np.ndarray
    sigma: float
    scales: np.ndarray

    def generate(self, size: int, seed: int) -> TabularSample:
        rng = np.random.default_rng(seed)
        selected = rng.integers(0, self.matrix.shape[0], size=size)
        values = self.matrix[selected] + rng.normal(size=(size, 5)) * self.sigma * self.scales
        return TabularSample.from_matrix_xy_z(values)


def fit_kernel_generator(
    sample: TabularSample, sigma: float, settings: GeneratorSettings
) -> KernelGenerator:
    matrix = sample.matrix_xy_z()
    return KernelGenerator(
        matrix,
        sigma,
        np.std(matrix, axis=0, ddof=settings.kernel_coordinate_sd_ddof),
    )


@dataclass
class GmmGenerator:
    model: GaussianMixture
    location: np.ndarray
    scale: np.ndarray

    def generate(self, size: int, seed: int) -> TabularSample:
        rng = np.random.default_rng(seed)
        component = rng.choice(self.model.n_components, size=size, p=self.model.weights_)
        standardized = np.empty((size, 5))
        for index in range(self.model.n_components):
            rows = np.flatnonzero(component == index)
            if rows.size:
                standardized[rows] = rng.multivariate_normal(
                    self.model.means_[index], self.model.covariances_[index], rows.size
                )
        return TabularSample.from_matrix_xy_z(standardized * self.scale + self.location)


def fit_gmm_generator(
    sample: TabularSample, seed: int, settings: GeneratorSettings
) -> GmmGenerator:
    matrix = sample.matrix_xy_z()
    location = np.mean(matrix, axis=0)
    scale = np.std(matrix, axis=0, ddof=settings.gmm_standardization_ddof)
    standardized = (matrix - location) / scale
    model = GaussianMixture(
        n_components=10,
        covariance_type="full",
        init_params=settings.gmm_init_params,
        n_init=settings.gmm_n_init,
        tol=settings.gmm_tolerance,
        reg_covar=settings.gmm_covariance_regularization,
        max_iter=settings.gmm_max_iterations,
        random_state=seed,
    ).fit(standardized)
    return GmmGenerator(model, location, scale)


@dataclass
class ConditionalResidualGenerator:
    training_z: np.ndarray
    model_x: object
    model_y: object
    residual_x: np.ndarray
    residual_y: np.ndarray
    joint: bool
    bandwidth: float

    def generate(self, size: int, seed: int) -> TabularSample:
        rng = np.random.default_rng(seed)
        selected_z = rng.integers(0, self.training_z.shape[0], size=size)
        raw_z = self.training_z[selected_z] + rng.normal(
            scale=self.bandwidth, size=(size, 3)
        )
        z = 1.0 - np.abs(np.mod(raw_z, 2.0) - 1.0)
        if self.joint:
            selected = rng.integers(0, self.residual_x.size, size=size)
            residual_x = self.residual_x[selected]
            residual_y = self.residual_y[selected]
        else:
            residual_x = self.residual_x[
                rng.integers(0, self.residual_x.size, size=size)
            ]
            residual_y = self.residual_y[
                rng.integers(0, self.residual_y.size, size=size)
            ]
        return TabularSample(
            self.model_x.predict(z) + residual_x,
            self.model_y.predict(z) + residual_y,
            z,
        )


def fit_conditional_generator(
    sample: TabularSample,
    *,
    joint: bool,
    seed: int,
    nuisance_settings: NuisanceSettings,
    generator_settings: GeneratorSettings,
) -> ConditionalResidualGenerator:
    model_x = make_nuisance_learner(
        "hist_gradient_boosting", nuisance_settings, seed + 1
    ).fit(sample.z, sample.x)
    model_y = make_nuisance_learner(
        "hist_gradient_boosting", nuisance_settings, seed + 2
    ).fit(sample.z, sample.y)
    return ConditionalResidualGenerator(
        sample.z.copy(),
        model_x,
        model_y,
        sample.x - model_x.predict(sample.z),
        sample.y - model_y.predict(sample.z),
        joint,
        generator_settings.conditional_z_bandwidth,
    )


@dataclass(frozen=True)
class DdpmSettings:
    time_embedding_dimension: int = 32
    time_embedding_max_frequency: float = 1_000.0
    prediction_target: str = "epsilon"
    weight_initialization: str = "Xavier uniform weights; zero biases"
    adam_betas: tuple[float, float] = (0.9, 0.999)
    adam_epsilon: float = 1.0e-8
    adam_weight_decay: float = 0.0
    adam_amsgrad: bool = False
    cosine_decay: str = "half-cosine from multiplier 1 at update 0 to 0 at final update"
    reverse_variance: str = "posterior"
    sampling_algorithm: str = "ancestral DDPM"
    sampling_initialization: str = "standard Gaussian"
    denoised_transform: str = "identity; no clipping"
    standardization: str = "training means and ddof=0 coordinate SDs"
    optimization_updates: int = PUBLICATION_ADAM_UPDATES
    device: str = "cpu"
    dtype: str = "float32"
    use_amp: bool = False
    compile_model: bool = False
    float32_matmul_precision: str | None = None


class _TimeEmbedding(nn.Module):
    def __init__(self, dimension: int, maximum_frequency: float):
        super().__init__()
        self.dimension = dimension
        frequencies = torch.exp(
            torch.linspace(0.0, np.log(maximum_frequency), dimension // 2)
        )
        self.register_buffer("frequencies", frequencies)

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        scaled = timestep.float() / float(DIFFUSION_STEPS - 1)
        angles = 2.0 * torch.pi * scaled[:, None] * self.frequencies[None, :]
        return torch.cat((torch.sin(angles), torch.cos(angles)), dim=1)


class _FiveDimensionalDenoiser(nn.Module):
    def __init__(self, settings: DdpmSettings):
        super().__init__()
        self.embedding = _TimeEmbedding(
            settings.time_embedding_dimension, settings.time_embedding_max_frequency
        )
        layers: list[nn.Module] = []
        width = 5 + settings.time_embedding_dimension
        for _ in range(HIDDEN_LAYERS):
            layers.extend((nn.Linear(width, HIDDEN_WIDTH), nn.SiLU()))
            width = HIDDEN_WIDTH
        layers.append(nn.Linear(HIDDEN_WIDTH, 5))
        self.network = nn.Sequential(*layers)

    def forward(self, values: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        return self.network(torch.cat((values, self.embedding(timestep)), dim=1))


@dataclass
class DdpmGenerator:
    model: nn.Module
    location: np.ndarray
    scale: np.ndarray
    betas: torch.Tensor
    alpha_bars: torch.Tensor
    settings: DdpmSettings
    training_losses: list[float]

    @torch.no_grad()
    def generate(self, size: int, seed: int) -> TabularSample:
        device = torch.device(self.settings.device)
        generator = torch.Generator(device=device).manual_seed(seed)
        current = torch.randn((size, 5), generator=generator, device=device)
        alphas = 1.0 - self.betas
        for step in range(DIFFUSION_STEPS - 1, -1, -1):
            timestep = torch.full((size,), step, device=device, dtype=torch.long)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=self.settings.use_amp,
            ):
                epsilon = self.model(current, timestep)
            alpha_bar = self.alpha_bars[step]
            x0 = (current - torch.sqrt(1.0 - alpha_bar) * epsilon) / torch.sqrt(alpha_bar)
            previous = self.alpha_bars[step - 1] if step else torch.ones((), device=device)
            beta = self.betas[step]
            mean = (
                torch.sqrt(previous) * beta / (1.0 - alpha_bar) * x0
                + torch.sqrt(alphas[step]) * (1.0 - previous) / (1.0 - alpha_bar) * current
            )
            if step:
                variance = beta * (1.0 - previous) / (1.0 - alpha_bar)
                current = mean + torch.sqrt(variance) * torch.randn(
                    current.shape, generator=generator, device=device
                )
            else:
                current = mean
        if not torch.all(torch.isfinite(current)):
            raise ValueError("DDPM sampling produced nonfinite values")
        matrix = current.cpu().numpy() * self.scale + self.location
        return TabularSample.from_matrix_xy_z(matrix)


def fit_ddpm_generator(
    sample: TabularSample, seed: int, settings: DdpmSettings, *, denoiser_factory=None
) -> DdpmGenerator:
    if settings.prediction_target != "epsilon":
        raise ValueError("this configured experiment uses the explicitly recorded epsilon target")
    device = torch.device(settings.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if settings.use_amp and device.type != "cuda":
        raise ValueError("float16 AMP is supported only when device='cuda'")
    if settings.float32_matmul_precision is not None:
        torch.set_float32_matmul_precision(settings.float32_matmul_precision)
    matrix = sample.matrix_xy_z()
    location = np.mean(matrix, axis=0)
    scale = np.std(matrix, axis=0, ddof=0)
    data = torch.as_tensor((matrix - location) / scale, dtype=torch.float32, device=device)
    fork_devices = [] if device.type == "cpu" else [device.index or 0]
    with torch.random.fork_rng(devices=fork_devices):
        torch.manual_seed(seed)
        model = (_FiveDimensionalDenoiser(settings) if denoiser_factory is None
                 else denoiser_factory(settings)).to(device)
        for module in model.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
    if settings.compile_model:
        model = torch.compile(model)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=PUBLICATION_LEARNING_RATE,
        betas=settings.adam_betas, eps=settings.adam_epsilon,
        weight_decay=settings.adam_weight_decay, amsgrad=settings.adam_amsgrad,
    )
    betas = torch.linspace(VARIANCE_START, VARIANCE_END, DIFFUSION_STEPS, device=device)
    alpha_bars = torch.cumprod(1.0 - betas, dim=0)
    rng = torch.Generator(device=device).manual_seed(seed)
    loss_tensors: list[torch.Tensor] = []
    scaler = torch.amp.GradScaler("cuda", enabled=settings.use_amp)
    model.train()
    for update in range(settings.optimization_updates):
        denominator = max(1, settings.optimization_updates - 1)
        multiplier = 0.5 * (1.0 + np.cos(np.pi * update / denominator))
        for group in optimizer.param_groups:
            group["lr"] = PUBLICATION_LEARNING_RATE * multiplier
        indices = torch.randint(
            data.shape[0], (PUBLICATION_BATCH_SIZE,), generator=rng, device=device
        )
        timestep = torch.randint(
            DIFFUSION_STEPS, (PUBLICATION_BATCH_SIZE,), generator=rng, device=device
        )
        clean = data[indices]
        noise = torch.randn(clean.shape, generator=rng, device=device)
        alpha_bar = alpha_bars[timestep, None]
        noisy = torch.sqrt(alpha_bar) * clean + torch.sqrt(1.0 - alpha_bar) * noise
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=settings.use_amp,
        ):
            loss = torch.mean((model(noisy, timestep) - noise) ** 2)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        loss_tensors.append(loss.detach())
    stacked_losses = torch.stack(loss_tensors)
    if not torch.all(torch.isfinite(stacked_losses)):
        raise ValueError("DDPM training produced a nonfinite loss")
    losses = stacked_losses.cpu().tolist()
    return DdpmGenerator(model.eval(), location, scale, betas, alpha_bars, settings, losses)


def generator_configuration_json(
    settings: GeneratorSettings, ddpm: DdpmSettings
) -> dict[str, object]:
    return {
        "shared": asdict(settings),
        "ddpm": asdict(ddpm),
        "ddpm_fixed_architecture": {
            "data_dimension": 5,
            "hidden_layers": HIDDEN_LAYERS,
            "hidden_width": HIDDEN_WIDTH,
            "activation": "SiLU",
            "diffusion_steps": DIFFUSION_STEPS,
            "variance_schedule": [VARIANCE_START, VARIANCE_END],
            "batch_size": PUBLICATION_BATCH_SIZE,
            "base_learning_rate": PUBLICATION_LEARNING_RATE,
        },
    }
