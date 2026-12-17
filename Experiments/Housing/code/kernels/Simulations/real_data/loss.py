"""Original DDPM denoising loss from ddpm_memorization.py."""
import numpy as np
import torch

@torch.no_grad()
def epsilon_losses(model, matrix, location, scale, alpha_bars, *, draws, seed,
                   batch_size=4096, steps=None):
    """Return [noise draw, timestep, record] MSE, averaged over model coordinates.

    Every record gets every selected timestep. Fresh Gaussian noise is drawn for
    each evaluation; only the saved TRAINING transformation is applied to test.
    A private RNG leaves training/global random streams untouched.
    """
    device = alpha_bars.device
    data = torch.as_tensor((matrix - location) / scale, dtype=torch.float32, device=device)
    if steps is None:
        steps = np.arange(len(alpha_bars))
    steps = np.asarray(steps, dtype=int)
    rng = torch.Generator(device=device).manual_seed(seed)
    losses = np.empty((draws, len(steps), len(data)), dtype=np.float32)
    was_training = model.training
    model.eval()
    try:
        # Flatten timestep x record to avoid thousands of small GPU calls.
        for draw in range(draws):
            output = losses[draw].reshape(-1)
            for start in range(0, len(steps) * len(data), batch_size):
                flat = torch.arange(start, min(start + batch_size, len(output)), device=device)
                timestep = torch.as_tensor(steps, device=device)[flat // len(data)]
                clean = data[flat % len(data)]
                noise = torch.randn(clean.shape, generator=rng, device=device)
                alpha = alpha_bars[timestep, None]
                noisy = alpha.sqrt() * clean + (1 - alpha).sqrt() * noise
                loss = ((model(noisy, timestep) - noise) ** 2).mean(1)
                output[start:start + len(flat)] = loss.cpu().numpy()
    finally:
        model.train(was_training)
    if not np.isfinite(losses).all():
        raise ValueError("nonfinite diagnostic loss")
    return losses
