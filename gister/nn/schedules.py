"""Learning-rate and flow-time schedules."""

import math


def warmup_cosine(step: int, total_steps: int, warmup_steps: int = 500, floor: float = 0.1) -> float:
    """LR multiplier: linear warm-up, then cosine decay to `floor` at `total_steps`."""
    warm = min(1.0, (step + 1) / warmup_steps)
    progress = min(1.0, step / max(1, total_steps))
    return warm * max(floor, 0.5 * (1 + math.cos(math.pi * progress)))


def flow_time_shift(u: float, shift: float):
    """Map uniform time u to flow time (data at t = 1). shift > 1 spends more of the steps near noise, as in SD3
    and RAE for high-dimensional latents. Works on floats and tensors."""
    sigma = 1 - u
    return 1 - shift * sigma / (1 + (shift - 1) * sigma)
