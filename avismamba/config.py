"""Model and fine-tuning profiles. Class 0 is the violent class."""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Config:
    archive: bool = False
    size: int = 224
    frames: int = 64
    mel_bins: int = 128
    patch: int = 16
    width: int = 576
    depth: int = 32
    rank: int = 8
    alpha: float = 2.0
    hidden: int = 128
    gate: bool = True
    steer_dt: bool = True
    adaptive_loss: bool = True
    min_weight: float = 0.05
    drop_path: float = 0.4
    accumulation: int = 4


PAPER = Config()
PROFILES = {
    "paper": PAPER,
    "dvd": replace(PAPER, archive=True, size=256, drop_path=0.1, accumulation=8),
    "ntu": replace(PAPER, archive=True, gate=False, steer_dt=False, adaptive_loss=False),
}


def get_config(profile: str) -> Config:
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile {profile!r}. Choose from {tuple(PROFILES)}.")
    return PROFILES[profile]
