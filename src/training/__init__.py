"""Training engine and dataset infrastructure for DA-MUSIC."""

from .dataset import SyntheticDataset, sample_angles
from .trainer import DAMusicTrainer, resolve_device

__all__ = [
    "SyntheticDataset",
    "sample_angles",
    "DAMusicTrainer",
    "resolve_device",
]
