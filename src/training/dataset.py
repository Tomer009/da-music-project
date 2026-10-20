"""Synthetic Dataset and DataLoader infrastructure for DA-MUSIC.

Provides:
- `SyntheticDataset`: PyTorch `Dataset` supporting both on-the-fly streaming synthesis
  and fixed pre-generated/cached datasets on disk or in memory.
- Seamless integration with `NarrowbandGenerator` and `BroadbandGenerator`.
- Deterministic train/val/test splits with seed offsets for perfect reproducibility.
- Custom `collate_fn` producing structured `SignalBatch` objects.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Union, Sequence, Tuple, Dict, Any, Literal
import numpy as np
import torch
from torch.utils.data import Dataset

from src.arrays.base import BaseArray
from src.arrays.ula import UniformLinearArray
from src.signals.base import BaseSignalGenerator, SignalBatch
from src.signals.narrowband import NarrowbandGenerator
from src.signals.broadband import BroadbandGenerator


def sample_angles(
    num_sources: int,
    angular_range: Tuple[float, float] = (-math.pi / 2.0, math.pi / 2.0),
    min_separation: Optional[float] = None,
    rng: Optional[np.random.Generator] = None,
    max_retries: int = 200,
) -> torch.Tensor:
    """Samples source directions of arrival (DoAs) within a specified angular sector.

    Parameters
    ----------
    num_sources : int
        Number of source angles $D$ to sample.
    angular_range : Tuple[float, float], default=(-pi/2, pi/2)
        Angular aperture bounds $(-\\theta_{\\max}, \\theta_{\\max})$ in radians.
    min_separation : Optional[float], default=None
        Minimum angular distance between any pair of sources in radians.
    rng : Optional[np.random.Generator], default=None
        NumPy random generator for reproducibility.
    max_retries : int, default=200
        Maximum rejection-sampling attempts before deterministic grid fallback.

    Returns
    -------
    angles : torch.Tensor
        Sampled angles tensor of shape `(num_sources,)` in radians, float32.
    """
    if rng is None:
        rng = np.random.default_rng()

    low, high = angular_range
    if high <= low:
        raise ValueError(f"Invalid angular_range: high ({high}) must be > low ({low}).")

    if num_sources == 1 or min_separation is None or min_separation <= 0:
        raw = rng.uniform(low, high, size=num_sources)
        return torch.tensor(raw, dtype=torch.float32)

    # Rejection sampling with min_separation constraint
    for _ in range(max_retries):
        raw = rng.uniform(low, high, size=num_sources)
        raw_sorted = np.sort(raw)
        if np.min(np.diff(raw_sorted)) >= min_separation:
            return torch.tensor(raw_sorted, dtype=torch.float32)

    # Deterministic fallback: jittered equispaced grid
    total_span = high - low
    safe_step = min(min_separation, total_span / (num_sources + 1))
    grid = np.linspace(low + safe_step / 2.0, high - safe_step / 2.0, num_sources)
    jitter = rng.uniform(-safe_step * 0.25, safe_step * 0.25, size=num_sources)
    fallback = np.clip(grid + jitter, low, high)
    return torch.tensor(np.sort(fallback), dtype=torch.float32)


class SyntheticDataset(Dataset):
    """Synthetic array signal dataset for DA-MUSIC training and evaluation.

    Supports:
    1. **On-the-fly streaming generation**: Continuously synthesizes array measurements
       for infinite data diversity and deep model generalization.
    2. **Fixed cached mode**: Pre-generates and caches dataset in memory or on disk (.pt),
       accelerating training throughput for standard benchmarks.
    3. **Deterministic splits**: Uses seed offsets (`train`, `val`, `test`) to guarantee
       exact reproducibility without data leakage.

    Parameters
    ----------
    generator : Optional[BaseSignalGenerator], default=None
        Pre-instantiated signal generator. If None, instantiates a generator using `array`.
    array : Optional[BaseArray], default=None
        Sensor array geometry. If None and generator is None, defaults to `UniformLinearArray(num_sensors=8)`.
    generator_type : Literal["narrowband", "broadband"], default="narrowband"
        Type of signal generator to instantiate if `generator` is not provided.
    num_samples : int, default=1000
        Number of dataset samples (or virtual epoch length in streaming mode).
    num_sources : Union[int, Sequence[int]], default=2
        Number of incident signal sources $D$. If a sequence, random $D$ is selected per sample.
    num_snapshots : int, default=200
        Number of temporal snapshots $T$.
    snr_db : Union[float, Tuple[float, float], Sequence[float]], default=10.0
        Signal-to-noise ratio in decibels. Can be a constant float, a uniform range `(min_snr, max_snr)`,
        or a discrete set of SNRs.
    coherent : bool, default=False
        Whether incident sources are fully coherent ($S_d(t) = \\alpha_d S_1(t)$).
    angular_range : Tuple[float, float], default=(-math.pi / 2.0, math.pi / 2.0)
        Angular domain bounds in radians.
    min_separation_deg : Optional[float], default=None
        Minimum angular separation between sources in degrees.
    split : Optional[Literal["train", "val", "test"]], default=None
        Split identifier applied to determine seed offset.
    seed : int, default=42
        Base seed for pseudorandom number generation.
    streaming : bool, default=False
        If True, samples are generated dynamically without deterministic index hashing.
    cached : bool, default=False
        If True, pre-generates and stores all samples in memory (or disk if `cache_path` is given).
    cache_path : Optional[Union[str, Path]], default=None
        Optional path to save/load pre-generated dataset tensors.
    generator_kwargs : Optional[Dict[str, Any]], default=None
        Additional keyword arguments forwarded to `generator.generate(...)`.
    """

    def __init__(
        self,
        generator: Optional[BaseSignalGenerator] = None,
        array: Optional[BaseArray] = None,
        generator_type: Literal["narrowband", "broadband"] = "narrowband",
        num_samples: int = 1000,
        num_sources: Union[int, Sequence[int]] = 2,
        num_snapshots: int = 200,
        snr_db: Union[float, Tuple[float, float], Sequence[float]] = 10.0,
        coherent: bool = False,
        angular_range: Tuple[float, float] = (-math.pi / 2.0, math.pi / 2.0),
        min_separation_deg: Optional[float] = None,
        split: Optional[Literal["train", "val", "test"]] = None,
        seed: int = 42,
        streaming: bool = False,
        cached: bool = False,
        cache_path: Optional[Union[str, Path]] = None,
        generator_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()

        # Resolve array geometry
        if array is None:
            if generator is not None:
                self.array = generator.array
            else:
                self.array = UniformLinearArray(num_sensors=8)
        else:
            self.array = array

        # Resolve generator
        if generator is not None:
            self.generator = generator
        elif generator_type == "narrowband":
            self.generator = NarrowbandGenerator(array=self.array)
        elif generator_type == "broadband":
            self.generator = BroadbandGenerator(array=self.array)
        else:
            raise ValueError(f"Unknown generator_type '{generator_type}'. Expected 'narrowband' or 'broadband'.")

        self.num_samples = int(num_samples)
        if isinstance(num_sources, (list, tuple)):
            self.num_sources_candidates = list(num_sources)
            self.is_variable_sources = True
            self.fixed_num_sources = None
        else:
            self.fixed_num_sources = int(num_sources)
            self.num_sources_candidates = [self.fixed_num_sources]
            self.is_variable_sources = False

        self.num_snapshots = int(num_snapshots)
        self.snr_db = snr_db
        self.coherent = bool(coherent)
        self.angular_range = angular_range
        self.min_separation_rad = (
            math.radians(min_separation_deg) if min_separation_deg is not None else None
        )
        self.split = split
        self.seed = int(seed)
        self.streaming = bool(streaming)
        self.cached = bool(cached) or (cache_path is not None)
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self.generator_kwargs = generator_kwargs or {}

        # Determine split seed offset for guaranteed zero-leakage determinism
        split_offsets = {"train": 0, "val": 1_000_000, "test": 2_000_000}
        self.split_offset = split_offsets.get(split, 0) if split else 0
        self.base_seed = self.seed + self.split_offset

        # Cached tensors storage
        self._cached_data: Optional[Dict[str, torch.Tensor]] = None

        if self.cached:
            self._initialize_cache()

    def _sample_snr(self, rng: np.random.Generator) -> float:
        """Samples SNR value according to configuration."""
        if isinstance(self.snr_db, (int, float)):
            return float(self.snr_db)
        elif isinstance(self.snr_db, tuple) and len(self.snr_db) == 2:
            return float(rng.uniform(self.snr_db[0], self.snr_db[1]))
        elif isinstance(self.snr_db, (list, tuple)):
            return float(rng.choice(self.snr_db))
        else:
            return 10.0

    def _sample_num_sources(self, rng: np.random.Generator) -> int:
        """Samples number of sources D."""
        if self.fixed_num_sources is not None:
            return self.fixed_num_sources
        return int(rng.choice(self.num_sources_candidates))

    def _generate_single(self, sample_idx: int) -> Dict[str, Any]:
        """Synthesizes a single data instance."""
        if self.streaming:
            rng = np.random.default_rng()
            gen_seed = None
        else:
            seed_val = (self.base_seed + sample_idx) % (2**32 - 1)
            rng = np.random.default_rng(seed_val)
            gen_seed = seed_val

        d = self._sample_num_sources(rng)
        snr = self._sample_snr(rng)
        angles = sample_angles(
            num_sources=d,
            angular_range=self.angular_range,
            min_separation=self.min_separation_rad,
            rng=rng,
        )

        batch = self.generator.generate(
            angles=angles.unsqueeze(0),
            num_snapshots=self.num_snapshots,
            snr_db=snr,
            coherent=self.coherent,
            seed=gen_seed,
            **self.generator_kwargs,
        )

        # Squeeze batch dimension for single dataset item
        item = {
            "X": batch.X.squeeze(0),                  # (M, T) complex
            "angles": batch.angles.squeeze(0),        # (D,) float
            "num_sources": d,                         # int
            "snr_db": snr,                            # float
        }
        if batch.R_sample is not None:
            item["R_sample"] = batch.R_sample.squeeze(0)
        if batch.R_true is not None:
            item["R_true"] = batch.R_true.squeeze(0)

        return item

    def _initialize_cache(self) -> None:
        """Initializes cached dataset from disk or pre-generates into memory."""
        if self.cache_path is not None and self.cache_path.is_file():
            # Load precomputed dataset
            loaded = torch.load(self.cache_path, weights_only=False)
            self._cached_data = loaded
            self.num_samples = len(loaded["X"])
            return

        # Pre-generate all samples in memory
        all_X = []
        all_angles = []
        all_num_sources = []
        all_snr = []

        # If D is uniform, batch synthesis is significantly faster
        if not self.is_variable_sources and isinstance(self.generator, NarrowbandGenerator):
            rng = np.random.default_rng(self.base_seed)
            d = self.fixed_num_sources
            chunk_size = min(500, self.num_samples)
            for start in range(0, self.num_samples, chunk_size):
                curr_size = min(chunk_size, self.num_samples - start)
                angles_list = [
                    sample_angles(
                        num_sources=d,
                        angular_range=self.angular_range,
                        min_separation=self.min_separation_rad,
                        rng=rng,
                    )
                    for _ in range(curr_size)
                ]
                angles_batch = torch.stack(angles_list, dim=0)  # (curr_size, D)
                snrs = [self._sample_snr(rng) for _ in range(curr_size)]
                snr_tensor = torch.tensor(snrs, dtype=torch.float32)

                chunk_batch = self.generator.generate(
                    angles=angles_batch,
                    num_snapshots=self.num_snapshots,
                    snr_db=snr_tensor,
                    coherent=self.coherent,
                    seed=(self.base_seed + start) % (2**32 - 1),
                    **self.generator_kwargs,
                )

                all_X.append(chunk_batch.X)
                all_angles.append(chunk_batch.angles)
                all_num_sources.extend([d] * curr_size)
                all_snr.extend(snrs)

            stacked_X = torch.cat(all_X, dim=0).cpu()
            stacked_angles = torch.cat(all_angles, dim=0).cpu()
        else:
            # Item-by-item fallback for variable D or complex broadband scenarios
            max_d = max(self.num_sources_candidates)
            for i in range(self.num_samples):
                item = self._generate_single(i)
                all_X.append(item["X"].cpu())
                all_num_sources.append(item["num_sources"])
                all_snr.append(item["snr_db"])

                # Pad angles if variable D
                ang = item["angles"].cpu()
                if len(ang) < max_d:
                    pad = torch.full((max_d - len(ang),), float("nan"), dtype=ang.dtype, device=ang.device)
                    ang = torch.cat([ang, pad], dim=0)
                all_angles.append(ang)

            stacked_X = torch.stack(all_X, dim=0).cpu()
            stacked_angles = torch.stack(all_angles, dim=0).cpu()

        self._cached_data = {
            "X": stacked_X,
            "angles": stacked_angles,
            "num_sources": torch.tensor(all_num_sources, dtype=torch.int64),
            "snr_db": torch.tensor(all_snr, dtype=torch.float32),
        }

        # Optionally save to disk cache
        if self.cache_path is not None:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(self._cached_data, self.cache_path)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if idx < 0 or idx >= self.num_samples:
            raise IndexError(f"Index {idx} out of bounds for dataset of length {self.num_samples}.")

        if self._cached_data is not None:
            angles_t = self._cached_data["angles"][idx]
            d = int(self._cached_data["num_sources"][idx].item())
            # Unpad angles if needed
            valid_angles = angles_t[:d] if torch.isnan(angles_t).any() else angles_t
            return {
                "X": self._cached_data["X"][idx],
                "angles": valid_angles,
                "num_sources": d,
                "snr_db": float(self._cached_data["snr_db"][idx].item()),
            }

        return self._generate_single(idx)

    @staticmethod
    def collate_fn(batch_items: Sequence[Dict[str, Any]]) -> SignalBatch:
        """Collates a list of dataset sample dicts into a structured `SignalBatch`.

        Parameters
        ----------
        batch_items : Sequence[Dict[str, Any]]
            List of individual items returned by `__getitem__`.

        Returns
        -------
        signal_batch : SignalBatch
            Batched array measurement and ground truth dataclass.
        """
        X_list = [item["X"] for item in batch_items]
        angles_list = [item["angles"] for item in batch_items]
        d_list = [item["num_sources"] for item in batch_items]
        snr_list = [item["snr_db"] for item in batch_items]

        X_batch = torch.stack(X_list, dim=0)
        snr_batch = torch.tensor(snr_list, dtype=torch.float32)

        # Check if D is uniform
        d_set = set(d_list)
        if len(d_set) == 1:
            angles_batch = torch.stack(angles_list, dim=0)
        else:
            # Pad with NaN to max_d
            max_d = max(d_list)
            padded_angles = []
            for ang in angles_list:
                if len(ang) < max_d:
                    pad = torch.full((max_d - len(ang),), float("nan"), dtype=ang.dtype, device=ang.device)
                    padded_angles.append(torch.cat([ang, pad], dim=0))
                else:
                    padded_angles.append(ang)
            angles_batch = torch.stack(padded_angles, dim=0)

        metadata = {
            "num_sources": torch.tensor(d_list, dtype=torch.int64),
        }
        return SignalBatch(
            X=X_batch,
            angles=angles_batch,
            snr_db=snr_batch,
            metadata=metadata,
        )

    @classmethod
    def create_splits(
        cls,
        train_samples: int = 800,
        val_samples: int = 100,
        test_samples: int = 100,
        seed: int = 42,
        cached: bool = False,
        cache_dir: Optional[Union[str, Path]] = None,
        **kwargs,
    ) -> Tuple[SyntheticDataset, SyntheticDataset, SyntheticDataset]:
        """Convenience factory method creating deterministic train, val, and test datasets.

        Parameters
        ----------
        train_samples : int, default=800
            Number of training instances.
        val_samples : int, default=100
            Number of validation instances.
        test_samples : int, default=100
            Number of test instances.
        seed : int, default=42
            Master random seed.
        cached : bool, default=False
            Whether to pre-generate and cache splits.
        cache_dir : Optional[Union[str, Path]], default=None
            Directory for caching split tensors to disk.
        **kwargs : Any
            Additional arguments forwarded to `SyntheticDataset.__init__`.

        Returns
        -------
        train_set, val_set, test_set : Tuple[SyntheticDataset, SyntheticDataset, SyntheticDataset]
            Deterministic train, validation, and test dataset instances.
        """
        cache_p = Path(cache_dir) if cache_dir is not None else None

        train_path = (cache_p / "train_split.pt") if cache_p is not None else None
        val_path = (cache_p / "val_split.pt") if cache_p is not None else None
        test_path = (cache_p / "test_split.pt") if cache_p is not None else None

        train_ds = cls(
            num_samples=train_samples,
            split="train",
            seed=seed,
            cached=cached,
            cache_path=train_path,
            **kwargs,
        )
        val_ds = cls(
            num_samples=val_samples,
            split="val",
            seed=seed,
            cached=cached,
            cache_path=val_path,
            **kwargs,
        )
        test_ds = cls(
            num_samples=test_samples,
            split="test",
            seed=seed,
            cached=cached,
            cache_path=test_path,
            **kwargs,
        )
        return train_ds, val_ds, test_ds
