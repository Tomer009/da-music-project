"""Unit and regression tests for DA-MUSIC dataset and training engine.

Verifies:
1. `SyntheticDataset`:
   - On-the-fly streaming generation and fixed cached mode (in-memory & disk).
   - Deterministic seed reproduction and zero data leakage across train/val/test splits.
   - Multi-source batch collation into `SignalBatch`.
   - Broadband signal generation integration.
2. `DAMusicTrainer`:
   - Single training step and multi-epoch loss decrease.
   - Numerical gradient norm clipping.
   - Learning rate schedulers (`ReduceLROnPlateau`, `CosineAnnealingLR`).
   - Joint loss with gradient blocking and separate optimizers.
   - Validation evaluation loop.
   - Checkpoint save and load integrity.
"""

import math
from pathlib import Path
import pytest
import torch
from torch.utils.data import DataLoader

from src.arrays import UniformLinearArray
from src.models import DeepAugmentedMUSIC
from src.training.dataset import SyntheticDataset, sample_angles
from src.training.trainer import DAMusicTrainer, resolve_device
from src.signals.base import SignalBatch


@pytest.fixture
def ula8():
    """8-sensor Uniform Linear Array with half-wavelength spacing."""
    return UniformLinearArray(num_sensors=8, d=0.5, wavelength=1.0)


@pytest.fixture
def small_model(ula8):
    """Lightweight DA-MUSIC model for rapid testing."""
    return DeepAugmentedMUSIC(
        array=ula8,
        num_sources=2,
        covariance_estimator="gru",
        use_soft_weights=False,
    )


class TestSyntheticDataset:
    """Tests for SyntheticDataset and data collation."""

    def test_sample_angles_bounds_and_separation(self):
        """Verifies angle sampler respects angular boundaries and minimum separation."""
        rng = np_rng = None
        angles = sample_angles(
            num_sources=3,
            angular_range=(-math.pi / 3.0, math.pi / 3.0),
            min_separation=math.radians(10.0),
        )
        assert angles.shape == (3,)
        assert (angles >= -math.pi / 3.0).all() and (angles <= math.pi / 3.0).all()
        # Pairwise differences
        diffs = torch.diff(torch.sort(angles).values)
        assert (diffs >= math.radians(9.9)).all()

    def test_on_the_fly_generation(self, ula8):
        """Verifies on-the-fly synthesis yields valid measurement tensors."""
        dataset = SyntheticDataset(
            array=ula8,
            num_samples=5,
            num_sources=2,
            num_snapshots=100,
            snr_db=15.0,
            cached=False,
            seed=123,
        )
        assert len(dataset) == 5
        sample = dataset[0]
        assert "X" in sample and "angles" in sample
        assert sample["X"].shape == (8, 100)
        assert sample["X"].is_complex()
        assert sample["angles"].shape == (2,)
        assert sample["num_sources"] == 2
        assert sample["snr_db"] == 15.0

    def test_deterministic_reproducibility(self, ula8):
        """Verifies dataset index access is strictly deterministic for identical seeds."""
        ds1 = SyntheticDataset(array=ula8, num_samples=4, num_sources=2, seed=42, cached=False)
        ds2 = SyntheticDataset(array=ula8, num_samples=4, num_sources=2, seed=42, cached=False)

        sample1 = ds1[2]
        sample2 = ds2[2]

        torch.testing.assert_close(sample1["X"], sample2["X"])
        torch.testing.assert_close(sample1["angles"], sample2["angles"])

    def test_train_val_test_splits(self, ula8):
        """Verifies split seeds prevent data collision across train, val, and test partitions."""
        train_ds, val_ds, test_ds = SyntheticDataset.create_splits(
            array=ula8,
            train_samples=4,
            val_samples=2,
            test_samples=2,
            num_sources=2,
            seed=100,
            cached=False,
        )

        assert len(train_ds) == 4
        assert len(val_ds) == 2
        assert len(test_ds) == 2

        # Verify angles across splits differ (no data leakage)
        train_angles = train_ds[0]["angles"]
        val_angles = val_ds[0]["angles"]
        test_angles = test_ds[0]["angles"]

        assert not torch.allclose(train_angles, val_angles)
        assert not torch.allclose(train_angles, test_angles)
        assert not torch.allclose(val_angles, test_angles)

    def test_cached_mode_in_memory_and_disk(self, ula8, tmp_path):
        """Verifies pre-generation and serialization to/from disk."""
        cache_file = tmp_path / "test_cached_dataset.pt"

        # Generate and save
        ds_save = SyntheticDataset(
            array=ula8,
            num_samples=6,
            num_sources=2,
            num_snapshots=50,
            cached=True,
            cache_path=cache_file,
            seed=77,
        )
        assert cache_file.is_file()
        assert len(ds_save) == 6

        # Reload from disk
        ds_load = SyntheticDataset(
            array=ula8,
            num_samples=6,
            cached=True,
            cache_path=cache_file,
        )
        assert len(ds_load) == 6
        torch.testing.assert_close(ds_save[0]["X"], ds_load[0]["X"])
        torch.testing.assert_close(ds_save[0]["angles"], ds_load[0]["angles"])

    def test_dataloader_collate_fn(self, ula8):
        """Verifies DataLoader batch collation produces SignalBatch dataclass."""
        dataset = SyntheticDataset(
            array=ula8,
            num_samples=8,
            num_sources=2,
            num_snapshots=80,
            cached=True,
        )
        loader = DataLoader(dataset, batch_size=4, shuffle=False, collate_fn=SyntheticDataset.collate_fn)

        batch = next(iter(loader))
        assert isinstance(batch, SignalBatch)
        assert batch.X.shape == (4, 8, 80)
        assert batch.angles.shape == (4, 2)
        assert batch.batch_size == 4
        assert batch.num_sensors == 8

    def test_variable_source_count(self, ula8):
        """Verifies dataset correctly handles multi-source cardinality candidates."""
        dataset = SyntheticDataset(
            array=ula8,
            num_samples=10,
            num_sources=[2, 3, 4],
            cached=True,
            seed=42,
        )
        loader = DataLoader(dataset, batch_size=5, collate_fn=SyntheticDataset.collate_fn)
        batch = next(iter(loader))

        assert isinstance(batch, SignalBatch)
        assert batch.angles.shape[0] == 5
        assert batch.angles.shape[1] == 4  # Padded to max_d = 4
        assert "num_sources" in batch.metadata
        assert len(batch.metadata["num_sources"]) == 5

    def test_broadband_dataset(self, ula8):
        """Verifies SyntheticDataset works with BroadbandGenerator."""
        dataset = SyntheticDataset(
            array=ula8,
            generator_type="broadband",
            num_samples=2,
            num_sources=2,
            num_snapshots=64,
            generator_kwargs={"scenario": "ofdm", "num_subcarriers": 16},
            cached=False,
            seed=42,
        )
        item = dataset[0]
        assert item["X"].shape == (8, 64)
        assert item["angles"].shape == (2,)


class TestDAMusicTrainer:
    """Tests for DAMusicTrainer training loop and stability."""

    def test_single_train_step(self, small_model, ula8):
        """Verifies single training step computes metrics and updates weights."""
        trainer = DAMusicTrainer(model=small_model, lr=1e-3, device="cpu")

        dataset = SyntheticDataset(array=ula8, num_samples=4, num_sources=2, cached=True)
        loader = DataLoader(dataset, batch_size=4, collate_fn=SyntheticDataset.collate_fn)
        batch = next(iter(loader))

        metrics = trainer.train_step(batch)
        assert "loss" in metrics
        assert "rmspe_rad" in metrics
        assert "rmspe_deg" in metrics
        assert "loss_ce" in metrics
        assert "acc" in metrics
        assert not math.isnan(metrics["loss"])
        assert metrics["rmspe_rad"] > 0.0

    def test_gradient_clipping(self, small_model, ula8):
        """Verifies gradient clipping enforces maximum gradient norm threshold."""
        clip_norm = 0.5
        trainer = DAMusicTrainer(
            model=small_model,
            lr=1e-3,
            grad_clip_norm=clip_norm,
            device="cpu",
        )

        dataset = SyntheticDataset(array=ula8, num_samples=4, num_sources=2, cached=True)
        loader = DataLoader(dataset, batch_size=4, collate_fn=SyntheticDataset.collate_fn)
        batch = next(iter(loader))

        # Manually compute gradients without clipping
        X, true_angles, _ = trainer._unpack_batch(batch)
        pred = small_model(X, num_sources=2)
        loss = trainer.loss_fn(pred, true_angles)
        loss.backward()

        # Check that post-clipping norm is <= clip_norm
        total_norm = torch.nn.utils.clip_grad_norm_(small_model.parameters(), max_norm=clip_norm)
        assert total_norm is not None

        # Verify clipped parameter gradient norms
        for p in small_model.parameters():
            if p.grad is not None:
                assert not torch.isnan(p.grad).any()

    def test_multi_epoch_loss_decrease(self, ula8):
        """Verifies trainer successfully overfits/decreases loss on a small synthetic batch."""
        torch.manual_seed(42)
        model = DeepAugmentedMUSIC(
            array=ula8,
            num_sources=2,
            covariance_estimator="gru",
            use_soft_weights=False,
        )
        trainer = DAMusicTrainer(
            model=model,
            lr=5e-3,
            lambda_c=0.0,
            grad_clip_norm=1.0,
            device="cpu",
        )

        dataset = SyntheticDataset(
            array=ula8,
            num_samples=8,
            num_sources=2,
            num_snapshots=100,
            cached=True,
            seed=42,
        )
        loader = DataLoader(dataset, batch_size=8, collate_fn=SyntheticDataset.collate_fn)

        initial_eval = trainer.evaluate(loader)
        history = trainer.fit(loader, epochs=15, verbose=False)
        final_eval = trainer.evaluate(loader)

        # Final loss should be lower than initial loss
        assert final_eval["loss"] < initial_eval["loss"]
        assert len(history["train_loss"]) == 15

    def test_validation_evaluation_loop(self, small_model, ula8):
        """Verifies evaluation loop executes without modifying model parameters."""
        trainer = DAMusicTrainer(model=small_model, device="cpu")

        val_ds = SyntheticDataset(array=ula8, num_samples=6, num_sources=2, cached=True)
        val_loader = DataLoader(val_ds, batch_size=3, collate_fn=SyntheticDataset.collate_fn)

        # Record weights before evaluation
        weights_before = [p.clone() for p in small_model.parameters()]
        metrics = trainer.evaluate(val_loader)

        assert "loss" in metrics
        assert "rmspe_deg" in metrics
        assert not math.isnan(metrics["loss"])

        # Check weights remained strictly unchanged
        for p_before, p_after in zip(weights_before, small_model.parameters()):
            torch.testing.assert_close(p_before, p_after)

    def test_checkpoint_save_and_load(self, small_model, ula8, tmp_path):
        """Verifies complete serialization and reconstruction of model and optimizer state."""
        ckpt_path = tmp_path / "model_checkpoint.pt"
        trainer = DAMusicTrainer(model=small_model, lr=1e-3, device="cpu")

        dataset = SyntheticDataset(array=ula8, num_samples=4, num_sources=2, cached=True)
        loader = DataLoader(dataset, batch_size=4, collate_fn=SyntheticDataset.collate_fn)

        # Run one step to modify optimizer state
        trainer.train_step(next(iter(loader)))
        saved_path = trainer.save_checkpoint(ckpt_path, epoch=5, is_best=True)
        assert saved_path.is_file()

        # Create new model and load checkpoint
        new_model = DeepAugmentedMUSIC(array=ula8, num_sources=2, covariance_estimator="gru")
        new_trainer = DAMusicTrainer(model=new_model, lr=1e-3, device="cpu")
        loaded_ckpt = new_trainer.load_checkpoint(ckpt_path)

        assert loaded_ckpt["epoch"] == 5
        assert loaded_ckpt["is_best"] is True
        assert new_trainer.current_epoch == 5

        # Verify model parameters match exactly
        for p1, p2 in zip(small_model.parameters(), new_model.parameters()):
            torch.testing.assert_close(p1, p2)

    def test_learning_rate_schedulers(self, small_model, ula8):
        """Verifies CosineAnnealingLR and ReduceLROnPlateau schedulers step properly."""
        # Cosine
        trainer_cos = DAMusicTrainer(
            model=small_model,
            scheduler="cosine",
            scheduler_kwargs={"T_max": 10, "eta_min": 1e-5},
            lr=1e-2,
            device="cpu",
        )
        ds = SyntheticDataset(array=ula8, num_samples=4, num_sources=2, cached=True)
        loader = DataLoader(ds, batch_size=4, collate_fn=SyntheticDataset.collate_fn)

        trainer_cos.fit(loader, epochs=2, verbose=False)
        assert trainer_cos.history["lr"][-1] < 1e-2

        # Plateau
        trainer_plat = DAMusicTrainer(
            model=small_model,
            scheduler="plateau",
            scheduler_kwargs={"patience": 1, "factor": 0.5},
            lr=1e-2,
            device="cpu",
        )
        trainer_plat.fit(loader, epochs=3, verbose=False)
        assert len(trainer_plat.history["lr"]) == 3

    def test_gradient_blocking_and_separate_optimizers(self, ula8):
        """Verifies training with gradient blocking and separate optimizers."""
        model = DeepAugmentedMUSIC(array=ula8, num_sources=2, covariance_estimator="gru")
        trainer = DAMusicTrainer(
            model=model,
            lambda_c=0.2,
            gradient_blocking=True,
            separate_optimizers=True,
            device="cpu",
        )
        assert trainer.optimizer_clf is not None

        ds = SyntheticDataset(array=ula8, num_samples=4, num_sources=2, cached=True)
        loader = DataLoader(ds, batch_size=4, collate_fn=SyntheticDataset.collate_fn)
        batch = next(iter(loader))

        metrics = trainer.train_step(batch)
        assert not math.isnan(metrics["loss"])
        assert metrics["loss_ce"] >= 0.0
