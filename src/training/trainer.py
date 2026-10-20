"""Production-grade training loop and experiment engine for DA-MUSIC.

Provides:
- `DAMusicTrainer`: High-performance, numerically stable training harness for `DeepAugmentedMUSIC`.
- Robust Adam optimization with gradient norm clipping essential for differentiable EVD stability.
- Dynamic learning rate scheduling (`ReduceLROnPlateau`, `CosineAnnealingLR`).
- Joint loss optimization: $\\mathcal{L}_{\\text{total}} = \\mathcal{L}_{\\text{RMSPE}} + \\lambda_c \\mathcal{L}_{\\text{CE}}$
  with optional gradient blocking and multi-optimizer separation.
- Real-time metric tracking in both radians and degrees, source classification accuracy,
  and comprehensive checkpoint serialization.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Union, Dict, Any, List, Tuple, Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.models.da_music import DeepAugmentedMUSIC, DAMusicOutput
from src.losses.rmspe import PermutationInvariantRMSPE
from src.signals.base import SignalBatch


def resolve_device(device: Optional[Union[str, torch.device]] = None) -> torch.device:
    """Resolves target compute device with CUDA -> MPS -> CPU fallback."""
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class DAMusicTrainer:
    """Trainer harness for Deep Augmented MUSIC (DA-MUSIC).

    Parameters
    ----------
    model : DeepAugmentedMUSIC
        DeepAugmentedMUSIC neural architecture instance.
    optimizer : Optional[torch.optim.Optimizer], default=None
        Pre-configured optimizer. If None, instantiates Adam with `lr` and `weight_decay`.
    lr : float, default=1e-3
        Learning rate for default Adam optimizer.
    weight_decay : float, default=1e-4
        L2 weight decay regularization.
    grad_clip_norm : Optional[float], default=1.0
        Maximum gradient norm for `torch.nn.utils.clip_grad_norm_`.
        Essential for suppressing singular gradients near coalescing eigenvalues in EVD.
    scheduler : Optional[Union[str, torch.optim.lr_scheduler._LRScheduler]], default=None
        Learning rate scheduler instance or name (`"plateau"` or `"cosine"`).
    scheduler_kwargs : Optional[Dict[str, Any]], default=None
        Keyword arguments passed to scheduler constructor.
    lambda_c : float, default=0.1
        Weight $\\lambda_c$ for the source count classification cross-entropy loss.
        Set to 0.0 to disable classification supervision.
    loss_fn : Optional[nn.Module], default=None
        DoA loss function. Defaults to `PermutationInvariantRMSPE()`.
    gradient_blocking : bool, default=False
        If True, detaches eigenvalue inputs to the source classifier, preventing classification
        gradients from interfering with covariance matrix estimation.
    separate_optimizers : bool, default=False
        If True, trains the source count classifier with a separate Adam optimizer.
    device : Optional[Union[str, torch.device]], default=None
        Target computation device ('cuda', 'mps', 'cpu'). Auto-detected if None.
    """

    def __init__(
        self,
        model: DeepAugmentedMUSIC,
        optimizer: Optional[torch.optim.Optimizer] = None,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        grad_clip_norm: Optional[float] = 1.0,
        scheduler: Optional[Union[str, Any]] = None,
        scheduler_kwargs: Optional[Dict[str, Any]] = None,
        lambda_c: float = 0.1,
        loss_fn: Optional[nn.Module] = None,
        gradient_blocking: bool = False,
        separate_optimizers: bool = False,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        self.device = resolve_device(device)
        self.model = model.to(self.device)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.grad_clip_norm = float(grad_clip_norm) if grad_clip_norm is not None else None
        self.lambda_c = float(lambda_c)
        self.gradient_blocking = bool(gradient_blocking)
        self.separate_optimizers = bool(separate_optimizers)

        # Loss function
        self.loss_fn = loss_fn if loss_fn is not None else PermutationInvariantRMSPE()
        self.loss_fn.to(self.device)

        # Optimizers
        if self.separate_optimizers and hasattr(self.model.subspace_extractor, "source_classifier") and self.model.subspace_extractor.source_classifier is not None:
            clf_params = list(self.model.subspace_extractor.source_classifier.parameters())
            clf_param_ids = set(id(p) for p in clf_params)
            main_params = [p for p in self.model.parameters() if id(p) not in clf_param_ids]

            self.optimizer = torch.optim.Adam(main_params, lr=self.lr, weight_decay=self.weight_decay)
            self.optimizer_clf = torch.optim.Adam(clf_params, lr=self.lr, weight_decay=self.weight_decay)
        else:
            self.optimizer_clf = None
            if optimizer is not None:
                self.optimizer = optimizer
            else:
                self.optimizer = torch.optim.Adam(
                    self.model.parameters(),
                    lr=self.lr,
                    weight_decay=self.weight_decay,
                )

        # Schedulers
        self.scheduler = self._setup_scheduler(scheduler, scheduler_kwargs or {})

        # History tracking
        self.history: Dict[str, List[float]] = {
            "epoch": [],
            "train_loss": [],
            "train_rmspe_rad": [],
            "train_rmspe_deg": [],
            "train_loss_ce": [],
            "train_acc": [],
            "val_loss": [],
            "val_rmspe_rad": [],
            "val_rmspe_deg": [],
            "val_loss_ce": [],
            "val_acc": [],
            "lr": [],
        }
        self.best_val_loss = float("inf")
        self.current_epoch = 0

    def _setup_scheduler(
        self,
        scheduler: Optional[Union[str, Any]],
        kwargs: Dict[str, Any],
    ) -> Optional[Any]:
        """Initializes learning rate scheduler."""
        if scheduler is None:
            return None
        if isinstance(scheduler, str):
            sched_name = scheduler.lower()
            if sched_name in ("plateau", "reduce_on_plateau"):
                patience = kwargs.get("patience", 5)
                factor = kwargs.get("factor", 0.5)
                min_lr = kwargs.get("min_lr", 1e-6)
                return torch.optim.lr_scheduler.ReduceLROnPlateau(
                    self.optimizer, mode="min", factor=factor, patience=patience, min_lr=min_lr
                )
            elif sched_name in ("cosine", "cosine_annealing"):
                t_max = kwargs.get("T_max", 50)
                eta_min = kwargs.get("eta_min", 1e-6)
                return torch.optim.lr_scheduler.CosineAnnealingLR(
                    self.optimizer, T_max=t_max, eta_min=eta_min
                )
            else:
                raise ValueError(f"Unknown scheduler name '{scheduler}'. Use 'plateau' or 'cosine'.")
        return scheduler

    def _unpack_batch(self, batch: Any) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extracts (X, angles, num_sources) tensors from diverse batch representations."""
        if isinstance(batch, SignalBatch):
            X = batch.X
            angles = batch.angles
            if "num_sources" in batch.metadata and isinstance(batch.metadata["num_sources"], torch.Tensor):
                num_sources = batch.metadata["num_sources"]
            else:
                num_sources = torch.full((batch.batch_size,), batch.num_sources, dtype=torch.int64)
        elif isinstance(batch, dict):
            X = batch["X"]
            angles = batch["angles"]
            if "num_sources" in batch:
                num_sources = batch["num_sources"]
                if not isinstance(num_sources, torch.Tensor):
                    num_sources = torch.tensor(num_sources, dtype=torch.int64)
            else:
                num_sources = torch.full((len(angles),), angles.shape[1], dtype=torch.int64)
        elif isinstance(batch, (tuple, list)):
            X = batch[0]
            angles = batch[1]
            if len(batch) > 2 and isinstance(batch[2], torch.Tensor):
                num_sources = batch[2]
            else:
                num_sources = torch.full((len(angles),), angles.shape[1], dtype=torch.int64)
        else:
            raise TypeError(f"Unsupported batch type {type(batch).__name__}")

        return (
            X.to(self.device),
            angles.to(self.device),
            num_sources.to(self.device),
        )

    def train_step(self, batch: Any) -> Dict[str, float]:
        """Executes a single forward-backward optimization step.

        Parameters
        ----------
        batch : Any
            Batch of measurements and true angles (`SignalBatch`, `dict`, or `tuple`).

        Returns
        -------
        metrics : Dict[str, float]
            Step metrics containing 'loss', 'rmspe_rad', 'rmspe_deg', 'loss_ce', and 'acc'.
        """
        self.model.train()
        X, true_angles, true_d = self._unpack_batch(batch)

        # In unpadded fixed-D settings, angles.shape[1] is the source count; in padded settings, use max(D)
        d_forward = true_angles.shape[1] if not torch.isnan(true_angles).any() else int(torch.max(true_d).item())

        # Zero gradients
        self.optimizer.zero_grad()
        if self.optimizer_clf is not None:
            self.optimizer_clf.zero_grad()

        # Forward pass returning full representations
        out: DAMusicOutput = self.model(X, num_sources=d_forward, return_full=True)
        pred_angles = out.angles

        # 1. DoA Estimation Loss (Permutation-Invariant RMSPE)
        if torch.isnan(true_angles).any():
            # For variable D across batches, evaluate per-sample
            loss_rmspe_list = []
            for b_idx in range(len(true_d)):
                curr_d = int(true_d[b_idx].item())
                curr_pred = pred_angles[b_idx, :curr_d]
                curr_true = true_angles[b_idx, :curr_d]
                loss_rmspe_list.append(self.loss_fn(curr_pred, curr_true))
            loss_rmspe = torch.stack(loss_rmspe_list).mean()
        else:
            loss_rmspe = self.loss_fn(pred_angles, true_angles)

        rmspe_rad = loss_rmspe.detach().item()
        rmspe_deg = rmspe_rad * (180.0 / math.pi)

        # 2. Source Count Classification Loss (Cross Entropy)
        loss_ce_val = 0.0
        acc_val = 1.0
        loss_ce = None

        has_classifier = (
            hasattr(self.model.subspace_extractor, "source_classifier")
            and self.model.subspace_extractor.source_classifier is not None
        )

        if has_classifier and self.lambda_c > 0:
            if self.gradient_blocking:
                eigvals = out.eigenvalues.detach()
                logits = self.model.subspace_extractor.classify_source_count(eigvals)
            else:
                logits = out.source_count_logits

            if logits is not None:
                # Class k corresponds to D = k + 1 -> target label is true_d - 1
                target = (true_d - 1).long()
                # Clip target to valid class bounds [0, num_sensors - 2]
                max_class = self.model.num_sensors - 2
                target = torch.clamp(target, 0, max_class)

                loss_ce = F.cross_entropy(logits, target)
                loss_ce_val = loss_ce.detach().item()

                preds = torch.argmax(logits, dim=-1) + 1
                acc_val = (preds == true_d).float().mean().item()

        # 3. Optimization and Backpropagation
        if self.separate_optimizers and self.optimizer_clf is not None and loss_ce is not None:
            loss_rmspe.backward(retain_graph=True)
            if self.grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(self.optimizer.param_groups[0]["params"], max_norm=self.grad_clip_norm)
            self.optimizer.step()

            (self.lambda_c * loss_ce).backward()
            if self.grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(self.optimizer_clf.param_groups[0]["params"], max_norm=self.grad_clip_norm)
            self.optimizer_clf.step()

            total_loss_val = rmspe_rad + self.lambda_c * loss_ce_val
        else:
            total_loss = loss_rmspe
            if loss_ce is not None and self.lambda_c > 0:
                total_loss = total_loss + self.lambda_c * loss_ce

            total_loss.backward()

            if self.grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.grad_clip_norm)

            self.optimizer.step()
            total_loss_val = total_loss.detach().item()

        return {
            "loss": total_loss_val,
            "rmspe_rad": rmspe_rad,
            "rmspe_deg": rmspe_deg,
            "loss_ce": loss_ce_val,
            "acc": acc_val,
        }

    @torch.no_grad()
    def evaluate_step(self, batch: Any) -> Dict[str, float]:
        """Evaluates a single validation batch without gradient computation."""
        self.model.eval()
        X, true_angles, true_d = self._unpack_batch(batch)

        d_forward = true_angles.shape[1] if not torch.isnan(true_angles).any() else int(torch.max(true_d).item())
        out: DAMusicOutput = self.model(X, num_sources=d_forward, return_full=True)
        pred_angles = out.angles

        if torch.isnan(true_angles).any():
            loss_rmspe_list = []
            for b_idx in range(len(true_d)):
                curr_d = int(true_d[b_idx].item())
                curr_pred = pred_angles[b_idx, :curr_d]
                curr_true = true_angles[b_idx, :curr_d]
                loss_rmspe_list.append(self.loss_fn(curr_pred, curr_true))
            loss_rmspe = torch.stack(loss_rmspe_list).mean()
        else:
            loss_rmspe = self.loss_fn(pred_angles, true_angles)

        rmspe_rad = loss_rmspe.detach().item()
        rmspe_deg = rmspe_rad * (180.0 / math.pi)

        loss_ce_val = 0.0
        acc_val = 1.0
        has_classifier = (
            hasattr(self.model.subspace_extractor, "source_classifier")
            and self.model.subspace_extractor.source_classifier is not None
        )
        if has_classifier and out.source_count_logits is not None:
            target = (true_d - 1).long()
            max_class = self.model.num_sensors - 2
            target = torch.clamp(target, 0, max_class)
            loss_ce = F.cross_entropy(out.source_count_logits, target)
            loss_ce_val = loss_ce.item()
            preds = torch.argmax(out.source_count_logits, dim=-1) + 1
            acc_val = (preds == true_d).float().mean().item()

        total_loss_val = rmspe_rad + (self.lambda_c * loss_ce_val if self.lambda_c > 0 else 0.0)

        return {
            "loss": total_loss_val,
            "rmspe_rad": rmspe_rad,
            "rmspe_deg": rmspe_deg,
            "loss_ce": loss_ce_val,
            "acc": acc_val,
        }

    def train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        """Trains for one full epoch across the training dataset."""
        metrics_accum: Dict[str, float] = {
            "loss": 0.0,
            "rmspe_rad": 0.0,
            "rmspe_deg": 0.0,
            "loss_ce": 0.0,
            "acc": 0.0,
        }
        num_batches = 0

        for batch in train_loader:
            step_metrics = self.train_step(batch)
            for k, v in step_metrics.items():
                metrics_accum[k] += v
            num_batches += 1

        if num_batches == 0:
            return metrics_accum

        return {k: v / num_batches for k, v in metrics_accum.items()}

    def evaluate(self, val_loader: DataLoader) -> Dict[str, float]:
        """Evaluates model over an entire validation loader."""
        metrics_accum: Dict[str, float] = {
            "loss": 0.0,
            "rmspe_rad": 0.0,
            "rmspe_deg": 0.0,
            "loss_ce": 0.0,
            "acc": 0.0,
        }
        num_batches = 0

        for batch in val_loader:
            step_metrics = self.evaluate_step(batch)
            for k, v in step_metrics.items():
                metrics_accum[k] += v
            num_batches += 1

        if num_batches == 0:
            return metrics_accum

        return {k: v / num_batches for k, v in metrics_accum.items()}

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: int = 50,
        verbose: bool = True,
        save_best: bool = False,
        checkpoint_path: Optional[Union[str, Path]] = None,
    ) -> Dict[str, List[float]]:
        """Executes full multi-epoch training and validation loops.

        Parameters
        ----------
        train_loader : DataLoader
            Training data loader.
        val_loader : Optional[DataLoader], default=None
            Validation data loader.
        epochs : int, default=50
            Number of training epochs.
        verbose : bool, default=True
            Whether to print per-epoch progress logs.
        save_best : bool, default=False
            Whether to save checkpoint when validation loss achieves new record low.
        checkpoint_path : Optional[Union[str, Path]], default=None
            Destination filepath for checkpoint saving.

        Returns
        -------
        history : Dict[str, List[float]]
            Comprehensive training and validation history logs.
        """
        for epoch in range(1, epochs + 1):
            self.current_epoch += 1

            # Training phase
            train_metrics = self.train_epoch(train_loader)

            # Validation phase
            if val_loader is not None:
                val_metrics = self.evaluate(val_loader)
            else:
                val_metrics = train_metrics

            # Learning rate scheduling
            current_lr = self.optimizer.param_groups[0]["lr"]
            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics["loss"])
                else:
                    self.scheduler.step()

            # Record history
            self.history["epoch"].append(self.current_epoch)
            self.history["train_loss"].append(train_metrics["loss"])
            self.history["train_rmspe_rad"].append(train_metrics["rmspe_rad"])
            self.history["train_rmspe_deg"].append(train_metrics["rmspe_deg"])
            self.history["train_loss_ce"].append(train_metrics["loss_ce"])
            self.history["train_acc"].append(train_metrics["acc"])

            self.history["val_loss"].append(val_metrics["loss"])
            self.history["val_rmspe_rad"].append(val_metrics["rmspe_rad"])
            self.history["val_rmspe_deg"].append(val_metrics["rmspe_deg"])
            self.history["val_loss_ce"].append(val_metrics["loss_ce"])
            self.history["val_acc"].append(val_metrics["acc"])
            self.history["lr"].append(current_lr)

            # Checkpoint saving
            is_best = val_metrics["loss"] < self.best_val_loss
            if is_best:
                self.best_val_loss = val_metrics["loss"]
                if save_best and checkpoint_path is not None:
                    self.save_checkpoint(checkpoint_path, epoch=self.current_epoch, is_best=True)

            if verbose:
                log_msg = (
                    f"Epoch [{epoch:03d}/{epochs:03d}] | "
                    f"Train Loss: {train_metrics['loss']:.4f} | "
                    f"RMSPE: {train_metrics['rmspe_deg']:.2f}° | "
                    f"Val Loss: {val_metrics['loss']:.4f} | "
                    f"Val RMSPE: {val_metrics['rmspe_deg']:.2f}° | "
                    f"Acc: {val_metrics['acc'] * 100:.1f}% | "
                    f"LR: {current_lr:.1e}"
                )
                if is_best:
                    log_msg += " *"
                print(log_msg)

        return self.history

    def save_checkpoint(
        self,
        filepath: Union[str, Path],
        epoch: Optional[int] = None,
        is_best: bool = False,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Serializes model weights, optimizer/scheduler states, and history to disk.

        Parameters
        ----------
        filepath : Union[str, Path]
            Destination checkpoint filepath (.pt).
        epoch : Optional[int], default=None
            Current epoch number.
        is_best : bool, default=False
            Whether this checkpoint corresponds to best validation performance.
        extra_metadata : Optional[Dict[str, Any]], default=None
            Arbitrary metadata to attach to the checkpoint.

        Returns
        -------
        path : Path
            Path to the saved checkpoint file.
        """
        p = Path(filepath)
        p.parent.mkdir(parents=True, exist_ok=True)

        state = {
            "epoch": epoch if epoch is not None else self.current_epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler is not None else None,
            "best_val_loss": self.best_val_loss,
            "history": self.history,
            "is_best": is_best,
            "metadata": extra_metadata or {},
        }
        if self.optimizer_clf is not None:
            state["optimizer_clf_state_dict"] = self.optimizer_clf.state_dict()

        torch.save(state, p)
        return p

    def load_checkpoint(self, filepath: Union[str, Path]) -> Dict[str, Any]:
        """Loads and restores model weights, optimizer state, and training history from disk.

        Parameters
        ----------
        filepath : Union[str, Path]
            Path to serialized checkpoint (.pt).

        Returns
        -------
        checkpoint : Dict[str, Any]
            Raw loaded checkpoint dictionary.
        """
        p = Path(filepath)
        if not p.is_file():
            raise FileNotFoundError(f"Checkpoint file not found: {p}")

        ckpt = torch.load(p, map_location=self.device, weights_only=False)

        self.model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt and ckpt["optimizer_state_dict"] is not None:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if (
            self.optimizer_clf is not None
            and "optimizer_clf_state_dict" in ckpt
            and ckpt["optimizer_clf_state_dict"] is not None
        ):
            self.optimizer_clf.load_state_dict(ckpt["optimizer_clf_state_dict"])
        if self.scheduler is not None and "scheduler_state_dict" in ckpt and ckpt["scheduler_state_dict"] is not None:
            self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])

        self.current_epoch = ckpt.get("epoch", 0)
        self.best_val_loss = ckpt.get("best_val_loss", float("inf"))
        self.history = ckpt.get("history", self.history)

        return ckpt
