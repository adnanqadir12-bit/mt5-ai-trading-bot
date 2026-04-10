"""
LSTMModel
=========
Bidirectional LSTM with multi-head self-attention and residual connections.

Architecture
------------
Input  → [Bidirectional LSTM × N layers with skip connections]
       → [Multi-head Temporal Self-Attention]
       → [LayerNorm → Dropout → Dense(64, ReLU)]
       → [Dense(2, Softmax)]  # BUY / SELL probability
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    log.warning("PyTorch not installed — LSTMModel will be unavailable.")


class _TemporalAttention(nn.Module):
    """Scaled dot-product attention over the time dimension."""

    def __init__(self, hidden_size: int, n_heads: int = 4) -> None:
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_size, num_heads=n_heads,
            batch_first=True, dropout=0.1
        )
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attention(x, x, x)
        return self.norm(x + attn_out)


class _BiLSTMBlock(nn.Module):
    """One Bidirectional LSTM layer with residual projection."""

    def __init__(self, input_size: int, hidden_size: int, dropout: float) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, hidden_size,
            batch_first=True, bidirectional=True
        )
        self.proj  = nn.Linear(hidden_size * 2, hidden_size)
        self.norm  = nn.LayerNorm(hidden_size)
        self.drop  = nn.Dropout(dropout)
        self.skip  = nn.Linear(input_size, hidden_size) if input_size != hidden_size else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)          # (B, T, 2*H)
        out    = self.proj(out)        # (B, T, H)
        out    = self.drop(out)
        res    = self.skip(x) if self.skip is not None else x
        return self.norm(out + res)


class _LSTMNet(nn.Module):
    """Full network composed of stacked BiLSTM blocks + attention + classifier."""

    def __init__(
        self,
        input_size: int,
        layers: List[int],
        dropout: float,
        n_attn_heads: int,
        n_classes: int = 2,
    ) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(input_size)

        # Stack BiLSTM blocks
        bilstm_blocks = []
        in_sz = input_size
        for h in layers:
            bilstm_blocks.append(_BiLSTMBlock(in_sz, h, dropout))
            in_sz = h
        self.bilstm = nn.Sequential(*bilstm_blocks)

        self.attention = _TemporalAttention(in_sz, n_attn_heads)
        self.pool      = nn.AdaptiveAvgPool1d(1)   # Global average pooling over time

        self.head = nn.Sequential(
            nn.Linear(in_sz, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_norm(x)
        x = self.bilstm(x)
        x = self.attention(x)
        x = self.pool(x.transpose(1, 2)).squeeze(-1)   # (B, H)
        return self.head(x)                            # (B, n_classes) — logits


class LSTMModel:
    """
    Scikit-learn-like wrapper around _LSTMNet.

    fit(X_train, y_train, X_val, y_val)
    predict_proba(X) → (n_samples, 2) softmax probabilities
    save(path) / load(path)
    """

    def __init__(self, cfg: Any) -> None:
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required for LSTMModel.")
        self.cfg = cfg
        self.model: Optional[_LSTMNet] = None

        lstm_cfg = cfg.models.lstm
        self.layers:       List[int] = lstm_cfg.as_dict().get("layers", [256, 128, 64])
        self.dropout:      float     = float(lstm_cfg.get("dropout", 0.3))
        self.batch_size:   int       = int(lstm_cfg.get("batch_size", 64))
        self.epochs:       int       = int(lstm_cfg.get("epochs", 200))
        self.lr:           float     = float(lstm_cfg.get("learning_rate", 0.001))
        self.patience:     int       = int(lstm_cfg.get("early_stopping_patience", 20))
        self.grad_clip:    float     = float(lstm_cfg.get("gradient_clip", 1.0))
        self.lr_schedule:  str       = str(lstm_cfg.get("lr_schedule", "cosine"))

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        log.info("LSTMModel using device: %s", self.device)

    # ──────────────────────────────────────────────────────────────────────────

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val:   np.ndarray,
        y_val:   np.ndarray,
    ) -> Dict[str, List[float]]:
        """Train the model. Returns history dict with train/val loss."""
        n_features = X_train.shape[2]
        n_classes  = len(np.unique(y_train))

        self.model = _LSTMNet(
            input_size=n_features,
            layers=self.layers,
            dropout=self.dropout,
            n_attn_heads=4,
            n_classes=n_classes,
        ).to(self.device)

        # Class weights for imbalanced data
        class_counts = np.bincount(y_train.astype(int))
        weights = torch.tensor(
            1.0 / (class_counts + 1e-6), dtype=torch.float32
        ).to(self.device)
        criterion = nn.CrossEntropyLoss(weight=weights)

        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.lr, weight_decay=1e-4
        )

        total_steps = self.epochs * max(1, len(X_train) // self.batch_size)
        if self.lr_schedule == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=total_steps, eta_min=1e-6
            )
        elif self.lr_schedule == "plateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, patience=5, factor=0.5
            )
        else:
            scheduler = None

        train_loader = self._make_loader(X_train, y_train, shuffle=True)
        val_loader   = self._make_loader(X_val,   y_val,   shuffle=False)

        history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "val_acc": []}
        best_val_loss = float("inf")
        wait = 0
        best_state: Optional[Dict] = None

        for epoch in range(1, self.epochs + 1):
            train_loss = self._train_epoch(train_loader, criterion, optimizer, scheduler
                                           if self.lr_schedule != "plateau" else None)
            val_loss, val_acc = self._eval_epoch(val_loader, criterion)

            if self.lr_schedule == "plateau" and scheduler:
                scheduler.step(val_loss)

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)

            if epoch % 10 == 0:
                log.info(
                    "Epoch %3d/%d  train_loss=%.4f  val_loss=%.4f  val_acc=%.3f  lr=%.2e",
                    epoch, self.epochs, train_loss, val_loss, val_acc,
                    optimizer.param_groups[0]["lr"],
                )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= self.patience:
                    log.info("Early stopping at epoch %d (best val_loss=%.4f)", epoch, best_val_loss)
                    break

        if best_state:
            self.model.load_state_dict(best_state)
        self.model.eval()
        return history

    # ──────────────────────────────────────────────────────────────────────────

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return (n_samples, 2) softmax probabilities."""
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")
        self.model.eval()
        loader = self._make_loader(X, np.zeros(len(X), dtype=int), shuffle=False)
        probs_list = []
        with torch.no_grad():
            for batch_X, _ in loader:
                batch_X = batch_X.to(self.device)
                logits  = self.model(batch_X)
                probs   = F.softmax(logits, dim=-1)
                probs_list.append(probs.cpu().numpy())
        return np.vstack(probs_list)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)

    # ──────────────────────────────────────────────────────────────────────────

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state": self.model.state_dict() if self.model else None,
            "config": {
                "layers": self.layers, "dropout": self.dropout,
            },
        }, path)
        log.info("LSTM model saved to %s", path)

    def load(self, path: Path, input_size: int, n_classes: int = 2) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.model = _LSTMNet(
            input_size=input_size,
            layers=ckpt["config"]["layers"],
            dropout=ckpt["config"]["dropout"],
            n_attn_heads=4,
            n_classes=n_classes,
        ).to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()
        log.info("LSTM model loaded from %s", path)

    # ──────────────────────────────────────────────────────────────────────────
    # Internal helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _make_loader(self, X: np.ndarray, y: np.ndarray, shuffle: bool) -> DataLoader:
        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.long)
        return DataLoader(
            TensorDataset(X_t, y_t),
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=0,
            pin_memory=self.device.type == "cuda",
        )

    def _train_epoch(
        self,
        loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any],
    ) -> float:
        self.model.train()
        total_loss = 0.0
        for batch_X, batch_y in loader:
            batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
            optimizer.zero_grad()
            logits = self.model(batch_X)
            loss   = criterion(logits, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            optimizer.step()
            if scheduler:
                scheduler.step()
            total_loss += loss.item() * len(batch_X)
        return total_loss / max(len(loader.dataset), 1)

    def _eval_epoch(
        self,
        loader: DataLoader,
        criterion: nn.Module,
    ) -> Tuple[float, float]:
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total   = 0
        with torch.no_grad():
            for batch_X, batch_y in loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                logits = self.model(batch_X)
                loss   = criterion(logits, batch_y)
                total_loss += loss.item() * len(batch_X)
                correct    += (logits.argmax(1) == batch_y).sum().item()
                total      += len(batch_X)
        return total_loss / max(total, 1), correct / max(total, 1)
