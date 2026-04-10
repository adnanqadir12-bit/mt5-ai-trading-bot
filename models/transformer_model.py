"""
TransformerModel
================
Temporal Fusion Transformer (TFT)-inspired architecture adapted for binary
direction classification on financial time series.

Key components
--------------
* Variable Selection Networks (VSN) — learn per-feature importance weights
* Gated Residual Network (GRN)       — non-linear feature processing with skip
* Multi-head Self-Attention           — temporal dependencies
* Positional Encoding                 — inject time-order information
* Quantile / class output head        — direction classification
"""

from __future__ import annotations

import logging
import math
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
    log.warning("PyTorch not installed — TransformerModel will be unavailable.")


# ─────────────────────────────────────────────────────────────────────────────
# Building blocks
# ─────────────────────────────────────────────────────────────────────────────

class _GRN(nn.Module):
    """Gated Residual Network."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.fc1    = nn.Linear(input_dim, hidden_dim)
        self.fc2    = nn.Linear(hidden_dim, output_dim)
        self.gate   = nn.Linear(input_dim, output_dim)
        self.skip   = nn.Linear(input_dim, output_dim) if input_dim != output_dim else None
        self.norm   = nn.LayerNorm(output_dim)
        self.drop   = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, context: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = F.elu(self.fc1(x))
        h = self.drop(self.fc2(h))
        g = torch.sigmoid(self.gate(x))
        res = self.skip(x) if self.skip is not None else x
        return self.norm(res + g * h)


class _VariableSelectionNetwork(nn.Module):
    """
    Learns soft weights over input features so the model can focus
    on the most predictive variables.
    """

    def __init__(self, n_features: int, d_model: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.feature_grns = nn.ModuleList([
            _GRN(1, d_model, d_model, dropout) for _ in range(n_features)
        ])
        self.weight_grn = _GRN(n_features, d_model, n_features, dropout)
        self.softmax    = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (B, T, F)
        B, T, F = x.shape
        # Per-feature embedding
        feat_embeddings = torch.stack(
            [self.feature_grns[i](x[..., i:i+1]) for i in range(F)], dim=-2
        )  # (B, T, F, d_model)

        # Selection weights
        flat_x   = x.reshape(B * T, F)
        weights  = self.softmax(self.weight_grn(flat_x)).reshape(B, T, F)  # (B, T, F)

        # Weighted sum
        selected = (feat_embeddings * weights.unsqueeze(-1)).sum(dim=-2)   # (B, T, d_model)
        return selected, weights


class _PositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1) -> None:
        super().__init__()
        self.drop = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(x + self.pe[:, :x.size(1)])


class _TransformerNet(nn.Module):
    """Full transformer-based classifier."""

    def __init__(
        self,
        n_features: int,
        d_model: int,
        n_heads: int,
        n_encoder_layers: int,
        d_ff: int,
        dropout: float,
        n_classes: int = 2,
    ) -> None:
        super().__init__()
        self.vsn  = _VariableSelectionNetwork(n_features, d_model, dropout)
        self.pos_enc = _PositionalEncoding(d_model, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
            norm_first=True,       # Pre-norm (more stable)
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_encoder_layers)

        self.grn_out = _GRN(d_model, d_model * 2, d_model, dropout)
        self.head    = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Variable selection
        selected, attn_weights = self.vsn(x)   # (B, T, d_model)
        selected = self.pos_enc(selected)

        # Transformer encoding
        encoded = self.encoder(selected)        # (B, T, d_model)

        # Pool + GRN head
        pooled   = encoded.mean(dim=1)          # (B, d_model)
        refined  = self.grn_out(pooled)
        logits   = self.head(refined)           # (B, n_classes)
        return logits, attn_weights


# ─────────────────────────────────────────────────────────────────────────────
# Public wrapper
# ─────────────────────────────────────────────────────────────────────────────

class TransformerModel:
    """
    Scikit-learn-like wrapper around _TransformerNet.

    predict_proba returns (n_samples, 2) softmax probabilities.
    feature_importance() returns per-feature importance from VSN weights.
    """

    def __init__(self, cfg: Any) -> None:
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required for TransformerModel.")
        self.cfg = cfg
        self.model: Optional[_TransformerNet] = None
        self._n_features: int = 0

        tf_cfg = cfg.models.transformer
        self.d_model:    int   = int(tf_cfg.get("d_model", 128))
        self.n_heads:    int   = int(tf_cfg.get("n_heads", 8))
        self.n_layers:   int   = int(tf_cfg.get("n_encoder_layers", 4))
        self.d_ff:       int   = int(tf_cfg.get("d_ff", 512))
        self.dropout:    float = float(tf_cfg.get("dropout", 0.1))
        self.batch_size: int   = int(tf_cfg.get("batch_size", 32))
        self.epochs:     int   = int(tf_cfg.get("epochs", 150))
        self.lr:         float = float(tf_cfg.get("learning_rate", 0.0005))
        self.warmup:     int   = int(tf_cfg.get("warmup_steps", 1000))
        self.patience:   int   = int(tf_cfg.get("early_stopping_patience", 20))

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        log.info("TransformerModel using device: %s", self.device)

    # ──────────────────────────────────────────────────────────────────────────

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val:   np.ndarray,
        y_val:   np.ndarray,
    ) -> Dict[str, List[float]]:
        self._n_features = X_train.shape[2]
        n_classes = len(np.unique(y_train))

        self.model = _TransformerNet(
            n_features=self._n_features,
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_encoder_layers=self.n_layers,
            d_ff=self.d_ff,
            dropout=self.dropout,
            n_classes=n_classes,
        ).to(self.device)

        class_counts = np.bincount(y_train.astype(int))
        weights = torch.tensor(1.0 / (class_counts + 1e-6), dtype=torch.float32).to(self.device)
        criterion = nn.CrossEntropyLoss(weight=weights)

        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.lr, weight_decay=1e-5, betas=(0.9, 0.98)
        )

        total_steps = self.epochs * max(1, len(X_train) // self.batch_size)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=self.lr * 10,
            total_steps=total_steps,
            pct_start=self.warmup / total_steps,
            anneal_strategy="cos",
        )

        train_loader = self._make_loader(X_train, y_train, shuffle=True)
        val_loader   = self._make_loader(X_val,   y_val,   shuffle=False)

        history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "val_acc": []}
        best_val_loss = float("inf")
        wait = 0
        best_state: Optional[Dict] = None

        for epoch in range(1, self.epochs + 1):
            tl = self._train_epoch(train_loader, criterion, optimizer, scheduler)
            vl, va = self._eval_epoch(val_loader, criterion)
            history["train_loss"].append(tl)
            history["val_loss"].append(vl)
            history["val_acc"].append(va)

            if epoch % 10 == 0:
                log.info("Epoch %3d/%d  tl=%.4f vl=%.4f va=%.3f", epoch, self.epochs, tl, vl, va)

            if vl < best_val_loss:
                best_val_loss = vl
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= self.patience:
                    log.info("Early stop at epoch %d", epoch)
                    break

        if best_state:
            self.model.load_state_dict(best_state)
        self.model.eval()
        return history

    # ──────────────────────────────────────────────────────────────────────────

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not trained.")
        self.model.eval()
        loader = self._make_loader(X, np.zeros(len(X), dtype=int), shuffle=False)
        probs_list = []
        with torch.no_grad():
            for batch_X, _ in loader:
                logits, _ = self.model(batch_X.to(self.device))
                probs_list.append(F.softmax(logits, dim=-1).cpu().numpy())
        return np.vstack(probs_list)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)

    def feature_importance(self, X: np.ndarray) -> np.ndarray:
        """Return mean VSN attention weights across (B, T). Shape: (n_features,)."""
        if self.model is None:
            raise RuntimeError("Model not trained.")
        self.model.eval()
        loader = self._make_loader(X, np.zeros(len(X), dtype=int), shuffle=False)
        all_weights = []
        with torch.no_grad():
            for batch_X, _ in loader:
                _, w = self.model(batch_X.to(self.device))
                all_weights.append(w.cpu().numpy())
        return np.concatenate(all_weights, axis=0).mean(axis=(0, 1))  # (n_features,)

    # ──────────────────────────────────────────────────────────────────────────

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state": self.model.state_dict() if self.model else None,
            "n_features": self._n_features,
            "config": {
                "d_model": self.d_model, "n_heads": self.n_heads,
                "n_layers": self.n_layers, "d_ff": self.d_ff, "dropout": self.dropout,
            },
        }, path)
        log.info("Transformer model saved to %s", path)

    def load(self, path: Path, n_classes: int = 2) -> None:
        ckpt = torch.load(path, map_location=self.device)
        c    = ckpt["config"]
        self._n_features = ckpt["n_features"]
        self.model = _TransformerNet(
            n_features=self._n_features,
            d_model=c["d_model"], n_heads=c["n_heads"],
            n_encoder_layers=c["n_layers"], d_ff=c["d_ff"],
            dropout=c["dropout"], n_classes=n_classes,
        ).to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()
        log.info("Transformer model loaded from %s", path)

    # ──────────────────────────────────────────────────────────────────────────

    def _make_loader(self, X, y, shuffle: bool) -> DataLoader:
        return DataLoader(
            TensorDataset(torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long)),
            batch_size=self.batch_size, shuffle=shuffle, num_workers=0,
        )

    def _train_epoch(self, loader, criterion, optimizer, scheduler) -> float:
        self.model.train()
        total = 0.0
        for bX, by in loader:
            bX, by = bX.to(self.device), by.to(self.device)
            optimizer.zero_grad()
            logits, _ = self.model(bX)
            loss = criterion(logits, by)
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total += loss.item() * len(bX)
        return total / max(len(loader.dataset), 1)

    def _eval_epoch(self, loader, criterion) -> Tuple[float, float]:
        self.model.eval()
        total_loss, correct, n = 0.0, 0, 0
        with torch.no_grad():
            for bX, by in loader:
                bX, by = bX.to(self.device), by.to(self.device)
                logits, _ = self.model(bX)
                total_loss += criterion(logits, by).item() * len(bX)
                correct    += (logits.argmax(1) == by).sum().item()
                n          += len(bX)
        return total_loss / max(n, 1), correct / max(n, 1)
