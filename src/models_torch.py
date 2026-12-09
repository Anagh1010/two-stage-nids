"""PyTorch deep learning architectures for Stage 1 (DeepMLP) and Stage 2 (Autoencoder)."""

from __future__ import annotations

import copy
from typing import Any, Literal, overload

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import get_torch_device


class DeepMLP(nn.Module):
    """Feedforward deep tabular classifier: Dense -> BatchNorm -> ReLU -> Dropout."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dims: tuple[int, ...] = (256, 128, 64),
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dims = hidden_dims
        self.dropout = dropout

        layers: list[nn.Module] = []
        in_d = input_dim
        for h in hidden_dims:
            layers.extend(
                [
                    nn.Linear(in_d, h),
                    nn.BatchNorm1d(h),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )
            in_d = h
        layers.append(nn.Linear(in_d, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BottleneckAutoencoder(nn.Module):
    """Symmetric bottleneck autoencoder trained exclusively on benign network flows.

    Uses LayerNorm (instead of BatchNorm) so single-flow inference is deterministic
    and invariant to batch size.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: tuple[int, ...] = (64, 32, 16),
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dims = tuple(hidden_dims)

        enc_layers: list[nn.Module] = []
        in_d = input_dim
        for h in self.hidden_dims:
            enc_layers.extend([nn.Linear(in_d, h), nn.LayerNorm(h), nn.ReLU()])
            in_d = h
        self.encoder = nn.Sequential(*enc_layers)

        dec_layers: list[nn.Module] = []
        rev_dims = list(reversed(self.hidden_dims[:-1]))
        in_d = self.hidden_dims[-1]
        for h in rev_dims:
            dec_layers.extend([nn.Linear(in_d, h), nn.LayerNorm(h), nn.ReLU()])
            in_d = h
        dec_layers.append(nn.Linear(in_d, input_dim))
        self.decoder = nn.Sequential(*dec_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return self.decoder(z)


def train_deep_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    num_classes: int,
    class_weights: np.ndarray | None = None,
    epochs: int = 30,
    batch_size: int = 512,
    lr: float = 1e-3,
    patience: int = 6,
    device: torch.device | None = None,
) -> tuple[DeepMLP, dict[str, list[float]]]:
    """Train DeepMLP for binary (num_classes=2) or multiclass classification."""
    device = device or get_torch_device()
    is_binary = num_classes == 2
    out_dim = 1 if is_binary else num_classes

    model = DeepMLP(input_dim=X_train.shape[1], output_dim=out_dim).to(device)

    if is_binary:
        if class_weights is not None:
            pos_w = torch.tensor(
                [float(class_weights[1] / max(class_weights[0], 1e-8))],
                dtype=torch.float32,
                device=device,
            )
            criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        else:
            criterion = nn.BCEWithLogitsLoss()
    else:
        weight_t = (
            torch.tensor(class_weights, dtype=torch.float32, device=device)
            if class_weights is not None
            else None
        )
        criterion = nn.CrossEntropyLoss(weight=weight_t)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    train_ds = TensorDataset(
        torch.from_numpy(X_train.astype(np.float32)),
        torch.from_numpy(
            y_train.astype(np.float32 if is_binary else np.int64)
        ),
    )
    val_ds = TensorDataset(
        torch.from_numpy(X_val.astype(np.float32)),
        torch.from_numpy(
            y_val.astype(np.float32 if is_binary else np.int64)
        ),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=1024, shuffle=False)

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    for _ in range(epochs):
        model.train()
        tr_loss_sum = 0.0
        tr_n = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            if is_binary:
                loss = criterion(logits.squeeze(-1), yb)
            else:
                loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_loss_sum += float(loss.item()) * len(xb)
            tr_n += len(xb)

        model.eval()
        val_loss_sum = 0.0
        val_n = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                logits = model(xb)
                if is_binary:
                    loss = criterion(logits.squeeze(-1), yb)
                else:
                    loss = criterion(logits, yb)
                val_loss_sum += float(loss.item()) * len(xb)
                val_n += len(xb)

        tr_loss = tr_loss_sum / max(tr_n, 1)
        val_loss = val_loss_sum / max(val_n, 1)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        scheduler.step(val_loss)

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, history


@torch.no_grad()
def predict_mlp_proba(
    model: DeepMLP,
    X: np.ndarray,
    batch_size: int = 2048,
    device: torch.device | None = None,
) -> np.ndarray:
    """Return predicted probabilities (shape (N,) for binary, (N, C) for multiclass)."""
    device = device or next(model.parameters()).device
    model.eval()
    X_arr = np.asarray(X, dtype=np.float32)
    outputs = []
    for start in range(0, len(X_arr), batch_size):
        xb = torch.from_numpy(X_arr[start : start + batch_size]).to(device)
        logits = model(xb)
        if model.output_dim == 1:
            probs = torch.sigmoid(logits.squeeze(-1))
        else:
            probs = torch.softmax(logits, dim=-1)
        outputs.append(probs.cpu().numpy())
    return np.concatenate(outputs, axis=0)


def train_autoencoder(
    X_train_benign: np.ndarray,
    X_val_benign: np.ndarray,
    hidden_dims: tuple[int, ...] = (64, 32, 16),
    epochs: int = 45,
    batch_size: int = 256,
    lr: float = 1e-3,
    patience: int = 7,
    device: torch.device | None = None,
) -> tuple[BottleneckAutoencoder, dict[str, list[float]]]:
    """Train BottleneckAutoencoder strictly on benign training flows."""
    device = device or get_torch_device()
    model = BottleneckAutoencoder(
        input_dim=X_train_benign.shape[1], hidden_dims=hidden_dims
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    train_ds = TensorDataset(torch.from_numpy(X_train_benign.astype(np.float32)))
    val_ds = TensorDataset(torch.from_numpy(X_val_benign.astype(np.float32)))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=1024, shuffle=False)

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    for _ in range(epochs):
        model.train()
        tr_sum = 0.0
        tr_n = 0
        for (xb,) in train_loader:
            xb = xb.to(device)
            optimizer.zero_grad()
            recon = model(xb)
            loss = criterion(recon, xb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_sum += float(loss.item()) * len(xb)
            tr_n += len(xb)

        model.eval()
        val_sum = 0.0
        val_n = 0
        with torch.no_grad():
            for (xb,) in val_loader:
                xb = xb.to(device)
                recon = model(xb)
                loss = criterion(recon, xb)
                val_sum += float(loss.item()) * len(xb)
                val_n += len(xb)

        tr_loss = tr_sum / max(tr_n, 1)
        val_loss = val_sum / max(val_n, 1)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        scheduler.step(val_loss)

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, history


@overload
def compute_reconstruction_errors(
    model: BottleneckAutoencoder,
    X: np.ndarray,
    batch_size: int = 2048,
    device: torch.device | None = None,
    return_per_feature: Literal[False] = False,
) -> np.ndarray: ...


@overload
def compute_reconstruction_errors(
    model: BottleneckAutoencoder,
    X: np.ndarray,
    batch_size: int = 2048,
    device: torch.device | None = None,
    *,
    return_per_feature: Literal[True],
) -> tuple[np.ndarray, np.ndarray]: ...


@torch.no_grad()
def compute_reconstruction_errors(
    model: BottleneckAutoencoder,
    X: np.ndarray,
    batch_size: int = 2048,
    device: torch.device | None = None,
    return_per_feature: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Compute aggregate MSE per flow and optionally per-feature squared error."""
    device = device or next(model.parameters()).device
    model.eval()
    X_arr = np.asarray(X, dtype=np.float32)
    mse_chunks = []
    sq_err_chunks = []

    for start in range(0, len(X_arr), batch_size):
        xb = torch.from_numpy(X_arr[start : start + batch_size]).to(device)
        recon = model(xb)
        sq_err = (xb - recon) ** 2
        mse = sq_err.mean(dim=-1)
        mse_chunks.append(mse.cpu().numpy())
        if return_per_feature:
            sq_err_chunks.append(sq_err.cpu().numpy())

    agg = np.concatenate(mse_chunks, axis=0)
    if return_per_feature:
        return agg, np.concatenate(sq_err_chunks, axis=0)
    return agg


def save_torch_checkpoint(
    path: Any,
    model: nn.Module,
    meta: dict[str, Any],
) -> None:
    """Save PyTorch model state_dict on CPU alongside architecture metadata."""
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"state_dict": state, "meta": meta}, path)


def load_autoencoder_checkpoint(
    path: Any,
    device: torch.device | None = None,
) -> tuple[BottleneckAutoencoder, dict[str, Any]]:
    """Load saved BottleneckAutoencoder checkpoint."""
    device = device or torch.device("cpu")
    if device.type == "cpu":
        torch.set_num_threads(1)
    ckpt = torch.load(path, map_location=device, weights_only=False)
    meta = ckpt["meta"]
    model = BottleneckAutoencoder(
        input_dim=int(meta["input_dim"]),
        hidden_dims=tuple(meta["hidden_dims"]),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, meta


def load_mlp_checkpoint(
    path: Any,
    device: torch.device | None = None,
) -> tuple[DeepMLP, dict[str, Any]]:
    """Load saved DeepMLP checkpoint."""
    device = device or torch.device("cpu")
    if device.type == "cpu":
        torch.set_num_threads(1)
    ckpt = torch.load(path, map_location=device, weights_only=False)
    meta = ckpt["meta"]
    model = DeepMLP(
        input_dim=int(meta["input_dim"]),
        output_dim=int(meta["output_dim"]),
        hidden_dims=tuple(meta.get("hidden_dims", (256, 128, 64))),
        dropout=float(meta.get("dropout", 0.25)),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, meta
