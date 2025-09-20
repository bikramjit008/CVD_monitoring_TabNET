"""TabNet + dataset + training helpers for tabnet-flwr app.

Auto-detects schema and supports:
 - CSV with or without a partition column.
 - Auto-detect target column (now includes 'HeartDiseaseorAttack').
 - Produces DataLoaders for a requested partition id (IID sharding if no partition column).
"""

from collections import OrderedDict
from typing import Tuple, Optional, Dict
import os
from torch.utils.data import WeightedRandomSampler
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

# ---------------------------
# Use our scratch TabNet (no pytorch-tabnet)
# ---------------------------
from tabnet_flwr.tabnet_scratch import TabNetClassifier

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Training on {device}")


# ---------------------------
# Config / environment
# ---------------------------
DEFAULT_CSV_PATHS = [
    os.environ.get("TABNET_CSV_PATH", ""),
    "data/diabetes_split_1.csv",
    "diabetes_split_1.csv",
    "data/diabetes.csv",
    "diabetes.csv",
]

CANDIDATE_TARGETS = [
    "HeartDiseaseorAttack",
    "Diabetes_012",
    "Diabetes",
    "Outcome",
    "outcome",
    "target",
    "label",
    "y",
    "class",
]

PARTITION_CANDIDATES = ["partition", "partition_id", "shard", "client_id"]

# ---------------------------
# CSV schema detection
# ---------------------------
def find_csv_path() -> Optional[str]:
    for p in DEFAULT_CSV_PATHS:
        if p and os.path.exists(p):
            return p
    return None


def detect_schema(csv_path: str) -> Dict:
    df = pd.read_csv(csv_path, nrows=5)
    cols = list(df.columns)

    partition_col = None
    for candidate in PARTITION_CANDIDATES:
        if candidate in cols:
            partition_col = candidate
            break

    target_col = None
    for t in CANDIDATE_TARGETS:
        if t in cols:
            target_col = t
            break
    if target_col is None:
        target_col = cols[-1]

    feature_cols = [c for c in cols if c not in {partition_col, target_col}]
    return {
        "csv_path": csv_path,
        "partition_col": partition_col,
        "target_col": target_col,
        "feature_cols": feature_cols,
        "n_features": len(feature_cols),
        "n_columns": len(cols),
    }

# ---------------------------
# Net: TabNet wrapper
# ---------------------------
class Net(nn.Module):
    """Scratch-built TabNet classifier wrapper with safe MLP fallback."""

    def __init__(
        self,
        input_dim: int = 21,
        n_classes: int = 2,
        n_d: int = 32,
        n_a: int = 32,
        n_steps: int = 5,
        gamma: float = 1.5,
        cat_idxs: list = None,
        cat_dims: list = None,
        cat_emb_dim: list = None,
        mask_type: str = "entmax",
        virtual_bs: int = 32,
        dropout: float = 0.1
    ):
        super().__init__()

        self.input_dim = int(input_dim)
        self._using_tabnet = False
        if cat_dims is not None and cat_emb_dim is None:
            auto_emb = []
            for cd in cat_dims:
                # embedding heuristic: min(50, (cardinality+1)//2) but keep at least 1
                try:
                    dim = max(1, min(50, (int(cd) + 1) // 2))
                except Exception:
                    dim = 8
                auto_emb.append(dim)
            cat_emb_dim = auto_emb
        if virtual_bs is None:
            # prefer 64, but smaller if dataset small — user can override
            virtual_bs = 64

        try:
            self.backbone = TabNetClassifier(
                input_dim=input_dim,
                n_classes=n_classes,
                n_d=n_d, n_a=n_a,
                n_steps=n_steps,
                gamma=gamma,
                n_shared=2,
                n_independent=2,
                cat_idxs=cat_idxs,
                cat_dims=cat_dims,
                cat_emb_dim=cat_emb_dim,
                mask_type=mask_type,
                virtual_bs=virtual_bs,
                momentum= 0.02,
                dropout= dropout
            )
            self._using_tabnet = True
            print("[Net] Using scratch TabNet backbone.")
        except Exception as e:
            #print("[Net] Warning: TabNet init failed. Falling back to MLP. Exception:", repr(e))
            self.mlp = nn.Sequential(
                nn.Linear(self.input_dim, 256),
                nn.BatchNorm1d(256),
                nn.LeakyReLU(),
                nn.Dropout(0.3),

                nn.Linear(256, 128),
                nn.BatchNorm1d(128),
                nn.LeakyReLU(),
                nn.Dropout(0.3),

                nn.Linear(128, 64),
                nn.BatchNorm1d(64),
                nn.LeakyReLU(),
                nn.Dropout(0.3),
            )
            self.head = nn.Linear(64, n_classes)
            self._using_tabnet = False

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._using_tabnet:
            logits, m_loss = self.backbone(x)
            return logits, m_loss
        else:
            out = self.mlp(x)
            logits = self.head(out)
            m_loss = torch.tensor(0.0, device=x.device)
            return logits, m_loss
#Early stopping
class EarlyStopping:
    def __init__(self, patience=5, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0
        self.early_stop = False

    def __call__(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True



# ---------------------------
# Data loading
# ---------------------------
def _read_full_csv(csv_path: str) -> pd.DataFrame:
    return pd.read_csv(csv_path)



def load_data(partition_id: int, num_partitions: int, csv_path: Optional[str] = None,
              val_size: float = 0.2, seed: int = 42):
    if csv_path is None:
        csv_path = find_csv_path()
    if csv_path is None or not os.path.exists(csv_path):
        raise FileNotFoundError("CSV file not found.")

    df = _read_full_csv(csv_path)
    schema = detect_schema(csv_path)
    target_col = schema["target_col"]
    feat_cols = schema["feature_cols"]

    # Use stratified split on the full dataset
    X_all = df[feat_cols].values.astype(np.float32)
    y_all = df[target_col].values.astype(int)

    X_train_all, X_val, y_train_all, y_val = train_test_split(
        X_all, y_all, test_size=val_size, random_state=seed, stratify=y_all
    )

    # Partition training set equally by index (IID-like, still balanced globally)
    n = len(X_train_all)
    shard_size = max(1, n // num_partitions)
    start = partition_id * shard_size
    end = (partition_id + 1) * shard_size if partition_id < num_partitions - 1 else n
    X_train, y_train = X_train_all[start:end], y_train_all[start:end]

    # Scale
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_val = scaler.transform(X_val).astype(np.float32)

    # Build torch datasets
    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))

    # ✅ Add class balancing with WeightedRandomSampler
    class_counts = np.bincount(y_train)
    class_weights = 1.0 / class_counts
    sample_weights = class_weights[y_train]
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)

    trainloader = DataLoader(train_ds, batch_size=32, sampler=sampler)
    valloader = DataLoader(val_ds, batch_size=64, shuffle=False)

    return trainloader, valloader



# ---------------------------
# Train / Test helpers
# ---------------------------
def train(
    net: nn.Module,
    trainloader: DataLoader,
    epochs: int,
    device: torch.device,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    patience: int = 5,
    valloader: DataLoader = None,
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    net.to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_loss = float("inf")
    patience_counter = 0
    running_loss, seen = 0.0, 0

    for epoch in range(epochs):
        # --- Training ---
        net.train()
        epoch_loss = 0.0
        for xb, yb in trainloader:
            xb, yb = xb.to(device).float(), yb.to(device).long()
            optimizer.zero_grad()
            logits, m_loss = net(xb)
            ce = F.cross_entropy(logits, yb)
            loss = ce + 1e-4 * m_loss
            loss.backward()
            optimizer.step()
            b = xb.size(0)
            epoch_loss += loss.item() * b
            running_loss += loss.item() * b
            seen += b

        train_loss = epoch_loss / len(trainloader.dataset)

        # --- Validation (use test()) ---
        val_loss, val_acc, y_true, y_prob = 0.0, 0.0, np.array([]), np.array([])
        if valloader is not None:
            val_loss, val_acc, y_true, y_prob = test(net, valloader, device)
            print(f"[Epoch {epoch+1}] Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
            if val_loss < best_val_loss - 1e-4:
                best_val_loss = val_loss
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print("⏹️ Early stopping triggered")
                    break
        else:
            print(f"[Epoch {epoch+1}] Train Loss: {train_loss:.4f}")

    return train_loss, val_acc, y_true, y_prob




def test(net: nn.Module, testloader: DataLoader, device: torch.device):
    net.to(device)
    net.eval()
    total_loss, correct, total = 0.0, 0, 0
    y_trues, y_probs = [], []

    with torch.no_grad():
        for xb, yb in testloader:
            xb, yb = xb.to(device).float(), yb.to(device).long()
            logits, m_loss = net(xb)
            ce = F.cross_entropy(logits, yb)
            loss = ce + 1e-4 * m_loss

            b = xb.size(0)
            total_loss += loss.item() * b

            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = probs.argmax(axis=1)

            y_trues.append(yb.cpu().numpy())
            y_probs.append(probs)

            correct += (preds == yb.cpu().numpy()).sum().item()
            total += b

    if total == 0:
        return 0.0, 0.0, np.array([]), np.array([])

    y_true_arr = np.concatenate(y_trues, axis=0)
    y_prob_arr = np.vstack(y_probs) if y_probs else np.array([])
    val_loss = total_loss / total
    val_acc = correct / total

    return val_loss, val_acc, y_true_arr, y_prob_arr



# ---------------------------
# Federated utilities
# ---------------------------
def get_weights(net: nn.Module):
    """
    Return a list of numpy arrays (in same order as net.state_dict()).
    Ensures numpy dtype is a float32 / int64 type consistent with model tensors.
    """
    state = net.state_dict()
    weights = []
    for k, v in state.items():
        # move to cpu and convert to numpy
        arr = v.detach().cpu().numpy()
        # Cast floating arrays to float32 to avoid float64 issues
        if np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float32)
        weights.append(arr)
    return weights


def set_weights(net: nn.Module, parameters):
    """
    Set weights into `net` from a list of numpy arrays. This will use the dtype
    of the target state_dict tensors (if possible) and place them on the same device.
    """
    state = net.state_dict()
    if len(parameters) != len(state):
        raise ValueError(
            f"set_weights: parameters length ({len(parameters)}) != state_dict len ({len(state)})"
        )
    new_state = OrderedDict()
    for (k, target_tensor), param in zip(state.items(), parameters):
        # Convert numpy param -> torch tensor using the dtype of target_tensor when possible
        target_dtype = target_tensor.dtype
        try:
            t = torch.tensor(param, dtype=target_dtype)
        except Exception:
            # Fallback: let torch infer, but log a helpful message
            t = torch.tensor(param)
        # Move to same device as target tensor
        device = target_tensor.device if hasattr(target_tensor, "device") else torch.device("cpu")
        new_state[k] = t.to(device)
    net.load_state_dict(new_state, strict=True)

def compute_metrics_from_predictions(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray = None) -> dict:
    metrics = {}
    try:
        metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
        avg = "binary" if len(np.unique(y_true)) == 2 else "weighted"
        metrics["precision"] = float(precision_score(y_true, y_pred, average=avg, zero_division=0))
        metrics["recall"] = float(recall_score(y_true, y_pred, average=avg, zero_division=0))
        metrics["f1"] = float(f1_score(y_true, y_pred, average=avg, zero_division=0))
        if y_prob is not None and y_prob.size > 0:
            try:
                pos_prob = y_prob[:, 1] if y_prob.ndim == 2 and y_prob.shape[1] > 1 else y_prob.ravel()
                metrics["auc"] = float(roc_auc_score(y_true, pos_prob))
            except Exception:
                metrics["auc"] = None
    except Exception:
        metrics = {"accuracy": None, "precision": None, "recall": None, "f1": None, "auc": None}
    return metrics
