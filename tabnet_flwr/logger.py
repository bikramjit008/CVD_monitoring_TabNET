# tabnet_flwr/logger.py
import os
import pandas as pd
from datetime import datetime
from typing import Optional, Dict, Any, Iterable

LOGS_DIR = "logs"
os.makedirs(LOGS_DIR, exist_ok=True)

CLIENT_CSV = os.path.join(LOGS_DIR, "client_metrics.csv")
ROUND_CSV = os.path.join(LOGS_DIR, "round_metrics.csv")
GLOBAL_METRICS_CSV = os.path.join(LOGS_DIR, "global_metrics.csv")
GLOBAL_PRED_CSV = os.path.join(LOGS_DIR, "global_predictions.csv")
CLIENT_PRED_CSV = os.path.join(LOGS_DIR, "client_predictions.csv")  # optional combined per-client preds

def _append_row(csv_path: str, row: Dict[str, Any], cols: Optional[Iterable[str]] = None):
    """Append single row (dict) to csv_path. Create file with header if missing."""
    df = pd.DataFrame([row])
    header = not os.path.exists(csv_path)
    df.to_csv(csv_path, mode="a", header=header, index=False)

def log_client_metrics(
    client_id: Any,
    round_no: Optional[int],
    num_examples: Optional[int],
    loss: Optional[float],
    metrics: Optional[Dict[str, Any]],
    extra: Optional[Dict[str, Any]] = None,
):
    """
    Save per-client evaluation/training metrics to client_metrics.csv.
    metrics should be a dict like {"accuracy":.., "precision":.., ...}
    """
    row = {
        "timestamp": datetime.utcnow().isoformat(),
        "client_id": client_id,
        "round": round_no,
        "num_examples": num_examples,
        "loss": loss,
    }
    if metrics:
        row.update(metrics)
    if extra:
        row.update(extra)
    _append_row(CLIENT_CSV, row)

def log_round_metrics(
    round_no: Optional[int],
    num_examples: Optional[int],
    metrics: Optional[Dict[str, Any]],
    loss: Optional[float] = None,
    extra: Optional[Dict[str, Any]] = None,
):
    """
    Save aggregated round/global metrics to round_metrics.csv.
    """
    row = {
        "timestamp": datetime.utcnow().isoformat(),
        "round": round_no,
        "num_examples": num_examples,
        "loss": loss,
    }
    if metrics:
        row.update(metrics)
    if extra:
        row.update(extra)
    _append_row(ROUND_CSV, row)

def save_global_evaluation(y_true, y_pred, y_prob=None, metrics: Optional[Dict[str, Any]] = None):
    """
    Save global evaluation predictions and a row to global_metrics.csv.
    - y_true, y_pred: 1D arrays / lists
    - y_prob: possibly Nx2 array or 1D of positive class prob
    """
    # preds dataframe
    df = pd.DataFrame({"y_true": list(y_true), "y_pred": list(y_pred)})
    if y_prob is not None:
        # try to get positive-class prob as single column
        import numpy as _np
        y_prob_arr = _np.asarray(y_prob)
        if y_prob_arr.ndim == 2 and y_prob_arr.shape[1] > 1:
            pos = y_prob_arr[:, 1]
        else:
            pos = y_prob_arr.ravel()
        df["y_prob_pos"] = list(pos)
    # append predictions to GLOBAL_PRED_CSV
    header = not os.path.exists(GLOBAL_PRED_CSV)
    df.to_csv(GLOBAL_PRED_CSV, mode="a", header=header, index=False)

    # append metrics row
    row = {"timestamp": datetime.utcnow().isoformat(), "num_examples": len(df)}
    if metrics:
        row.update(metrics)
    _append_row(GLOBAL_METRICS_CSV, row)
