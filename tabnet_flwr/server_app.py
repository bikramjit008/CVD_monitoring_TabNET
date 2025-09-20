"""Tabnet-Flwr: Flower ServerApp wrapper."""

import csv
from tabnet_flwr.logger import log_round_metrics
import os
from typing import List, Dict
from flwr.common import Parameters
from flwr.common import Scalar
from flwr.common.typing import Metrics
from flwr.common import Context
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.server.strategy import FedAvg


LOGS_PATH = "logs"
LOG_CSV = os.path.join(LOGS_PATH, "round_metrics.csv")
os.makedirs(LOGS_PATH, exist_ok=True)

def aggregate_metrics(eval_metrics):
    """
    eval_metrics is a list of tuples (config, metrics_dict).
    We only care about metrics_dict here.
    """
    if not eval_metrics:
        return {}

    # unpack just the dict part
    dicts = [m for _, m in eval_metrics]

    # collect all keys
    keys = set().union(*dicts)
    agg = {}
    for k in keys:
        vals = [d.get(k) for d in dicts if d.get(k) is not None]
        numeric_vals = [v for v in vals if isinstance(v, (int, float))]
        if numeric_vals:
            agg[k] = float(sum(numeric_vals) / len(numeric_vals))
        else:
            agg[k] = None

    # attempt to infer total examples if clients reported it (common key names)
    total_examples = None
    try:
        # sum any numeric 'num_examples' fields present in per-client metric dicts
        nums = [d.get("num_examples") for d in dicts if isinstance(d.get("num_examples"), (int, float))]
        if nums:
            total_examples = int(sum(nums))
        else:
            # fallback to other common key name(s)
            nums2 = [d.get("num_samples") for d in dicts if isinstance(d.get("num_samples"), (int, float))]
            if nums2:
                total_examples = int(sum(nums2))
    except Exception:
        total_examples = None

    # try to extract a round number from any config object (first elements of eval_metrics)
    round_no = None
    for cfg, _ in eval_metrics:
        if isinstance(cfg, dict):
            for key in ("round", "round_no", "round_number", "server_round"):
                if key in cfg:
                    round_no = cfg.get(key)
                    break
        else:
            # try attributes (for context-like objects)
            for attr in ("round", "round_no", "round_number", "server_round"):
                round_no = getattr(cfg, attr, None)
                if round_no is not None:
                    break
        if round_no is not None:
            break

    # safe: agg is the aggregated metrics dict we built above
    # pick a loss from agg if present
    agg_loss = agg.get("loss") if isinstance(agg, dict) else None

    # persist aggregated round metrics (non-intrusive)
    try:
        log_round_metrics(
            round_no=round_no,
            num_examples=total_examples,
            metrics=agg,
            loss=agg_loss,
        )
    except Exception:
        # never let logging break aggregation; ignore logging errors
        pass

    return agg


def server_fn(context: Context):
    # Read from config
    num_rounds = context.run_config["num-server-rounds"]
    fraction_fit = context.run_config["fraction-fit"]

    # Do NOT instantiate the heavy TabNet model on the server to avoid
    # device / library construction issues. Let clients supply parameters.
    # initial_parameters left as None so FedAvg will accept client parameters.
    strategy = FedAvg(
      fraction_fit=fraction_fit,
      fraction_evaluate=1.0,
      min_available_clients=2,
      initial_parameters=None,
      evaluate_metrics_aggregation_fn=aggregate_metrics,
)
    config = ServerConfig(num_rounds=num_rounds)

    return ServerAppComponents(strategy=strategy, config=config)

# Create ServerApp
app = ServerApp(server_fn=server_fn)

if __name__ == "__main__":
    # Use default args (you can change host/port via environment or CLI options)
    app.run()

