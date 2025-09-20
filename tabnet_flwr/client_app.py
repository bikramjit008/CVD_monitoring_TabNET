# """Tabnet-Flwr: Flower client that uses TabNet Net from task.py"""

# import numpy as np
# import torch
# from flwr.client import ClientApp, NumPyClient
# from flwr.common import Context
# import pandas as pd
# from tabnet_flwr.logger import log_client_metrics


# from tabnet_flwr.task import Net, get_weights, load_data, set_weights, test, train, detect_schema, find_csv_path


# class FlowerClient(NumPyClient):
#     def __init__(self, net, trainloader, valloader, local_epochs, client_id=None):
#         self.net = net
#         self.trainloader = trainloader
#         self.valloader = valloader
#         self.local_epochs = local_epochs
#         self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
#         self.client_id = client_id
#         self.net.to(self.device)

#     def get_parameters(self, config=None):
#         return get_weights(self.net)

#     def fit(self, parameters, config):
#         set_weights(self.net, parameters)
#         train_loss = train(
#             self.net,
#             self.trainloader,
#             self.local_epochs,
#             self.device,
#         )
#         # After training locally, run local validation to compute metrics
#         val_loss, val_acc, y_true, y_prob = test(self.net, self.valloader, self.device)
#         # derive y_pred from y_prob (softmax)
#         y_pred = y_prob.argmax(axis=1) if y_prob.size else np.array([])
#         # compute detailed metrics
#         from tabnet_flwr.task import compute_metrics_from_predictions
#         metrics = compute_metrics_from_predictions(y_true, y_pred, y_prob)
#         # also include numeric loss and training_loss
#         metrics.update({"train_loss": float(train_loss), "val_loss": float(val_loss)})
#         return (
#             get_weights(self.net),
#             len(self.trainloader.dataset),
#             metrics,
#         )


#     def evaluate(self, parameters, config):
#        # set model params
#        set_weights(self.net, parameters)

#        # run the existing test() helper. It must return at least (val_loss, ..., y_true, y_prob)
#        val_loss, val_acc, y_true, y_prob = test(self.net, self.valloader, self.device)

#        # derive preds safely
#        y_pred = y_prob.argmax(axis=1) if getattr(y_prob, "size", None) else np.array([])

#        # compute whatever metrics helper you have
#        from tabnet_flwr.task import compute_metrics_from_predictions
#        metrics = compute_metrics_from_predictions(y_true, y_pred, y_prob)
#        metrics.update({"val_loss": float(val_loss) if val_loss is not None else None})

#        # try to get the round number from config if available
#        round_no = None
#        if isinstance(config, dict):
#            round_no = config.get("round")
#        else:
#            round_no = getattr(config, "round", None)

#        # determine number of examples in a safe way (no bare undefined names)
#        n_examples = locals().get("num_examples", None)
#        if n_examples is None:
#            try:
#                if hasattr(self.valloader, "dataset"):
#                    n_examples = len(self.valloader.dataset)
#                else:
#                    # sum batch sizes
#                    n_examples = int(sum(len(b[0]) for b in self.valloader))
#            except Exception:
#                n_examples = None

#        # import logger here (or import at top of file)
#        from tabnet_flwr.logger import log_client_metrics

#        # call logger using only defined variables
#        try:
#            log_client_metrics(
#                client_id=getattr(self, "client_id", None),
#                round_no=round_no,
#                num_examples=n_examples,
#                loss=float(val_loss) if val_loss is not None else None,
#                metrics=metrics,
#            )
#        except Exception:
#            # ensure logging never raises / breaks evaluate
#            pass

#        # Flower expects (loss, num_examples, metrics)
#        # Provide a best-effort integer for num_examples in the return value
#        num_examples_return = n_examples if isinstance(n_examples, int) else (len(self.valloader.dataset) if hasattr(self.valloader, "dataset") else None)

#        return float(val_loss), num_examples_return, metrics



# def client_fn(context: Context):
#     # Auto-detect CSV schema to build Net correctly
#     csv_path = find_csv_path()
#     schema = detect_schema(csv_path)
#     input_dim = schema["n_features"]

#     # Detect number of classes from CSV
#     try:
#         df_full = pd.read_csv(csv_path, usecols=[schema["target_col"]])
#         n_classes = int(df_full[schema["target_col"]].nunique())
#     except Exception:
#         n_classes = 2  # fallback

#     # Build model and load the partitioned data
#     net = Net(input_dim=input_dim, n_classes=n_classes)
#     partition_id = context.node_config["partition-id"]
#     num_partitions = context.node_config["num-partitions"]
#     trainloader, valloader = load_data(partition_id, num_partitions, csv_path=csv_path)
#     local_epochs = context.run_config["local-epochs"]

#     # Return Client instance
#     return FlowerClient(net, trainloader, valloader, local_epochs, client_id=partition_id).to_client()


# # Flower ClientApp
# app = ClientApp(client_fn)

# if __name__ == "__main__":
#     # If you want to run a client app directly:
#     app.run()
"""Tabnet-Flwr: Flower client that uses TabNet Net from task.py"""

import numpy as np
import torch
from flwr.client import ClientApp, NumPyClient
from flwr.common import Context
import pandas as pd
from tabnet_flwr.task import (
    Net, get_weights, load_data, set_weights,
    test, train, detect_schema, find_csv_path,
    compute_metrics_from_predictions
)
from tabnet_flwr.logger import log_client_metrics


class FlowerClient(NumPyClient):
    def __init__(self, net, trainloader, valloader, local_epochs, client_id=None):
        self.net = net
        self.trainloader = trainloader
        self.valloader = valloader
        self.local_epochs = local_epochs
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.client_id = client_id
        self.net.to(self.device)

    def get_parameters(self, config=None):
        return get_weights(self.net)

    def fit(self, parameters, config):
        set_weights(self.net, parameters)

        # Train
        train_out = train(
            self.net,
            self.trainloader,
            self.local_epochs,
            self.device
        )

        # Ensure train_out is a float
        if isinstance(train_out, tuple):
            train_loss = float(train_out[0])
        else:
            train_loss = float(train_out)

        # Validate (safely unpack)
        out = test(self.net, self.valloader, self.device)
        val_loss, val_acc, y_true, y_prob = out[:4]

        y_pred = y_prob.argmax(axis=1) if y_prob.size else np.array([])
        metrics = compute_metrics_from_predictions(y_true, y_pred, y_prob)
        metrics.update({"train_loss": train_loss, "val_loss": float(val_loss)})

        # Log client-side training metrics
        try:
            log_client_metrics(
                client_id=self.client_id,
                round_no=config.get("round", 0) if isinstance(config, dict) else 0,
                num_examples=len(self.trainloader.dataset),
                loss=float(val_loss),
                metrics=metrics,
            )
        except Exception:
            pass

        return (
            get_weights(self.net),
            len(self.trainloader.dataset),
            metrics,
        )

    def evaluate(self, parameters, config):
        set_weights(self.net, parameters)

        # Validation (safely unpack)
        out = test(self.net, self.valloader, self.device)
        val_loss, val_acc, y_true, y_prob = out[:4]

        y_pred = y_prob.argmax(axis=1) if y_prob.size else np.array([])
        metrics = compute_metrics_from_predictions(y_true, y_pred, y_prob)
        metrics.update({"val_loss": float(val_loss)})

        # Log client-side validation metrics
        try:
            log_client_metrics(
                client_id=self.client_id,
                round_no=config.get("round", 0) if isinstance(config, dict) else 0,
                num_examples=len(self.valloader.dataset),
                loss=float(val_loss),
                metrics=metrics,
            )
        except Exception:
            pass

        return float(val_loss), len(self.valloader.dataset), metrics


def client_fn(context: Context):
    # Auto-detect CSV schema to build Net correctly
    csv_path = find_csv_path()
    schema = detect_schema(csv_path)
    input_dim = schema["n_features"]

    # Detect number of classes from CSV
    try:
        df_full = pd.read_csv(csv_path, usecols=[schema["target_col"]])
        n_classes = int(df_full[schema["target_col"]].nunique())
    except Exception:
        n_classes = 2  # fallback

    # Build model and load partitioned data
    net = Net(input_dim=input_dim, n_classes=n_classes)
    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]
    trainloader, valloader = load_data(partition_id, num_partitions, csv_path=csv_path)
    local_epochs = context.run_config["local-epochs"]

    return FlowerClient(net, trainloader, valloader, local_epochs, client_id=partition_id).to_client()


# Flower ClientApp
app = ClientApp(client_fn)

if __name__ == "__main__":
    app.run()



