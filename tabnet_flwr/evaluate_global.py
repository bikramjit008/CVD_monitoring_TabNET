# evaluate_global.py
import torch
import numpy as np
import pandas as pd
from tabnet_flwr.task import Net, detect_schema, _read_full_csv, set_weights
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from tabnet_flwr.logger import save_global_evaluation


# path to the final parameters: you must save these from Server (see note below)
PARAMS_NPY = "logs/final_params.npy"  # or wherever you saved
CSV_PATH = "data/diabetes_split_1.csv"

def load_params_numpy(path):
    return list(np.load(path, allow_pickle=True))

def build_test_loader(csv_path, test_size=0.2, seed=42):
    df = _read_full_csv(csv_path)
    schema = detect_schema(csv_path)
    X = df[schema["feature_cols"]].values.astype(np.float32)
    y = df[schema["target_col"]].values.astype(int)
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)
    scaler = StandardScaler()
    X_test = scaler.fit_transform(X_test).astype(np.float32)
    return torch.from_numpy(X_test).float(), y_test

def evaluate_global():
    # detect schema and build model
    schema = detect_schema(CSV_PATH)
    input_dim = schema["n_features"]
    n_classes = int(pd.read_csv(CSV_PATH, usecols=[schema["target_col"]])[schema["target_col"]].nunique())
    net = Net(input_dim=input_dim, n_classes=n_classes)
    # load params (must be saved by server)
    params = load_params_numpy(PARAMS_NPY)
    # Convert numpy list to state_dict ordering: we expect set_weights handles it
    set_weights(net, params)
    net.eval()
    X_test_t, y_test = build_test_loader(CSV_PATH)
    with torch.no_grad():
        logits, _ = net(X_test_t)
        probs = torch.nn.functional.softmax(logits, dim=1).cpu().numpy()
        preds = probs.argmax(axis=1)
    # compute metrics if you already compute them, otherwise reuse classification_report-based parsing
    from tabnet_flwr.task import compute_metrics  # if you have helper; otherwise compute manually here
    # We'll build a metrics dict (accuracy, precision, recall, f1, auc) if possible:
    metrics = {}
    try:
    # If you already have y_prob as 'probs'
       metrics = {
           "accuracy": float((preds == y_test).mean()),
        }
    # you can add precision/recall/f1/auc using sklearn functions if you want
    except Exception:
       pass

    # Save predictions and metrics to logs/
    save_global_evaluation(y_test, preds, y_prob=probs, metrics=metrics)

    # keep the existing prints for console
    print("Classification report:\n", classification_report(y_test, preds))
    print("Confusion matrix:\n", confusion_matrix(y_test, preds))

if __name__ == "__main__":
    evaluate_global()
