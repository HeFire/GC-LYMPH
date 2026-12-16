"""Inference for the two frozen gastric cancer models."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parent / "models"
GROUPS = {"Race": (0, 1, 2), "Histology": (0, 1, 2), "Marital.status": (1, 2, 3)}
BINARY = ["Gender", "Surgery", "Radiation", "Chemotherapy"]


def encode(endpoint, values):
    row = {}
    for name, lo, hi in [("Age", 18, 90), ("Tumor.size", 1, 290),
                         ("T.stage", 0, 3), ("N.stage", 0, 2)]:
        v = values[name]
        if not lo <= v <= hi or int(v) != v:
            raise ValueError(name)
        row[name] = v
    for name, levels in GROUPS.items():
        if endpoint == "CSS" and name == "Marital.status":
            continue
        if values[name] not in levels:
            raise ValueError(name)
        for level in levels[1:]:
            row[f"{name}_{level}"] = int(values[name] == level)
    for name in BINARY:
        if endpoint == "CSS" and name == "Gender":
            continue
        if values[name] not in (0, 1):
            raise ValueError(name)
        row[name] = values[name]
    return row


class Calculator:
    def __init__(self, endpoint):
        if endpoint not in ("OS", "CSS"):
            raise ValueError(endpoint)
        meta = json.loads((ROOT / f"{endpoint}.json").read_text())
        self.columns = meta["features"]
        self.times = np.asarray(meta["times"])
        self.hazard = np.r_[0., meta["hazard"]]
        self.model = xgb.Booster(params={"nthread": 2})
        self.model.load_model(ROOT / f"{endpoint}.ubj")
        if (self.model.feature_names != self.columns or len(self.hazard) != len(self.times)+1
                or not np.all(np.diff(self.times) > 0) or not np.all(np.diff(self.hazard) >= 0)):
            raise ValueError("Inconsistent model files")

    def evaluate(self, rows, months):
        x = pd.DataFrame(rows)[self.columns].astype(float)
        if not np.isfinite(x.values).all() or not np.all((0 <= np.asarray(months)) & (np.asarray(months) <= 60)):
            raise ValueError("Invalid inputs")
        data = xgb.DMatrix(x, nthread=2)
        risk = self.model.predict(data).astype(float)
        h = self.hazard[np.searchsorted(self.times, months, side="right")]
        prob = np.exp(-risk[:, None] * h)
        shap = self.model.predict(data, pred_contribs=True, approx_contribs=False).astype(float)
        if not np.isfinite(prob).all() or not np.allclose(shap.sum(axis=1), np.log(risk), atol=1e-5):
            raise ValueError("Model consistency check failed")
        return prob, shap
