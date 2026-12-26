"""Data-only export of our fitted binary forest. No pickle or model uploads."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .schema import ORDER, RAW

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "artifacts/web/forest.json"
PIN = ROOT / "configs/web_model.sha256"


def serialize(model, state):
    if list(model.classes_) != [0, 1] or list(model.feature_names_in_) != state["order"]:
        raise ValueError("Unexpected model contract")
    trees = []
    for estimator in model.estimators_:
        t = estimator.tree_
        nodes = []
        for i in range(t.node_count):
            if t.children_left[i] == -1:
                counts = t.value[i, 0]
                nodes.append([float(counts[1] / counts.sum())])
            else:
                nodes.append([int(t.feature[i]), float(t.threshold[i]),
                              int(t.children_left[i]), int(t.children_right[i])])
        trees.append(nodes)
    data = dict(version=1, classes=[0, 1], state=state, trees=trees)
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def load():
    # Pin the bytes in the reviewed project independently of the ignored artifact.
    data = MODEL.read_bytes()
    if hashlib.sha256(data).hexdigest() != PIN.read_text(encoding="ascii").strip():
        raise ValueError("Unverified demonstration model")
    model = json.loads(data)
    if (model["version"] != 1 or model["classes"] != [0, 1] or
            tuple(model["state"]["order"]) != ORDER or len(model["trees"]) != 100):
        raise ValueError("Invalid D1 contract")
    return model


def transform(state, raw):
    values = []
    for col in state["order"]:
        name = col.removesuffix("_le")
        x = raw[name]
        if x is None or (isinstance(x, float) and math.isnan(x)):
            x = state["fill"][col]
        elif name in state["mappings"]:
            x = state["mappings"][name][x]
        values.append(float(x) * state["scale"][col] + state["offset"][col])
    return values


def probability(model, values):
    # sklearn trees compare float32 samples against float64 thresholds.
    row = np.asarray(values, dtype=np.float32)
    if row.shape != (len(model["state"]["order"]),) or not np.isfinite(row).all():
        raise ValueError("Invalid model input")
    total = 0.
    for nodes in model["trees"]:
        node = nodes[0]
        while len(node) != 1:
            feature, split, left, right = node
            node = nodes[left if row[feature] <= split else right]
        total += node[0]
    return total / len(model["trees"])


def classify(model, fields):
    if set(fields) != set(RAW):
        raise ValueError("Unexpected clinical fields")
    return int(probability(model, transform(model["state"], fields)) > .5)
