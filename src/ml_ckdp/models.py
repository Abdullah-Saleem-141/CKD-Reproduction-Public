"""Fresh estimators using the authors' protocol-specific constructor settings."""
import math

from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

MODELS = {"RF": RandomForestClassifier, "XGB": XGBClassifier, "GB": GradientBoostingClassifier,
          "AdaB": AdaBoostClassifier, "NB": GaussianNB, "SVM": SVC, "DT": DecisionTreeClassifier,
          "LR": LogisticRegression, "KNN": KNeighborsClassifier}
MAIN = ("RF", "GB", "AdaB", "NB", "SVM", "XGB", "DT")


def parameters(model, protocol):
    if protocol not in ("screen", "holdout", "cv") or model not in MODELS:
        raise ValueError("Unknown model or evaluation protocol")
    if protocol != "screen" and model not in MAIN:
        raise ValueError("LR and KNN are for screening only")
    if model == "SVM" and protocol != "screen":
        return {"probability": True}
    if protocol == "holdout" and model in ("RF", "GB", "AdaB", "XGB", "DT"):
        return {"random_state": 42}
    return {}


def make_model(model, protocol):
    kwargs = parameters(model, protocol)
    return MODELS[model](**kwargs)


def inventory():
    records = {}
    for protocol in ("screen", "holdout", "cv"):
        for name in (MODELS if protocol == "screen" else MAIN):
            model = make_model(name, protocol)
            # XGBoost uses a NaN missing-value sentinel. JSON numbers must be finite.
            effective = {k: "NaN" if isinstance(v, float) and math.isnan(v) else v
                         for k, v in model.get_params().items()}
            records[f"{protocol}-{name}"] = dict(
                estimator=type(model).__name__, explicit=parameters(name, protocol),
                effective=effective)
    return records
