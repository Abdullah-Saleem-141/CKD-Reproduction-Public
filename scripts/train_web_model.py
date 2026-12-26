"""Validate the application contract and export our own data-only forest."""
import hashlib
import json
import sys
import traceback
import warnings
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src"), str(ROOT/"scripts")]
from ml_ckdp.data import load_raw
from ml_ckdp.evaluation import aggregate, metrics, splits
from ml_ckdp.evidence import DATA, digest, environment, original, save, seal, timestamp
from ml_ckdp.feature_selection import select
from ml_ckdp.models import make_model
from ml_ckdp.preprocessing import clean_raw, encode_features, impute, scale_features
from verify_phase5 import recount, same
from webapp import forest
from webapp.schema import EXAMPLES, ORDER


def fit_transform(train, y, dynamic):
    """All 24 fields are transformed independently. Export only selected coefficients."""
    encoded, mappings = encode_features(train)
    complete, fills = impute(encoded)
    scaled, scaler = scale_features(complete)
    names = select(1, scaled, y)[0] if dynamic else list(ORDER)
    def selected(array):
        return {name: float(array[scaled.columns.get_loc(name)]) for name in names}
    state = dict(order=names, mappings={k:v for k,v in mappings.items() if k+"_le" in names},
                 fill={k:fills[k] for k in names}, minimum=selected(scaler.data_min_),
                 maximum=selected(scaler.data_max_), scale=selected(scaler.scale_),
                 offset=selected(scaler.min_))
    return scaled[names], state


def apply_state(frame, state):
    transformed = {}
    for col in state["order"]:
        key = col.removesuffix("_le")
        values = frame[key]
        if key in state["mappings"]:
            if not values.dropna().isin(state["mappings"][key]).all():
                raise ValueError("Previously unseen category")
            values = values.map(state["mappings"][key])
        filled = values.astype(float).fillna(state["fill"][col])
        transformed[col] = filled * state["scale"][col] + state["offset"][col]
    return pd.DataFrame(transformed)


def evaluate(x, y, train, test, dynamic):
    if set(train) & set(test) or len(set(train)) != len(train):
        raise ValueError("Invalid partition")
    start = perf_counter()
    a, state = fit_transform(x.iloc[train], y.iloc[train], dynamic)
    b = apply_state(x.iloc[test], state)
    model = make_model("RF", "holdout")
    model.fit(a, y.iloc[train])
    fit_seconds = perf_counter()-start
    start = perf_counter()
    predictions = model.predict(b)
    seconds = perf_counter()-start
    scores = model.predict_proba(b)[:, 1]
    truth = y.iloc[test].tolist()
    values = metrics(truth, predictions, scores)
    fold = dict(train=train, rows=test, truth=truth, predictions=predictions.tolist(),
                scores=scores.tolist(), score_type="probability", metrics=values, state=state,
                training_counts=np.bincount(y.iloc[train]), testing_counts=np.bincount(truth),
                fit_and_transform_seconds=fit_seconds, predict_seconds=seconds)
    for name, expected in recount(fold, False).items():
        same(values[name], expected, name)
    check_export(model, state, x.iloc[test], b)
    return fold


def check_export(model, state, raw, expected):
    data = forest.serialize(model, state)
    reloaded = json.loads(data)
    records = raw.astype(object).where(raw.notna(), None).to_dict("records")
    rows = [forest.transform(reloaded["state"], row) for row in records]
    np.testing.assert_allclose(rows, expected.to_numpy(), rtol=0, atol=1e-12)
    scores = np.array([forest.probability(reloaded, row) for row in rows])
    np.testing.assert_allclose(scores, model.predict_proba(expected)[:, 1], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(scores > .5, model.predict(expected))
    return data


def validate(x, y, destination):
    train, reserved = splits("holdout", 70, len(y))[0]
    folds = [(train[a],train[b]) for a,b in KFold(10,shuffle=True,random_state=42).split(train)]
    np.testing.assert_array_equal(np.sort(np.concatenate([b for _,b in folds])), np.sort(train))
    summary = {}
    for key in ("fixed", "dynamic"):
        records = [evaluate(x,y,a,b,key=="dynamic") for a,b in folds]
        save(destination/(key+".json"), records)
        summary[key] = aggregate([r["metrics"] for r in records])
        print(key, "training validation", summary[key]["accuracy"], summary[key]["auc"],
              "widths", [len(r["state"]["order"]) for r in records], flush=True)
    save(destination/"validation.json",summary)
    # Fixed D1 is the prespecified reproduction target. Do not tune on reserved cases.
    outer = evaluate(x,y,train,reserved,False)
    save(destination/"reserved.json",outer)
    print("reserved",len(train),len(reserved),outer["metrics"],flush=True)


def train(destination):
    source = DATA / "kidney_disease.csv"
    fingerprint = original(source)
    x, y = clean_raw(load_raw(source))
    paths = [Path(__file__), ROOT/"webapp/schema.py", ROOT/"webapp/forest.py",
             ROOT/"scripts/verify_phase5.py", *sorted((ROOT/"src/ml_ckdp").glob("*.py"))]
    metadata = dict(id=destination.name, command=sys.orig_argv, raw_sha256=fingerprint,
                    environment=environment(), flask=version("flask"),
                    requirements=digest(ROOT/"requirements.txt"),
                    code={p.relative_to(ROOT).as_posix():digest(p) for p in paths},
                    settings=make_model("RF","holdout").get_params(), split_seed=42,
                    protocol="279 training, 10 shuffled inner folds, 121 reserved, final refit 400")
    save(destination/"plan.json",metadata)
    validate(x,y,destination)
    start = perf_counter()
    scaled, state = fit_transform(x,y,False)
    final = make_model("RF","holdout").fit(scaled,y)
    fit_seconds = perf_counter()-start
    data = check_export(final,state,x,scaled)
    sha = hashlib.sha256(data).hexdigest()
    model = json.loads(data)
    demos = {}
    for key, fields in EXAMPLES.items():
        direct = int(final.predict(apply_state(pd.DataFrame([fields]),state))[0])
        if forest.classify(model, fields) != direct:
            raise ValueError("Example parity failed")
        demos[key] = direct
    save(destination/"final.json",dict(rows=len(x),counts=np.bincount(y),classes=final.classes_,
         fit_seconds=fit_seconds, model_sha256=sha, params=final.get_params(), state=state,
         validation_sha256=digest(destination/"validation.json"), demos=demos))
    print("final",sha,"fit seconds",fit_seconds,"examples",demos,flush=True)
    if forest.PIN.read_text(encoding="ascii").strip() != sha:
        raise ValueError("Unexpected forest fingerprint. Review versions and validation evidence.")
    forest.MODEL.parent.mkdir(exist_ok=True,parents=True)
    if not forest.MODEL.exists():
        with forest.MODEL.open("xb") as handle:
            handle.write(data)
    if digest(forest.MODEL)!=sha:
        raise ValueError("Existing artifact differs. Preserved for investigation.")
    forest.load()


def main():
    folder=ROOT/"results/phase6"/("model_"+timestamp())
    folder.mkdir(parents=True)
    print(folder.relative_to(ROOT),flush=True)
    start=perf_counter()
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        try:
            train(folder)
        except Exception:
            save(folder/"error.json",dict(traceback=traceback.format_exc()))
            raise
        finally:
            save(folder/"execution.json",dict(seconds=perf_counter()-start,
                                              warnings=[str(w.message) for w in captured]))
            seal(folder)


if __name__=="__main__":
    main()
