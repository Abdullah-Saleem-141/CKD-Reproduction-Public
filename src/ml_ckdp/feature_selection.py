"""Independent selectors for Halder et al., Table 4 and Feature Selection cells 1–20."""
import numpy as np
import pandas as pd
from mlxtend.feature_selection import SequentialFeatureSelector
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFECV, SelectFpr, VarianceThreshold, chi2
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import check_cv

from .preprocessing import FEATURES

# Release headers, in original column order. Used only for the faithful schema branch.
PUBLISHED = {
    1: "age bp sg al su bgr bu sc sod pot hemo wc rbc_le pc_le pcc_le ba_le htn_le dm_le cad_le appet_le pe_le ane_le".split(),
    2: "sg al su bgr bu sc hemo pcv rc pc_le pcc_le ba_le htn_le dm_le cad_le appet_le pe_le ane_le".split(),
    3: "rbc_le pc_le htn_le dm_le appet_le pe_le ane_le".split(),
    4: "sg al bgr bu sc sod hemo pcv rc htn_le dm_le".split(),
    5: "bp sg al bgr bu sc hemo htn_le dm_le appet_le ane_le".split(),
    6: "htn_le dm_le".split(),
    7: "bp al bgr sc pot wc pc_le htn_le dm_le appet_le pe_le".split(),
}


def validate(x, y):
    if tuple(x.columns) != FEATURES or not x.index.is_unique or not x.index.equals(y.index):
        raise ValueError("Expected aligned labels and 24 clinical columns in order")
    if set(y) != {0, 1} or not all(pd.api.types.is_numeric_dtype(t) for t in x.dtypes):
        raise ValueError("Expected binary labels and numeric predictors")
    values = x.to_numpy()
    if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1 + 1e-12:
        raise ValueError("Expected finite MinMax input")


def project(x, y, names):
    validate(x, y)
    if list(names) != [c for c in FEATURES if c in names]:
        raise ValueError("Unknown, duplicated or reordered predictor")
    return x.loc[:, list(names)].assign(label=y)


def select(method, x, y):
    """Return the calculated mask in input order and the evidence behind it."""
    validate(x, y)
    if method == 1:
        matrix = x.corr()
        # Every earlier column counts, even one that itself will be discarded.
        pairs = [(earlier, later) for i, later in enumerate(x)
                 for earlier in x.columns[:i] if abs(matrix.at[earlier, later]) >= .7]
        removed = {later for _, later in pairs}
        return [c for c in x if c not in removed], dict(threshold=.7, pairs=pairs,
                                                       scores=matrix.to_numpy())
    if method == 2:
        test = SelectFpr(chi2, alpha=.05).fit(x, y)
        info = dict(alpha=test.alpha, scores=test.scores_, p_values=test.pvalues_)
    elif method == 3:
        test = VarianceThreshold(.1).fit(x)
        info = dict(threshold=test.threshold, scores=test.variances_)
    elif method == 4:
        forest = RandomForestClassifier(n_estimators=10, n_jobs=-1, random_state=13)
        test = RFECV(forest, min_features_to_select=4, cv=5, scoring="accuracy", n_jobs=-1)
        test.fit(x, y)
        info = dict(forest=forest.get_params(), cv=str(check_cv(test.cv, y, classifier=True)),
                    scoring=test.scoring, step=test.step, min_features=test.min_features_to_select,
                    n_jobs=test.n_jobs, ranks=test.ranking_, scores=test.cv_results_["mean_test_score"],
                    folds=test.cv_results_)
    elif method == 5:
        search = SequentialFeatureSelector(LinearRegression(), k_features=11,
                                           forward=True, floating=False, cv=0).fit(x, y)
        steps = [search.subsets_[k] for k in range(1, 12)]
        return list(search.k_feature_names_), dict(
            cv=search.cv, scoring=search.scoring, subsets=[s["feature_names"] for s in steps],
            scores=[s["avg_score"] for s in steps])
    elif method in (6, 7):
        model, cutoff = (Lasso(alpha=.01), .1) if method == 6 else (Ridge(alpha=.3), 0)
        coefficients = model.fit(x, y).coef_
        return list(x.columns[coefficients > cutoff]), dict(
            threshold=cutoff, params=model.get_params(), scores=coefficients)
    else:
        raise ValueError("Expected selector 1 through 7")
    return list(x.columns[test.get_support()]), info


def compare_dataset(actual, release):
    """Compare common features by name. Report order and membership separately."""
    for frame in (actual, release):
        if frame.columns[-1] != "label" or not frame.columns.is_unique:
            raise ValueError("Invalid selection output")
    columns = list(actual.columns[:-1])
    expected = list(release.columns[:-1])
    common = [c for c in expected if c in columns]
    delta = np.abs(actual[common].to_numpy() - release[common].to_numpy())
    return dict(rows=len(actual), predictors=len(columns), expected=len(expected),
                missing=[c for c in expected if c not in columns],
                extra=[c for c in columns if c not in expected],
                same_order=columns == expected, common_in_order=common == [c for c in columns if c in expected],
                labels_equal=actual.label.equals(release.label), common_cells=delta.size,
                exact=int((delta == 0).sum()), max_abs=float(delta.max(initial=0)),
                over_half_9dp=int((delta > 5.00001e-10).sum()))
