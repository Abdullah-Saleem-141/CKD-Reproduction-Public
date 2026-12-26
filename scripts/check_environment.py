"""Check imports, package pins and the APIs referenced by the notebooks. No fits."""
import sys
from importlib import import_module, metadata
from pathlib import Path

root = Path(__file__).resolve().parents[1]
print(sys.version)
if sys.prefix == sys.base_prefix or sys.version_info[:2] != (3, 11):
    raise SystemExit("Use the isolated Python 3.11 environment")

for name in ("numpy", "pandas", "scipy", "scikit-learn", "xgboost", "matplotlib",
             "seaborn", "mlxtend", "statsmodels", "Flask"):
    import_module("sklearn" if name == "scikit-learn" else name.lower())
    print(name, metadata.version(name))

for module, symbol in (
    ("mlxtend.feature_selection", "SequentialFeatureSelector"),
    ("statsmodels.stats.multitest", "multipletests"),
    ("scipy.stats", "ttest_rel"),
    ("sklearn.feature_selection", "RFECV"),
    ("sklearn.model_selection", "KFold"),
    ("xgboost", "XGBClassifier"),
    ("pandas", "DataFrame"),
    ("flask", "Flask"),
):
    getattr(import_module(module), symbol)

if not hasattr(import_module("pandas").DataFrame, "append"):
    raise SystemExit("Historical DataFrame.append unavailable")
for line in (root / "requirements.txt").read_text().splitlines():
    if line and not line.startswith("#"):
        name, version = line.split("==")
        if metadata.version(name) != version:
            raise SystemExit(f"Version mismatch for {name}")
print("Imports, required symbols and recorded pins OK")
