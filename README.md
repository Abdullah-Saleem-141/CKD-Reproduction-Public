# Chronic kidney disease classification | Reproduction study

This project tests whether published chronic kidney disease classifications can be recovered from the released methods and data. The Flask app is an educational demonstration. Use synthetic cases only.

![Interface preview: ckd](docs/screenshots/ckd-preview.webp)

*CKD prediction form from the educational Flask demo.*

![Model comparison from the reproduced study](reports/fresh02/figure2.png)

This public snapshot includes the Python implementation, Flask interface, aggregate results and verification scripts. Private coursework, Git history, patient records, model files and upstream source archives are excluded. You can check the reported aggregates without installing dependencies. Training, the web demo and some tests require the separate inputs described below.

## 1. Check the results

Run from the project root in Windows CMD. The first check uses only the Python standard library.

```bat
python -I -B scripts\check_final_reports.py
```

| Comparison with Tables 3, 5 and 9 | Strict matches | Within one percentage point |
|---|---:|---:|
| [Historical run](reports/phase5/comparisons.csv) | 144/357 | 274/357 |
| [Fresh run](reports/fresh02/comparisons.csv) | 143/357 (40.06%) | 272/357 (76.19%) |

Strict matches include 89 exact and 54 rounded values in the fresh run. These measure agreement with the paper. The [main study](reports/fresh02/aggregates.csv) and [stratified supplement](reports/strat02/stratified.csv) completed 964 configurations and 11,541 outer fits. At 70% training, Random Forest classified 121/121 correctly on D1 and 98/121 on D6. Under the same features and partitions, 42 of 85 larger gaps exceed D6 bounds. 43 remain unexplained.

## 2. Install once

Use [uv](https://docs.astral.sh/uv/getting-started/installation/) on Windows x64. If the verified environment exists, skip creation and installation. Set the thread limits in each session.

```bat
uv venv --python 3.11.18 .venv
uv pip install --only-binary :all: --python .venv\Scripts\python.exe -r requirements.txt
uv pip check --python .venv\Scripts\python.exe
set OMP_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
set MKL_NUM_THREADS=1
set LOKY_MAX_CPU_COUNT=1
set MPLBACKEND=Agg
set "MPLCONFIGDIR=%CD%\.tools\mpl"
.venv\Scripts\python.exe -I -B scripts\check_environment.py
```

## 3. Obtain the data

[UCI Chronic Kidney Disease](https://doi.org/10.24432/C5G020) by Rubini, Soundarapandian and Eswaran (2015) is [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). For the identity check, extract both ARFFs from the [UCI archive](https://archive.ics.uci.edu/static/public/336/chronic+kidney+disease.zip) into `datasets/raw/uci/`. Run `scripts/verify_uci.py` with the author CSV present.

For the study, obtain the ten unmodified CSVs from the [pinned authors’ data folder](https://github.com/rajib1346/MLCkd-Source_Code/tree/65b70637ab1c994f17bf6109e13f08352f897898/Datasets) where authorized. Save them under `datasets/` with original names and line endings. The app only needs `kidney_disease.csv`. UCI files match after normalization but have different bytes. Keep upstream materials and trained models private. Never load the original pickle.

## 4. Test and train a small experiment

Paste only the preceding run name at each prompt. Full reference tests also use [pinned local sources](docs/inputs.sha256). Tests that require the dataset or original research inputs may fail or skip if those files are absent.

```bat
.venv\Scripts\python.exe -I -B scripts\check_inputs.py --datasets-only
.venv\Scripts\python.exe -I -B -m unittest discover -s tests -v
.venv\Scripts\python.exe -I -B scripts\run_preprocessing.py
set /p "PRE=Enter faithful_ run name: "
.venv\Scripts\python.exe -I -B scripts\run_feature_selection.py --phase3 %PRE%
set /p "FEATURES=Enter features_ run name: "
.venv\Scripts\python.exe -I -B scripts\run_experiments.py --mode smoke --features %FEATURES% --source A
set /p "SMOKE=Enter experiments_ run name: "
.venv\Scripts\python.exe -I -B scripts\verify_phase4.py --smoke %SMOKE%
```

Expect 12 checkpoints and 30 fits. For full runs, see the options in scripts/run_phase5.py and scripts/run_stratified.py. Use new run names to preserve previous evidence.

## 5. Run the Flask app

If the verified local model is already installed, run just the last command. Open http://127.0.0.1:5000/ and stop with Ctrl+C.

```bat
.venv\Scripts\python.exe -I -B scripts\train_web_model.py
set /p "MODEL=Enter model_ run name: "
.venv\Scripts\python.exe -I -B scripts\check_web_model.py %MODEL%
.venv\Scripts\python.exe -I -B webapp\app.py
```

## Project map and limits

- `src/ml_ckdp/` implements preparation, seven feature selectors, classifiers and evaluation. `configs/`, `scripts/` and `tests/` hold settings, runners and checks. `webapp/` serves the separate forest.
- `reports/` contains aggregate evidence. See [fresh comparisons](reports/fresh02/comparisons.csv) and [stratified results](reports/strat02/stratified.csv).
- All seven views share 400 records. The faithful grid fits preprocessing globally. The 18 training-only checks are separate. Unknown seeds, contradictory fold descriptions and the absence of external validation limit conclusions. The final web model was refitted on all 400 records.

## Sources

Halder et al. (2024), [ML-CKDP](https://doi.org/10.1016/j.jpi.2024.100371), Journal of Pathology Informatics 15, 100371. [Original research code](https://github.com/rajib1346/MLCkd-Source_Code/tree/65b70637ab1c994f17bf6109e13f08352f897898) and [web source](https://github.com/rajib1346/MLCkd-Web-App/tree/88b1b2789a9d088061a2dadbad4c9c3bc2daba83).
