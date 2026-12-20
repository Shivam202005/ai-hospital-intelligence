# HospIntel | AI Hospital Intelligence

HospIntel is a local research dashboard for exploring hospital admissions, reconstructed bed occupancy, length of stay and 30-day readmission. A planner converts a forecast or a manual demand estimate into a one-day bed activation scenario under staffing, space and budget limits.

The HDHI cardiac cohort and UCI diabetes encounters represent different populations. The dashboard keeps the models and records separate. It offers historical replay and hypothetical scenarios. Clinical decisions, actual staffing changes and verified financial projections are outside its scope.

[Dashboard guide](docs/HospIntel_Day12.md) · [Validation notebook](notebooks/21_hdhi_integrated_validation.ipynb) · [Original readmission application](docs/README_Semester1.md)

## Run the integrated dashboard

Run commands from the repository root. The reference environment used Python 3.11.9 on macOS arm64. The root requirements file records the observed direct runtime dependencies. It does not lock every transitive dependency or install the separate Streamlit application.

For the existing project environment with local artifacts, run the following commands.

```bash
source .venv/bin/activate
python -m pip check
python -m hospintel.verify
python -m uvicorn hospintel.api:app --host 127.0.0.1 --port 8012
```

Open [HospIntel](http://127.0.0.1:8012) or inspect the [OpenAPI schema](http://127.0.0.1:8012/openapi.json). Stop with Ctrl+C. The dashboard uses HTML, CSS and JavaScript served by FastAPI. No separate frontend server is required. The original Streamlit frontend and API have separate startup instructions in the archived Semester 1 README.

For a fresh environment, create a virtual environment first and install the runtime dependencies. Package installation alone will not restore data or models.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

### Required local files

A fresh clone does not include the private HDHI input files or generated model artifacts. Restore authorized copies or regenerate them using the research pipeline. Load only trusted joblib files. The original XGBoost pipeline may emit a serialization compatibility warning. The scoring check verifies that the installed pipeline runs. Cross-version parity with the original training environment remains unverified.

| Location | Required contents |
|---|---|
| `data/processed/hdhi/` | `hdhi_daily_forecasting_strict.csv` and `hdhi_patient_flow.csv` |
| `models/hdhi/los/` | `hdhi_los_final.joblib` |
| `models/hdhi/admissions/` | `hdhi_admissions_final.joblib` |
| `models/hdhi/occupancy/` | `hdhi_occupancy_final.joblib` |
| `models/` | `xgboost_final.joblib` and `xgboost_final_threshold.joblib` |
| `reports/hdhi/` | Aggregate CSV reports referenced by the REPORT mapping in `hospintel/api.py` |

The full replay tests also use the final admissions and occupancy test prediction CSVs and the admissions feature matrices for days 1, 3 and 7. Keep processed data, patient-level files and new model binaries out of commits. Use synthetic examples in the browser. The local app has no authentication.

## Research workflow

| Notebooks | Purpose |
|---|---|
| 08–11 | Audit and clean HDHI records, reconstruct daily activity, define temporal splits and features |
| 12–14 | Compare stay models, evaluate frozen candidates and prepare inference |
| 15–16 | Compare admission baselines and forecast daily counts |
| 17–19 | Compare direct occupancy forecasts, patient flow and persistence |
| 20 | Simulate resource allocation and financial assumptions |
| 21 | Verify integrated inference, explanations, reports and scenarios |

Use the project kernel and authorized source data for research notebooks. Training and notebook execution need additional packages such as statsmodels, matplotlib, Jupyter and nbconvert. Review data paths before running training. The integrated application uses the previously selected models without refitting.

## How to interpret the results

- **Admissions** use a random forest for day 1 and weekday means for days 3 and 7. These are separate daily estimates. Summing them does not give a weekly total.
- **Occupancy** uses survival-weighted patient flow for days 1 and 3 and a 28-day mean for day 7. Persistence performed better on the held-out evaluation. The dashboard retains that comparator. Reconstructed end-of-day counts cover the study cohort only.
- **Length of stay** uses CatBoost for individual calendar days. The cohort calculator uses a training mean to estimate total bed-days. Long stays were substantially underestimated. The observed overall interval coverage does not establish coverage for prolonged stays.
- **Readmission** uses the UCI XGBoost pipeline with 43 raw fields and a saved threshold of 0.15. The recovered evaluation reported ROC-AUC 0.6868 and PR-AUC 0.2357. See the [evaluation record](reports/model_evaluation_report.json).
- **Explanations** use native CatBoost SHAP in days, XGBoost contributions in log odds and mean tree-path changes for the admissions forest. They explain model behavior and do not establish causes.

### Held-out admissions performance

| Horizon | Model | Days | MAE in admissions | WAPE | Observed coverage of nominal 90% interval |
|---|---|---:|---:|---:|---:|
| 1 day | Random forest | 110 | 4.72 | 20.75% | 78.18% |
| 3 days | Weekday mean | 108 | 5.53 | 24.24% | 72.22% |
| 7 days | Weekday mean | 104 | 5.62 | 24.55% | 71.15% |

The forecasts tended to underpredict and all three intervals fell below nominal coverage. Compare horizons separately because the target dates overlap. See [test metrics](reports/hdhi/hdhi_admissions_final_test_metrics.csv) and [interval coverage](reports/hdhi/hdhi_admissions_final_interval_summary.csv).

## Demonstrate a capacity constraint

Open **Bed planner** and choose the 164-bed example. With 150 staffed beds, the initial gap is 14. The staffing limit allows 10 extra beds. Four remain uncovered. The modeled objective is ₹15,000 in activation cost plus ₹20,000 in shortage penalties. Changing the budget lets the viewer see which constraint limits the plan.

The separate financial calculator assumes demand and an achievable occupancy change. It does not count modeled shortage penalties as revenue or verified savings.

## Verification

```bash
python -m unittest discover -s tests -v
python -m hospintel.verify
```

The reference run passed 21 tests and five integration checks. The verification command checks three forecast origins, all three horizons, LOS and readmission explanations, five report exports, optimization and finance. The dashboard-only test suite can run with synthetic fixtures using the following command.

```bash
python -m unittest discover -s tests -p 'test_hospintel.py' -v
```

Use the [integration guide](docs/HospIntel_Day12.md) for endpoint details and demonstration steps. A future pilot would require independent validation, recalibration, current hospital census, measured capacity, staffing and financial data.
