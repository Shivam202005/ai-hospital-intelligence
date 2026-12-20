# HospIntel | Integrated planning dashboard

Run from the existing project root on the Day 12 branch with Python 3.11 and the project virtual environment. This is an additive package for the project at be54a6c. The original Streamlit interface and API stay available by their previous launch commands. The new dashboard serves its own HTML, CSS, JavaScript and FastAPI endpoints from a single process. No Node build, remote fonts or SHAP installation is needed.

## Startup

Run `bash hospintel/start.sh`. Open http://127.0.0.1:8012 and stop with Ctrl+C. Subsequent starts can use `.venv/bin/python -m uvicorn hospintel.api:app --host 127.0.0.1 --port 8012`. The bootstrap installs only web dependencies into the existing virtual environment. For a separate install, reproduce the original ML environment first. Restart after replacing trusted local artifacts.

The server binds to loopback. Use synthetic examples only. There is no login, clinical authorization, patient persistence or production deployment. Do not expose this service on a public network. Only load joblib files you created and trust.

## Inputs and validation

Keep models and processed data outside Git. The three HDHI models use their existing final paths under models/hdhi for admissions, occupancy and los. Readmission uses models/xgboost_final.joblib and models/xgboost_final_threshold.joblib. The original 43-field schema is imported from backend.main. Category menus use the saved encoder. A successful load does not establish prediction equivalence across XGBoost versions. Check the original environment and compare saved predictions before relying on a migrated model.

Daily history and stay dates come from hdhi_daily_forecasting_strict.csv and hdhi_patient_flow.csv in data/processed/hdhi. The five aggregate reports are whitelisted in hospintel/api.py. Browser requests never receive the flow rows. Synthetic API tests do not need trained files. Full checks use the real local files.

- Run `python -m unittest discover -s tests -v` for existing replay tests and new integration tests.
- Run `python -m hospintel.verify` for local models, explanations, three historical origins, scenario checks and report exports. A failure returns exit code 1. The launch script still permits a partial preview, so inspect all FAIL lines.
- The notebook performs the same checks and displays the final comparison tables. Clear outputs before committing.
- The OpenAPI schema is at /openapi.json. Routes are under /api/v1. GET health, dates, forecast?origin=YYYY-MM-DD, los, bed-days?count=20, readmission, reports/{name} and export/{name}. POST los, readmission, optimization/beds and finance/scenario. The new readmission endpoint takes a flat object. The existing backend retains its own nested request contract.

## Demo and interpretation

1. Forecasts. Choose an end-of-day origin. The chart covers the previous 28 days. The three estimates are individual target days at +1, +3 and +7. The dashboard restricts replay to dates for which all three outcomes are available. Reveal observed outcomes after discussing the forecast. Flow membership reconstructs active stays at origin from historical admission and discharge dates. It does not pass future discharge dates to the forecast.
2. Bed planner. Compare the point estimate, upper interval and persistence for one horizon. For the manual example set 164 required beds, 150 staffed, 175 physical, surge 15, staffing 10, budget 25,000, activation 1,500 and penalty 5,000. The MILP opens 10 beds and leaves 4 uncovered. The objective of 35,000 combines 15,000 activation and 20,000 hypothetical penalty. Set budget to zero and compare. These are independent target days with no cross-day scheduling.
3. Cost impact. The UI defaults other savings to zero to avoid double counting. For 150 beds over 30 days an assumed shift from 70% to 75% occupancy adds 225 modeled bed-days. Gross revenue times contribution margin plus other savings minus program cost yields net benefit. ROI is undefined at zero cost. No verified hospital savings are implied.
4. Length of stay. CatBoost SHAP explains the raw output before the one-day floor. The cohort calculator multiplies admission count by training mean LOS. Total bed-days do not measure simultaneous occupancy.
5. Readmission. Review the synthetic UCI fields before scoring. The XGBoost contribution chart uses log odds. The model threshold is read from the saved artifact. This population is separate from HDHI.
6. Evaluation. Compare metrics by horizon. Admissions use random forest path changes on day one and weekday means on days three and seven. Occupancy uses survival-weighted existing and new stays on days one and three, then the 28-day mean. Persistence outperformed selected occupancy forecasts in held-out evaluation. Intervals undercovered and cannot guarantee a service level. Explainability describes model behavior, not causation.
7. System. Check each component and review the terminal verification. Historical cohort occupancy cannot identify hospital-wide census, true capacity or unmet demand. A future pilot would require current census, capacity, staffing, costs, model recalibration and independent validation.

## Git handoff

After all checks and UI review, inspect git status. Stage only the new files in this package. Use the feature/hdhi-explainability-final-validation branch and target develop-sem2. Keep data, secrets, model artifacts and executed notebook copies out of the pull request.
