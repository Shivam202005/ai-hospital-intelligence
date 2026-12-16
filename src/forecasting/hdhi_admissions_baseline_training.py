"""Reproduce Day 8 admissions baseline reports from prepared HDHI inputs.
Derived from the executed notebook; plotting omitted.
"""

def main():
    # Notebook cell 3
    from pathlib import Path
    from importlib.metadata import version

    import argparse
    import sys
    import json
    import warnings

    import numpy as np
    import pandas as pd
    import joblib

    def display(value):
        print(value.to_string(index=False) if isinstance(value, pd.DataFrame) else value)

    from sklearn.metrics import (
        mean_absolute_error,
        mean_squared_error,
        median_absolute_error
    )

    RANDOM_STATE = 42

    np.random.seed(RANDOM_STATE)

    pd.set_option("display.max_columns", 100)
    pd.set_option("display.max_rows", 100)
    pd.set_option("display.float_format", "{:.4f}".format)






    print("=" * 65)
    print("HDHI ADMISSIONS FORECASTING — ENVIRONMENT")
    print("=" * 65)

    print("Python executable:", sys.executable)
    print("Python version:", sys.version.split()[0])

    for package in [
        "numpy",
        "pandas",
        "matplotlib",
        "seaborn",
        "scikit-learn",
        "joblib"
    ]:
        print(f"{package:20s}: {version(package)}")

    print("\nEnvironment initialized successfully.")

    # Notebook cell 5
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Reproduce HDHI admissions baselines")
    parser.add_argument("--processed-dir", type=Path, default=PROJECT_ROOT / "data/processed/hdhi")
    parser.add_argument("--report-dir", type=Path, default=PROJECT_ROOT / "reports/hdhi")
    parser.add_argument("--model-dir", type=Path, default=PROJECT_ROOT / "models/hdhi/admissions")
    args = parser.parse_args()
    PROCESSED_DIR = args.processed_dir.resolve()
    REPORT_DIR = args.report_dir.resolve()
    MODEL_DIR = args.model_dir.resolve()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Forecasting configuration

    HORIZONS = [1, 3, 7]

    OBSERVATION_START = pd.Timestamp("2017-04-01")
    TRAIN_END = pd.Timestamp("2018-08-23")

    VALIDATION_START = pd.Timestamp("2018-08-24")
    VALIDATION_END = pd.Timestamp("2018-12-11")

    TEST_START = pd.Timestamp("2018-12-12")
    TEST_END = pd.Timestamp("2019-03-31")

    TARGET = "target_value"
    DAILY_TARGET = "cohort_admissions"

    SEASONAL_PERIOD = 7

    MINIMUM_PREDICTION = 0.0

    SELECTION_METRIC = "mae"
    SELECTION_TIEBREAKER = "rmse"

    TEST_EVALUATED = False

    EXPECTED_PARTITIONS = {
        1: {
            "train": 481,
            "validation": 110,
            "test": 110,
            "boundary_excluded": 0
        },
        3: {
            "train": 479,
            "validation": 108,
            "test": 108,
            "boundary_excluded": 4
        },
        7: {
            "train": 475,
            "validation": 104,
            "test": 104,
            "boundary_excluded": 12
        }
    }

    print("Project root:", PROJECT_ROOT)
    print("Processed data:", PROCESSED_DIR)
    print("Reports:", REPORT_DIR)
    print("Models:", MODEL_DIR)

    print("\nForecast horizons:", HORIZONS)
    print("Training cutoff:", TRAIN_END.date())
    print("Validation cutoff:", VALIDATION_END.date())
    print("Test evaluated:", TEST_EVALUATED)

    print("\nConfiguration initialized successfully.")

    # Notebook cell 7
    DAILY_PATH = (
        PROCESSED_DIR / "hdhi_daily_forecasting_strict.csv"
    )

    REGISTRY_PATH = (
        REPORT_DIR / "hdhi_model_feature_registry.csv"
    )

    FORECAST_PATHS = {
        horizon: (
            PROCESSED_DIR
            / f"hdhi_forecast_admissions_{horizon}d.csv"
        )
        for horizon in HORIZONS
    }

    required_paths = [
        DAILY_PATH,
        REGISTRY_PATH,
        *FORECAST_PATHS.values()
    ]

    for path in required_paths:
        assert path.is_file(), f"Missing required file: {path}"

    daily_activity = pd.read_csv(
        DAILY_PATH,
        parse_dates=["date"]
    )

    daily_activity = (
        daily_activity
        .sort_values("date")
        .reset_index(drop=True)
    )

    feature_registry = pd.read_csv(REGISTRY_PATH)

    forecast_datasets = {}

    for horizon, path in FORECAST_PATHS.items():

        df = pd.read_csv(
            path,
            parse_dates=["origin_date", "target_date"]
        )

        df = (
            df.sort_values("origin_date")
            .reset_index(drop=True)
        )

        forecast_datasets[horizon] = df

    dataset_summary = pd.DataFrame([
        {
            "dataset": "daily_activity",
            "rows": len(daily_activity),
            "columns": daily_activity.shape[1]
        },
        *[
            {
                "dataset": f"admissions_{horizon}d",
                "rows": len(df),
                "columns": df.shape[1]
            }
            for horizon, df in forecast_datasets.items()
        ]
    ])

    display(dataset_summary)

    print("\nFeature registry shape:", feature_registry.shape)

    print(
        "Daily observation start:",
        daily_activity["date"].min().date()
    )

    print(
        "Daily observation end:",
        daily_activity["date"].max().date()
    )

    print("\nAll required datasets loaded successfully.")

    # Notebook cell 9
    expected_calendar = pd.date_range(
        start=OBSERVATION_START,
        end=TEST_END,
        freq="D"
    )

    admission_values = daily_activity[
        DAILY_TARGET
    ].to_numpy(dtype=float)

    daily_validation_checks = {
        "expected_row_count": (
            len(daily_activity) == 730
        ),

        "unique_dates": (
            daily_activity["date"].is_unique
        ),

        "chronological_order": (
            daily_activity["date"].is_monotonic_increasing
        ),

        "complete_daily_calendar": (
            pd.DatetimeIndex(
                daily_activity["date"]
            ).equals(expected_calendar)
        ),

        "no_missing_admission_counts": (
            daily_activity[DAILY_TARGET].notna().all()
        ),

        "finite_admission_counts": (
            np.isfinite(admission_values).all()
        ),

        "non_negative_admissions": (
            (admission_values >= 0).all()
        ),

        "integer_admission_counts": (
            np.equal(
                admission_values,
                np.floor(admission_values)
            ).all()
        ),

        "correct_observation_start": (
            daily_activity["date"].min()
            == OBSERVATION_START
        ),

        "correct_observation_end": (
            daily_activity["date"].max()
            == TEST_END
        )
    }

    daily_validation_report = pd.DataFrame([
        {
            "check": check,
            "passed": bool(result)
        }
        for check, result in daily_validation_checks.items()
    ])

    display(daily_validation_report)

    assert all(daily_validation_checks.values()), (
        "Daily activity validation failed."
    )

    daily_admissions = (
        daily_activity
        .set_index("date")[DAILY_TARGET]
        .astype(float)
    )

    print(
        "\nValidation checks passed:",
        sum(daily_validation_checks.values()),
        "/",
        len(daily_validation_checks)
    )

    print("Daily admissions history initialized.")

    # Notebook cell 11
    forecast_validation_records = []

    feature_columns_by_horizon = {}

    for horizon, df in forecast_datasets.items():

        dataset_name = f"admissions_{horizon}d"

        registry_subset = feature_registry.loc[
            feature_registry["model_dataset"] == dataset_name
        ]

        registered_features = registry_subset.loc[
            registry_subset["role"] == "predictor",
            "feature"
        ].tolist()

        metadata_columns = [
            "origin_date",
            "target_date",
            "target_value",
            "horizon_days",
            "partition"
        ]

        actual_features = [
            col for col in df.columns
            if col not in metadata_columns
        ]

        feature_columns_by_horizon[horizon] = actual_features

        actual_partitions = (
            df["partition"]
            .value_counts()
            .reindex(
                EXPECTED_PARTITIONS[horizon].keys(),
                fill_value=0
            )
            .to_dict()
        )

        train = df.loc[df["partition"] == "train"]

        validation = df.loc[
            df["partition"] == "validation"
        ]

        test = df.loc[df["partition"] == "test"]

        expected_targets = df["target_date"].map(
            daily_admissions
        )

        checks = {
            "expected_column_count": (
                df.shape[1] == 52
            ),

            "expected_predictor_count": (
                len(actual_features) == 47
            ),

            "feature_registry_match": (
                set(actual_features)
                == set(registered_features)
            ),

            "no_missing_values": (
                df.isna().sum().sum() == 0
            ),

            "no_duplicate_rows": (
                df.duplicated().sum() == 0
            ),

            "unique_forecast_origins": (
                df["origin_date"].is_unique
            ),

            "chronological_order": (
                df["origin_date"].is_monotonic_increasing
            ),

            "correct_horizon_column": (
                df["horizon_days"].eq(horizon).all()
            ),

            "correct_target_date": (
                (
                    df["target_date"] - df["origin_date"]
                ).dt.days.eq(horizon).all()
            ),

            "finite_predictors": (
                np.isfinite(
                    df[actual_features].to_numpy(dtype=float)
                ).all()
            ),

            "non_negative_targets": (
                df[TARGET].ge(0).all()
            ),

            "target_matches_daily_history": (
                np.array_equal(
                    df[TARGET].to_numpy(dtype=float),
                    expected_targets.to_numpy(dtype=float)
                )
            ),

            "expected_partition_counts": (
                actual_partitions
                == EXPECTED_PARTITIONS[horizon]
            ),

            "training_cutoff_respected": (
                train["target_date"].le(TRAIN_END).all()
            ),

            "validation_origin_respected": (
                validation["origin_date"].ge(TRAIN_END).all()
            ),

            "validation_target_period": (
                validation["target_date"].between(
                    VALIDATION_START,
                    VALIDATION_END
                ).all()
            ),

            "test_origin_respected": (
                test["origin_date"].ge(VALIDATION_END).all()
            ),

            "test_target_period": (
                test["target_date"].between(
                    TEST_START,
                    TEST_END
                ).all()
            ),

            "valid_partition_labels": (
                df["partition"].isin(
                    EXPECTED_PARTITIONS[horizon].keys()
                ).all()
            ),

            "no_target_as_predictor": (
                TARGET not in actual_features
            )
        }

        for check, passed in checks.items():

            forecast_validation_records.append({
                "horizon_days": horizon,
                "check": check,
                "passed": bool(passed)
            })

    forecast_validation_report = pd.DataFrame(
        forecast_validation_records
    )

    display(forecast_validation_report)

    forecast_validation_summary = (
        forecast_validation_report
        .groupby("horizon_days")
        .agg(
            total_checks=("passed", "size"),
            passed_checks=("passed", "sum")
        )
        .reset_index()
    )

    forecast_validation_summary["failed_checks"] = (
        forecast_validation_summary["total_checks"]
        - forecast_validation_summary["passed_checks"]
    )

    display(forecast_validation_summary)

    assert forecast_validation_report["passed"].all(), (
        "Forecast dataset validation failed. "
        "Inspect failed checks before continuing."
    )

    print("\nAll horizon-specific validation checks passed.")

    # Notebook cell 13
    HISTORY_COLUMNS = [
        "cohort_admissions",
        "emergency_admissions",
        "opd_admissions"
    ]

    LAGS = [0, 1, 2, 3, 7, 14, 28]

    ROLLING_WINDOWS = [7, 14, 28]

    history_indexed = daily_activity.set_index("date")

    leakage_validation_records = []

    for horizon, df in forecast_datasets.items():

        origin_dates = df["origin_date"]

        for history_column in HISTORY_COLUMNS:

            series = history_indexed[
                history_column
            ].astype(float)

            # Verify lag features

            for lag in LAGS:

                feature = f"{history_column}_lag_{lag}"

                source_dates = (
                    origin_dates
                    - pd.to_timedelta(lag, unit="D")
                )

                expected = source_dates.map(series)

                actual = df[feature].to_numpy(dtype=float)

                expected_values = expected.to_numpy(
                    dtype=float
                )

                passed = (
                    expected.notna().all()
                    and source_dates.le(origin_dates).all()
                    and np.allclose(
                        actual,
                        expected_values,
                        rtol=1e-9,
                        atol=1e-9
                    )
                )

                leakage_validation_records.append({
                    "horizon_days": horizon,
                    "feature": feature,
                    "feature_type": "historical_lag",
                    "passed": bool(passed)
                })

            # Verify trailing rolling features

            for window in ROLLING_WINDOWS:

                rolling = series.rolling(
                    window=window,
                    min_periods=window
                )

                rolling_statistics = {
                    "mean": rolling.mean(),
                    "std": rolling.std(ddof=1)
                }

                for statistic, reconstructed in (
                    rolling_statistics.items()
                ):

                    feature = (
                        f"{history_column}"
                        f"_rolling_{statistic}_{window}"
                    )

                    expected = origin_dates.map(
                        reconstructed
                    )

                    actual = df[feature].to_numpy(
                        dtype=float
                    )

                    passed = (
                        expected.notna().all()
                        and np.allclose(
                            actual,
                            expected.to_numpy(dtype=float),
                            rtol=1e-9,
                            atol=1e-9
                        )
                    )

                    leakage_validation_records.append({
                        "horizon_days": horizon,
                        "feature": feature,
                        "feature_type": "trailing_rolling",
                        "passed": bool(passed)
                    })

        # Verify known-in-advance calendar features

        target_dates = df["target_date"]

        weekday = target_dates.dt.dayofweek
        month = target_dates.dt.month

        calendar_features = {
            "target_weekday": weekday,
            "target_month": month,
            "target_day_of_month": target_dates.dt.day,

            "target_is_weekend": (
                weekday.ge(5).astype(int)
            ),

            "target_weekday_sin": (
                np.sin(2 * np.pi * weekday / 7)
            ),

            "target_weekday_cos": (
                np.cos(2 * np.pi * weekday / 7)
            ),

            "target_month_sin": (
                np.sin(2 * np.pi * (month - 1) / 12)
            ),

            "target_month_cos": (
                np.cos(2 * np.pi * (month - 1) / 12)
            )
        }

        for feature, expected in calendar_features.items():

            passed = np.allclose(
                df[feature].to_numpy(dtype=float),
                np.asarray(expected, dtype=float),
                rtol=1e-9,
                atol=1e-9
            )

            leakage_validation_records.append({
                "horizon_days": horizon,
                "feature": feature,
                "feature_type": "known_calendar",
                "passed": bool(passed)
            })

    leakage_validation_report = pd.DataFrame(
        leakage_validation_records
    )

    leakage_validation_summary = (
        leakage_validation_report
        .groupby(["horizon_days", "feature_type"])
        .agg(
            total_features=("passed", "size"),
            passed_features=("passed", "sum")
        )
        .reset_index()
    )

    display(leakage_validation_summary)

    failed_leakage_checks = leakage_validation_report.loc[
        ~leakage_validation_report["passed"]
    ]

    if not failed_leakage_checks.empty:
        display(failed_leakage_checks)

    assert len(leakage_validation_report) == 141

    assert leakage_validation_report["passed"].all(), (
        "Independent feature verification failed."
    )

    print("\nTotal feature checks:", len(leakage_validation_report))

    print(
        "Passed feature checks:",
        leakage_validation_report["passed"].sum()
    )

    print("\nIndependent leakage verification completed.")

    # Notebook cell 15
    training_history = daily_admissions.loc[
        OBSERVATION_START:TRAIN_END
    ].copy()

    assert len(training_history) == 510

    assert training_history.index.max() == TRAIN_END

    weekday_training_means = (
        training_history
        .groupby(training_history.index.dayofweek)
        .mean()
    )

    assert len(weekday_training_means) == 7

    baseline_parameters = {
        "historical_mean": float(
            training_history.mean()
        ),

        "historical_median": float(
            training_history.median()
        ),

        "weekday_means": {
            int(day): float(value)
            for day, value in weekday_training_means.items()
        },

        "seasonal_period": SEASONAL_PERIOD,

        "moving_average_windows": [7, 14, 28],

        "training_cutoff": TRAIN_END.strftime("%Y-%m-%d"),

        "training_observations": len(training_history)
    }

    weekday_names = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday"
    ]

    weekday_baseline_summary = pd.DataFrame([
        {
            "weekday": weekday,
            "weekday_name": weekday_names[weekday],

            "training_observations": int(
                (
                    training_history.index.dayofweek
                    == weekday
                ).sum()
            ),

            "historical_mean_admissions": mean_value
        }
        for weekday, mean_value
        in baseline_parameters["weekday_means"].items()
    ])

    print("=" * 60)
    print("TRAINING-ONLY BASELINE PARAMETERS")
    print("=" * 60)

    print("Training observations:", len(training_history))

    print(
        "Historical mean:",
        round(baseline_parameters["historical_mean"], 4)
    )

    print(
        "Historical median:",
        baseline_parameters["historical_median"]
    )

    print("Training cutoff:", TRAIN_END.date())

    display(weekday_baseline_summary)

    print("\nBaseline parameters initialized successfully.")

    # Notebook cell 17
    BASELINE_MODELS = [
        "historical_mean",
        "historical_median",
        "naive",
        "seasonal_naive",
        "moving_average_7",
        "moving_average_14",
        "moving_average_28",
        "weekday_mean"
    ]


    def predict_baselines(
        origin_date,
        target_date,
        history,
        parameters,
        partition
    ):

        origin_date = pd.Timestamp(origin_date)
        target_date = pd.Timestamp(target_date)

        horizon = (target_date - origin_date).days

        if horizon not in HORIZONS:
            raise ValueError(
                f"Unsupported forecast horizon: {horizon}"
            )

        if partition not in ["train", "validation"]:
            raise ValueError(
                "Only training and validation predictions "
                "are permitted during baseline development."
            )

        available_history = history.loc[:origin_date]

        if len(available_history) < 28:
            raise ValueError(
                "At least 28 historical observations required."
            )

        if available_history.index.max() != origin_date:
            raise ValueError(
                "Forecast origin missing from daily history."
            )

        seasonal_reference_date = (
            target_date
            - pd.Timedelta(days=parameters["seasonal_period"])
        )

        if seasonal_reference_date > origin_date:
            raise ValueError(
                "Seasonal reference would cause future leakage."
            )

        if seasonal_reference_date not in available_history.index:
            raise ValueError(
                "Seasonal reference date missing."
            )

        # Expanding statistical baselines for training

        if partition == "train":

            statistical_history = available_history

            historical_mean = statistical_history.mean()

            historical_median = statistical_history.median()

            weekday_history = statistical_history.loc[
                statistical_history.index.dayofweek
                == target_date.dayofweek
            ]

            weekday_mean = (
                weekday_history.mean()
                if not weekday_history.empty
                else historical_mean
            )

        # Frozen statistical baselines for validation

        else:

            if origin_date < pd.Timestamp(
                parameters["training_cutoff"]
            ):
                raise ValueError(
                    "Validation origin precedes training cutoff."
                )

            historical_mean = parameters["historical_mean"]

            historical_median = parameters["historical_median"]

            weekday_mean = parameters["weekday_means"].get(
                target_date.dayofweek,
                historical_mean
            )

        predictions = {
            "historical_mean": historical_mean,

            "historical_median": historical_median,

            "naive": available_history.loc[origin_date],

            "seasonal_naive": available_history.loc[
                seasonal_reference_date
            ],

            "moving_average_7": (
                available_history.tail(7).mean()
            ),

            "moving_average_14": (
                available_history.tail(14).mean()
            ),

            "moving_average_28": (
                available_history.tail(28).mean()
            ),

            "weekday_mean": weekday_mean
        }

        predictions = {
            model: float(
                max(MINIMUM_PREDICTION, value)
            )
            for model, value in predictions.items()
        }

        assert set(predictions) == set(BASELINE_MODELS)

        assert np.isfinite(
            list(predictions.values())
        ).all()

        return predictions


    print("Baseline forecasting functions initialized.")

    print("Number of baseline methods:", len(BASELINE_MODELS))

    for i, model in enumerate(BASELINE_MODELS, start=1):
        print(f"{i}. {model}")

    # Notebook cell 19
    smoke_test_records = []

    for horizon in HORIZONS:

        sample = forecast_datasets[horizon].loc[
            forecast_datasets[horizon]["partition"]
            == "validation"
        ].iloc[0]

        origin = sample["origin_date"]
        target = sample["target_date"]

        predictions = predict_baselines(
            origin_date=origin,
            target_date=target,
            history=daily_admissions,
            parameters=baseline_parameters,
            partition="validation"
        )

        # Independently verify seasonal reference

        seasonal_date = target - pd.Timedelta(days=7)

        expected_seasonal = float(
            daily_admissions.loc[seasonal_date]
        )

        assert predictions["seasonal_naive"] == expected_seasonal

        assert seasonal_date <= origin

        # Perturb future observations to test invariance

        modified_history = daily_admissions.copy()

        modified_history.loc[
            modified_history.index > origin
        ] = 999999.0

        modified_predictions = predict_baselines(
            origin_date=origin,
            target_date=target,
            history=modified_history,
            parameters=baseline_parameters,
            partition="validation"
        )

        for model in BASELINE_MODELS:

            original_prediction = predictions[model]

            modified_prediction = modified_predictions[model]

            future_invariance = np.isclose(
                original_prediction,
                modified_prediction,
                rtol=0,
                atol=1e-12
            )

            smoke_test_records.append({
                "horizon_days": horizon,
                "origin_date": origin,
                "target_date": target,
                "model": model,
                "predicted_admissions": original_prediction,
                "non_negative": original_prediction >= 0,
                "finite": np.isfinite(original_prediction),
                "future_invariance_passed": bool(
                    future_invariance
                )
            })

    baseline_smoke_test_report = pd.DataFrame(
        smoke_test_records
    )

    display(baseline_smoke_test_report)

    assert len(baseline_smoke_test_report) == 24

    assert baseline_smoke_test_report[
        [
            "non_negative",
            "finite",
            "future_invariance_passed"
        ]
    ].all().all()

    print("\nBaseline smoke tests passed: 24/24")

    print("Future observation invariance: PASSED")

    print("All three forecast horizons operational.")

    print("Held-out test evaluated:", TEST_EVALUATED)

    # Notebook cell 21
    baseline_prediction_records = []

    for horizon in HORIZONS:

        df = forecast_datasets[horizon]

        development_df = df.loc[
            df["partition"].isin(["train", "validation"])
        ].copy()

        print("=" * 60)
        print(f"GENERATING {horizon}-DAY BASELINE FORECASTS")
        print("=" * 60)

        for _, row in development_df.iterrows():

            predictions = predict_baselines(
                origin_date=row["origin_date"],
                target_date=row["target_date"],
                history=daily_admissions,
                parameters=baseline_parameters,
                partition=row["partition"]
            )

            actual = float(row[TARGET])

            for model, prediction in predictions.items():

                error = prediction - actual

                baseline_prediction_records.append({
                    "horizon_days": horizon,
                    "partition": row["partition"],
                    "origin_date": row["origin_date"],
                    "target_date": row["target_date"],
                    "model": model,
                    "actual_admissions": actual,
                    "predicted_admissions": prediction,
                    "error": error,
                    "absolute_error": abs(error),
                    "squared_error": error ** 2
                })

        print("Development samples:", len(development_df))

        print(
            "Predictions generated:",
            len(development_df) * len(BASELINE_MODELS)
        )

    baseline_predictions = pd.DataFrame(
        baseline_prediction_records
    )

    prediction_count_summary = (
        baseline_predictions
        .groupby(["horizon_days", "partition"])
        .agg(
            forecast_origins=("origin_date", "nunique"),
            models=("model", "nunique"),
            predictions=("model", "size")
        )
        .reset_index()
    )

    display(prediction_count_summary)

    print("\nTotal predictions:", len(baseline_predictions))

    print("\nPrediction preview:")

    display(baseline_predictions.head(8))

    print("\nBaseline prediction generation completed.")

    # Notebook cell 23
    prediction_keys = [
        "horizon_days",
        "partition",
        "origin_date",
        "target_date",
        "model"
    ]

    numeric_prediction_columns = [
        "actual_admissions",
        "predicted_admissions",
        "error",
        "absolute_error",
        "squared_error"
    ]

    predictions_per_origin = (
        baseline_predictions
        .groupby([
            "horizon_days",
            "partition",
            "origin_date",
            "target_date"
        ])["model"]
        .nunique()
    )

    expected_prediction_count = sum(
        (
            EXPECTED_PARTITIONS[horizon]["train"]
            + EXPECTED_PARTITIONS[horizon]["validation"]
        ) * len(BASELINE_MODELS)
        for horizon in HORIZONS
    )

    expected_actual_values = (
        baseline_predictions["target_date"]
        .map(daily_admissions)
    )

    prediction_validation_checks = {

        "expected_total_predictions": (
            len(baseline_predictions)
            == expected_prediction_count
        ),

        "no_missing_values": (
            baseline_predictions.isna().sum().sum() == 0
        ),

        "unique_prediction_keys": (
            not baseline_predictions
            .duplicated(subset=prediction_keys)
            .any()
        ),

        "finite_numeric_values": (
            np.isfinite(
                baseline_predictions[
                    numeric_prediction_columns
                ].to_numpy(dtype=float)
            ).all()
        ),

        "non_negative_predictions": (
            baseline_predictions[
                "predicted_admissions"
            ].ge(0).all()
        ),

        "non_negative_actual_values": (
            baseline_predictions[
                "actual_admissions"
            ].ge(0).all()
        ),

        "all_models_present": (
            set(baseline_predictions["model"])
            == set(BASELINE_MODELS)
        ),

        "all_horizons_present": (
            set(baseline_predictions["horizon_days"])
            == set(HORIZONS)
        ),

        "eight_models_per_origin": (
            predictions_per_origin.eq(8).all()
        ),

        "development_partitions_only": (
            set(baseline_predictions["partition"])
            == {"train", "validation"}
        ),

        "correct_forecast_horizons": (
            (
                baseline_predictions["target_date"]
                - baseline_predictions["origin_date"]
            ).dt.days.eq(
                baseline_predictions["horizon_days"]
            ).all()
        ),

        "actual_values_match_daily_history": (
            np.array_equal(
                baseline_predictions[
                    "actual_admissions"
                ].to_numpy(dtype=float),
                expected_actual_values.to_numpy(dtype=float)
            )
        ),

        "correct_signed_errors": (
            np.allclose(
                baseline_predictions["error"],
                baseline_predictions["predicted_admissions"]
                - baseline_predictions["actual_admissions"]
            )
        ),

        "correct_absolute_errors": (
            np.allclose(
                baseline_predictions["absolute_error"],
                baseline_predictions["error"].abs()
            )
        ),

        "correct_squared_errors": (
            np.allclose(
                baseline_predictions["squared_error"],
                baseline_predictions["error"] ** 2
            )
        ),

        "no_test_predictions": (
            not baseline_predictions["partition"]
            .eq("test").any()
        )
    }

    prediction_validation_report = pd.DataFrame([
        {
            "check": check,
            "passed": bool(passed)
        }
        for check, passed
        in prediction_validation_checks.items()
    ])

    display(prediction_validation_report)

    assert prediction_validation_report["passed"].all(), (
        "Baseline prediction validation failed."
    )

    print(
        "\nPrediction validation checks passed:",
        prediction_validation_report["passed"].sum(),
        "/",
        len(prediction_validation_report)
    )

    print("Verified predictions:", len(baseline_predictions))

    print("Held-out test evaluated:", TEST_EVALUATED)

    # Notebook cell 25
    def evaluate_admissions_forecast(y_true, y_pred):

        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)

        if y_true.shape != y_pred.shape:
            raise ValueError(
                "Actual and predicted shapes must match."
            )

        if len(y_true) == 0:
            raise ValueError(
                "Cannot evaluate empty predictions."
            )

        if not np.isfinite(y_true).all():
            raise ValueError("Non-finite actual values.")

        if not np.isfinite(y_pred).all():
            raise ValueError("Non-finite predictions.")

        if (y_true < 0).any() or (y_pred < 0).any():
            raise ValueError("Negative admissions detected.")

        errors = y_pred - y_true

        absolute_errors = np.abs(errors)

        actual_total = float(y_true.sum())

        predicted_total = float(y_pred.sum())

        aggregate_error = predicted_total - actual_total

        wape = (
            100 * absolute_errors.sum() / actual_total
            if actual_total > 0
            else np.nan
        )

        aggregate_error_pct = (
            100 * aggregate_error / actual_total
            if actual_total > 0
            else np.nan
        )

        return {
            "samples": len(y_true),

            "mae": float(
                mean_absolute_error(y_true, y_pred)
            ),

            "rmse": float(
                np.sqrt(
                    mean_squared_error(y_true, y_pred)
                )
            ),

            "median_absolute_error": float(
                median_absolute_error(y_true, y_pred)
            ),

            "mean_bias": float(errors.mean()),

            "wape_pct": float(wape),

            "within_3_admissions_pct": float(
                100 * (absolute_errors <= 3).mean()
            ),

            "within_5_admissions_pct": float(
                100 * (absolute_errors <= 5).mean()
            ),

            "actual_mean_admissions": float(
                y_true.mean()
            ),

            "predicted_mean_admissions": float(
                y_pred.mean()
            ),

            "actual_total_admissions": actual_total,

            "predicted_total_admissions": predicted_total,

            "aggregate_error": float(aggregate_error),

            "aggregate_error_pct": float(
                aggregate_error_pct
            )
        }


    # Verify metric calculations with a known example

    metric_test = evaluate_admissions_forecast(
        y_true=[10, 20, 30],
        y_pred=[12, 18, 27]
    )

    assert np.isclose(
        metric_test["mae"],
        7 / 3
    )

    assert np.isclose(
        metric_test["rmse"],
        np.sqrt(17 / 3)
    )

    assert np.isclose(
        metric_test["mean_bias"],
        -1
    )

    assert np.isclose(
        metric_test["wape_pct"],
        100 * 7 / 60
    )

    assert np.isclose(
        metric_test["aggregate_error"],
        -3
    )

    assert np.isclose(
        metric_test["aggregate_error_pct"],
        -5
    )

    assert np.isclose(
        metric_test["within_3_admissions_pct"],
        100
    )

    display(
        pd.DataFrame([metric_test])
    )

    print("\nEvaluation metric unit tests passed: 7/7")

    print("Forecast evaluation function initialized.")

    # Notebook cell 27
    baseline_metric_records = []

    for (
        horizon,
        partition,
        model
    ), group in baseline_predictions.groupby(
        ["horizon_days", "partition", "model"]
    ):

        metrics = evaluate_admissions_forecast(
            y_true=group["actual_admissions"],
            y_pred=group["predicted_admissions"]
        )

        baseline_metric_records.append({
            "horizon_days": horizon,
            "partition": partition,
            "model": model,
            **metrics
        })

    baseline_metrics = pd.DataFrame(
        baseline_metric_records
    )

    assert len(baseline_metrics) == 48

    assert baseline_metrics["mae"].ge(0).all()

    assert baseline_metrics["rmse"].ge(
        baseline_metrics["mae"] - 1e-10
    ).all()

    assert not baseline_metrics["partition"].eq(
        "test"
    ).any()

    training_comparison = (
        baseline_metrics.loc[
            baseline_metrics["partition"] == "train"
        ]
        .sort_values(
            ["horizon_days", "mae", "rmse", "model"]
        )
        .reset_index(drop=True)
    )

    validation_comparison = (
        baseline_metrics.loc[
            baseline_metrics["partition"] == "validation"
        ]
        .sort_values(
            ["horizon_days", "mae", "rmse", "model"]
        )
        .reset_index(drop=True)
    )

    assert len(training_comparison) == 24

    assert len(validation_comparison) == 24

    comparison_columns = [
        "horizon_days",
        "model",
        "samples",
        "mae",
        "rmse",
        "mean_bias",
        "wape_pct",
        "within_5_admissions_pct",
        "aggregate_error_pct"
    ]

    print("=" * 65)
    print("TRAINING FORECAST PERFORMANCE")
    print("=" * 65)

    display(
        training_comparison[comparison_columns]
    )

    print("=" * 65)
    print("VALIDATION FORECAST PERFORMANCE")
    print("=" * 65)

    display(
        validation_comparison[comparison_columns]
    )

    print("\nTraining metric records:", len(training_comparison))

    print("Validation metric records:", len(validation_comparison))

    print("Total metric records:", len(baseline_metrics))

    print("Held-out test evaluated:", TEST_EVALUATED)

    # Notebook cell 29
    validation_ranked = (
        validation_comparison
        .sort_values([
            "horizon_days",
            "mae",
            "rmse",
            "model"
        ])
        .reset_index(drop=True)
    )

    validation_ranked["rank"] = (
        validation_ranked
        .groupby("horizon_days")
        .cumcount() + 1
    )

    best_baseline_summary = (
        validation_ranked.loc[
            validation_ranked["rank"] == 1
        ]
        .copy()
        .reset_index(drop=True)
    )

    best_baseline_by_horizon = {
        int(row["horizon_days"]): row["model"]
        for _, row in best_baseline_summary.iterrows()
    }

    assert len(best_baseline_summary) == 3

    assert set(best_baseline_by_horizon) == set(HORIZONS)

    rank_columns = [
        "horizon_days",
        "rank",
        "model",
        "mae",
        "rmse",
        "mean_bias",
        "wape_pct",
        "aggregate_error_pct"
    ]

    for horizon in HORIZONS:

        print("\n" + "=" * 65)

        print(f"{horizon}-DAY FORECAST — VALIDATION RANKING")

        print("=" * 65)

        display(
            validation_ranked.loc[
                validation_ranked["horizon_days"]
                == horizon,
                rank_columns
            ]
        )

    print("\n" + "=" * 65)

    print("SELECTED BASELINE MODEL FOR EACH HORIZON")

    print("=" * 65)

    display(
        best_baseline_summary[
            [
                "horizon_days",
                "model",
                "samples",
                "mae",
                "rmse",
                "mean_bias",
                "wape_pct",
                "aggregate_error_pct"
            ]
        ]
    )

    for horizon, model in best_baseline_by_horizon.items():

        print(f"{horizon}-day best baseline: {model}")

    print("\nSelection metric:", SELECTION_METRIC)

    print("Tie-breaker:", SELECTION_TIEBREAKER)

    print("Selection partition: validation")

    print("Held-out test evaluated:", TEST_EVALUATED)

    # Notebook cell 35
    improvement_records = []

    for horizon in HORIZONS:

        horizon_results = validation_ranked.loc[
            validation_ranked["horizon_days"] == horizon
        ]

        selected = horizon_results.loc[
            horizon_results["rank"] == 1
        ].iloc[0]

        for _, reference in horizon_results.iterrows():

            improvement_records.append({
                "horizon_days": horizon,
                "selected_model": selected["model"],
                "reference_model": reference["model"],

                "selected_mae": selected["mae"],
                "reference_mae": reference["mae"],

                "mae_improvement_pct": (
                    100
                    * (reference["mae"] - selected["mae"])
                    / reference["mae"]
                ),

                "selected_rmse": selected["rmse"],
                "reference_rmse": reference["rmse"],

                "rmse_improvement_pct": (
                    100
                    * (reference["rmse"] - selected["rmse"])
                    / reference["rmse"]
                )
            })

    baseline_improvement_summary = pd.DataFrame(
        improvement_records
    )

    assert len(baseline_improvement_summary) == 24

    display(baseline_improvement_summary)

    print("\nBaseline improvement analysis completed.")

    print(
        "Comparison records:",
        len(baseline_improvement_summary)
    )

    # Notebook cell 37
    validation_predictions = baseline_predictions.loc[
        baseline_predictions["partition"] == "validation"
    ].copy()

    target_date_sets = [
        set(
            validation_predictions.loc[
                validation_predictions["horizon_days"]
                == horizon,
                "target_date"
            ]
        )
        for horizon in HORIZONS
    ]

    common_target_dates = sorted(
        set.intersection(*target_date_sets)
    )

    assert len(common_target_dates) == 104

    common_date_predictions = validation_predictions.loc[
        validation_predictions["target_date"].isin(
            common_target_dates
        )
    ].copy()

    common_date_records = []

    for (
        horizon,
        model
    ), group in common_date_predictions.groupby(
        ["horizon_days", "model"]
    ):

        metrics = evaluate_admissions_forecast(
            group["actual_admissions"],
            group["predicted_admissions"]
        )

        common_date_records.append({
            "horizon_days": horizon,
            "model": model,
            **metrics
        })

    common_date_comparison = pd.DataFrame(
        common_date_records
    ).sort_values(
        ["horizon_days", "mae", "rmse"]
    ).reset_index(drop=True)

    assert len(common_date_comparison) == 24

    assert common_date_comparison["samples"].eq(104).all()

    print("Common validation target dates:", len(common_target_dates))

    print("Start:", min(common_target_dates).date())
    print("End:", max(common_target_dates).date())

    display(
        common_date_comparison[
            [
                "horizon_days",
                "model",
                "samples",
                "mae",
                "rmse",
                "mean_bias",
                "wape_pct"
            ]
        ]
    )

    print("\nCommon-date comparison completed.")

    # Notebook cell 39
    residual_records = []

    for (
        horizon,
        model
    ), group in validation_predictions.groupby(
        ["horizon_days", "model"]
    ):

        errors = group["error"].to_numpy(dtype=float)

        absolute_errors = np.abs(errors)

        residual_records.append({
            "horizon_days": horizon,
            "model": model,
            "samples": len(errors),

            "mean_error": float(errors.mean()),

            "median_error": float(np.median(errors)),

            "error_std": float(
                np.std(errors, ddof=1)
            ),

            "error_p05": float(
                np.quantile(errors, 0.05)
            ),

            "error_p95": float(
                np.quantile(errors, 0.95)
            ),

            "absolute_error_p90": float(
                np.quantile(absolute_errors, 0.90)
            ),

            "maximum_absolute_error": float(
                absolute_errors.max()
            ),

            "underprediction_pct": float(
                100 * (errors < -1e-10).mean()
            ),

            "overprediction_pct": float(
                100 * (errors > 1e-10).mean()
            ),

            "exact_prediction_pct": float(
                100 * (np.abs(errors) <= 1e-10).mean()
            ),

            "large_error_over_10_pct": float(
                100 * (absolute_errors > 10).mean()
            )
        })

    baseline_residual_summary = pd.DataFrame(
        residual_records
    )

    assert len(baseline_residual_summary) == 24

    assert np.allclose(
        baseline_residual_summary[
            "underprediction_pct"
        ]
        + baseline_residual_summary[
            "overprediction_pct"
        ]
        + baseline_residual_summary[
            "exact_prediction_pct"
        ],
        100
    )

    display(baseline_residual_summary)

    print("\nResidual analysis completed.")

    # Notebook cell 41
    LOW_ADMISSION_THRESHOLD = float(
        training_history.quantile(0.25)
    )

    HIGH_ADMISSION_THRESHOLD = float(
        training_history.quantile(0.75)
    )

    assert LOW_ADMISSION_THRESHOLD < HIGH_ADMISSION_THRESHOLD

    print(
        "Training-derived low threshold:",
        LOW_ADMISSION_THRESHOLD
    )

    print(
        "Training-derived high threshold:",
        HIGH_ADMISSION_THRESHOLD
    )

    volume_predictions = validation_predictions.copy()

    volume_predictions["admission_volume_group"] = np.select(
        [
            volume_predictions["actual_admissions"]
            <= LOW_ADMISSION_THRESHOLD,

            volume_predictions["actual_admissions"]
            >= HIGH_ADMISSION_THRESHOLD
        ],
        [
            "low_admissions",
            "high_admissions"
        ],
        default="typical_admissions"
    )

    volume_subgroup_records = []

    for (
        horizon,
        model,
        volume_group
    ), group in volume_predictions.groupby(
        [
            "horizon_days",
            "model",
            "admission_volume_group"
        ]
    ):

        metrics = evaluate_admissions_forecast(
            group["actual_admissions"],
            group["predicted_admissions"]
        )

        volume_subgroup_records.append({
            "horizon_days": horizon,
            "model": model,
            "admission_volume_group": volume_group,

            "underprediction_pct": float(
                100 * (group["error"] < -1e-10).mean()
            ),

            **metrics
        })

    admission_volume_subgroup_summary = pd.DataFrame(
        volume_subgroup_records
    )

    subgroup_counts = (
        admission_volume_subgroup_summary
        .groupby(["horizon_days", "model"])["samples"]
        .sum()
    )

    for (horizon, model), count in subgroup_counts.items():

        assert count == EXPECTED_PARTITIONS[
            horizon
        ]["validation"]

    print("\nAdmission volume subgroup counts:")

    display(
        volume_predictions.loc[
            volume_predictions["model"] == "weekday_mean"
        ]
        .groupby([
            "horizon_days",
            "admission_volume_group"
        ])
        .size()
        .reset_index(name="samples")
    )

    print("\nSelected baseline subgroup performance:")

    display(
        admission_volume_subgroup_summary.loc[
            admission_volume_subgroup_summary["model"]
            == "weekday_mean",
            [
                "horizon_days",
                "admission_volume_group",
                "samples",
                "mae",
                "rmse",
                "mean_bias",
                "underprediction_pct",
                "aggregate_error_pct"
            ]
        ]
    )

    print("\nAll subgroup records:",
          len(admission_volume_subgroup_summary))

    print("Admission volume analysis completed.")

    # Notebook cell 43
    weekday_predictions = validation_predictions.copy()

    weekday_predictions["target_weekday"] = (
        weekday_predictions["target_date"].dt.dayofweek
    )

    weekday_subgroup_records = []

    for (
        horizon,
        model,
        weekday
    ), group in weekday_predictions.groupby(
        ["horizon_days", "model", "target_weekday"]
    ):

        metrics = evaluate_admissions_forecast(
            group["actual_admissions"],
            group["predicted_admissions"]
        )

        weekday_subgroup_records.append({
            "horizon_days": horizon,
            "model": model,
            "weekday": weekday,
            "weekday_name": weekday_names[weekday],
            **metrics
        })

    weekday_subgroup_summary = pd.DataFrame(
        weekday_subgroup_records
    )

    assert len(weekday_subgroup_summary) == 168

    display(
        weekday_subgroup_summary.loc[
            weekday_subgroup_summary["model"]
            == "weekday_mean",
            [
                "horizon_days",
                "weekday_name",
                "samples",
                "mae",
                "rmse",
                "mean_bias",
                "aggregate_error_pct"
            ]
        ]
    )

    print(
        "\nWeekday diagnostic records:",
        len(weekday_subgroup_summary)
    )

    print("Weekday performance analysis completed.")

    # Notebook cell 47
    baseline_configuration = {
        "artifact_version": "1.0.0",

        "task": "hospital_admissions_forecasting",

        "deployment_status": "research_prototype",

        "dataset": "HDHI",

        "target": DAILY_TARGET,

        "target_definition": (
            "Recorded daily cohort admissions"
        ),

        "forecast_origin": "end_of_day",

        "forecast_horizons": HORIZONS,

        "forecast_type": "point_forecast",

        "cumulative_forecast": False,

        "observation_start": (
            OBSERVATION_START.strftime("%Y-%m-%d")
        ),

        "training_cutoff": (
            TRAIN_END.strftime("%Y-%m-%d")
        ),

        "validation_start": (
            VALIDATION_START.strftime("%Y-%m-%d")
        ),

        "validation_cutoff": (
            VALIDATION_END.strftime("%Y-%m-%d")
        ),

        "test_start": TEST_START.strftime("%Y-%m-%d"),

        "test_end": TEST_END.strftime("%Y-%m-%d"),

        "training_observations": len(training_history),

        "baseline_models": BASELINE_MODELS,

        "best_baseline_by_horizon": {
            str(horizon): model
            for horizon, model
            in best_baseline_by_horizon.items()
        },

        "selection_metric": SELECTION_METRIC,

        "selection_tiebreaker": SELECTION_TIEBREAKER,

        "selection_partition": "validation",

        "test_evaluated": False,

        "minimum_prediction": MINIMUM_PREDICTION,

        "prediction_rounding": False,

        "minimum_history_days": 28,

        "seasonal_period": SEASONAL_PERIOD,

        "training_statistical_policy": (
            "expanding_history"
        ),

        "validation_statistical_policy": (
            "frozen_training_parameters"
        ),

        "rolling_history_policy": (
            "observations_available_at_forecast_origin"
        ),

        "bias_definition": "predicted_minus_actual",

        "low_admission_threshold": (
            LOW_ADMISSION_THRESHOLD
        ),

        "high_admission_threshold": (
            HIGH_ADMISSION_THRESHOLD
        ),

        "validation_results": (
            best_baseline_summary.to_dict(
                orient="records"
            )
        ),

        "random_state": RANDOM_STATE,

        "warnings": [
            "Historical single-hospital cohort data.",
            "Forecasts represent recorded admissions, "
            "not unrestricted hospital demand.",
            "Selected baselines underestimate "
            "high-admission validation days.",
            "Held-out test evaluation is pending.",
            "Prediction intervals are not yet calibrated.",
            "Not validated for live hospital deployment."
        ],

        "versions": {
            "python": sys.version.split()[0],
            "numpy": version("numpy"),
            "pandas": version("pandas"),
            "scikit-learn": version("scikit-learn"),
            "joblib": version("joblib")
        }
    }

    baseline_artifact = {
        "artifact_version": "1.0.0",

        "task": "hospital_admissions_forecasting",

        "parameters": baseline_parameters,

        "supported_models": BASELINE_MODELS,

        "supported_horizons": HORIZONS,

        "best_baseline_by_horizon": (
            best_baseline_by_horizon
        ),

        "configuration": baseline_configuration
    }

    BASELINE_ARTIFACT_PATH = (
        MODEL_DIR
        / "hdhi_admissions_baseline_models.joblib"
    )

    joblib.dump(
        baseline_artifact,
        BASELINE_ARTIFACT_PATH,
        compress=3
    )

    assert BASELINE_ARTIFACT_PATH.is_file()

    print("Baseline artifact saved successfully.")

    print("Path:", BASELINE_ARTIFACT_PATH)

    print(
        "Artifact size (KB):",
        round(
            BASELINE_ARTIFACT_PATH.stat().st_size / 1024,
            2
        )
    )

    print("\nArtifact keys:")

    for key in baseline_artifact:
        print("-", key)

    print("\nSelected baseline models:")

    print(best_baseline_by_horizon)

    # Notebook cell 49
    loaded_baseline_artifact = joblib.load(
        BASELINE_ARTIFACT_PATH
    )

    assert loaded_baseline_artifact[
        "artifact_version"
    ] == "1.0.0"

    assert loaded_baseline_artifact[
        "supported_models"
    ] == BASELINE_MODELS

    assert loaded_baseline_artifact[
        "supported_horizons"
    ] == HORIZONS

    assert loaded_baseline_artifact[
        "parameters"
    ] == baseline_parameters

    assert loaded_baseline_artifact[
        "best_baseline_by_horizon"
    ] == best_baseline_by_horizon

    assert not loaded_baseline_artifact[
        "configuration"
    ]["test_evaluated"]

    reproduced_records = []

    for horizon in HORIZONS:

        validation_df = forecast_datasets[horizon].loc[
            forecast_datasets[horizon]["partition"]
            == "validation"
        ]

        for _, row in validation_df.iterrows():

            predictions = predict_baselines(
                origin_date=row["origin_date"],
                target_date=row["target_date"],
                history=daily_admissions,

                parameters=loaded_baseline_artifact[
                    "parameters"
                ],

                partition="validation"
            )

            for model, prediction in predictions.items():

                reproduced_records.append({
                    "horizon_days": horizon,

                    "origin_date": row["origin_date"],

                    "target_date": row["target_date"],

                    "model": model,

                    "reproduced_prediction": prediction
                })

    reproduced_predictions = pd.DataFrame(
        reproduced_records
    )

    verification_keys = [
        "horizon_days",
        "origin_date",
        "target_date",
        "model"
    ]

    artifact_comparison = validation_predictions.merge(
        reproduced_predictions,
        on=verification_keys,
        how="outer",
        validate="one_to_one",
        indicator=True
    )

    assert artifact_comparison["_merge"].eq("both").all()

    assert len(artifact_comparison) == 2576

    artifact_comparison["absolute_difference"] = (
        artifact_comparison["predicted_admissions"]
        - artifact_comparison["reproduced_prediction"]
    ).abs()

    artifact_verification_summary = (
        artifact_comparison
        .groupby(["horizon_days", "model"])
        .agg(
            predictions_verified=(
                "absolute_difference", "size"
            ),

            maximum_absolute_difference=(
                "absolute_difference", "max"
            ),

            mean_absolute_difference=(
                "absolute_difference", "mean"
            )
        )
        .reset_index()
    )

    artifact_verification_summary["passed"] = (
        artifact_verification_summary[
            "maximum_absolute_difference"
        ].le(1e-12)
    )

    assert len(artifact_verification_summary) == 24

    assert artifact_verification_summary["passed"].all()

    display(artifact_verification_summary)

    print("\nArtifact verification completed.")

    print(
        "Total reproduced predictions:",
        len(artifact_comparison)
    )

    print(
        "Maximum prediction difference:",
        artifact_comparison[
            "absolute_difference"
        ].max()
    )

    print(
        "Model-horizon combinations verified:",
        len(artifact_verification_summary)
    )

    # Notebook cell 51
    total_completed_checks = (
        len(daily_validation_report)
        + len(forecast_validation_report)
        + len(leakage_validation_report)
        + len(baseline_smoke_test_report)
        + len(prediction_validation_report)
        + 7
    )

    assert total_completed_checks == 258

    day8_summary_records = [
        ("module", "hospital_admissions_forecasting"),

        ("observation_days", len(daily_activity)),

        ("training_history_days", len(training_history)),

        ("forecast_horizons", "1, 3, 7"),

        ("baseline_methods", len(BASELINE_MODELS)),

        (
            "model_horizon_combinations",
            len(BASELINE_MODELS) * len(HORIZONS)
        ),

        (
            "development_validation_checks",
            total_completed_checks
        ),

        (
            "training_predictions",
            int(
                baseline_predictions["partition"]
                .eq("train").sum()
            )
        ),

        (
            "validation_predictions",
            len(validation_predictions)
        ),

        ("total_predictions", len(baseline_predictions)),

        ("metric_records", len(baseline_metrics)),

        ("common_validation_dates", len(common_target_dates)),

        ("low_admission_threshold", LOW_ADMISSION_THRESHOLD),

        ("high_admission_threshold", HIGH_ADMISSION_THRESHOLD),

        (
            "artifact_predictions_verified",
            len(artifact_comparison)
        ),

        (
            "artifact_maximum_prediction_difference",
            artifact_comparison[
                "absolute_difference"
            ].max()
        ),

        ("test_evaluated", TEST_EVALUATED),

        ("selection_metric", SELECTION_METRIC),

        ("selection_partition", "validation"),

        ("deployment_status", "research_prototype")
    ]

    for _, row in best_baseline_summary.iterrows():

        horizon = int(row["horizon_days"])

        for metric in [
            "model",
            "mae",
            "rmse",
            "mean_bias",
            "wape_pct",
            "aggregate_error_pct"
        ]:

            day8_summary_records.append((
                f"best_{horizon}d_{metric}",
                row[metric]
            ))

    day8_summary = pd.DataFrame(
        day8_summary_records,
        columns=["metric", "value"]
    )

    display(day8_summary)

    print("\nDay 8 research summary prepared.")

    # Notebook cell 53
    report_exports = {
        "day8_summary.csv":
            day8_summary,

        "hdhi_admissions_daily_validation.csv":
            daily_validation_report,

        "hdhi_admissions_forecast_dataset_validation.csv":
            forecast_validation_report,

        "hdhi_admissions_feature_leakage_validation.csv":
            leakage_validation_report,

        "hdhi_admissions_weekday_baseline_summary.csv":
            weekday_baseline_summary,

        "hdhi_admissions_baseline_smoke_tests.csv":
            baseline_smoke_test_report,

        "hdhi_admissions_baseline_prediction_counts.csv":
            prediction_count_summary,

        "hdhi_admissions_baseline_prediction_validation.csv":
            prediction_validation_report,

        "hdhi_admissions_baseline_training_comparison.csv":
            training_comparison,

        "hdhi_admissions_baseline_validation_comparison.csv":
            validation_ranked,

        "hdhi_admissions_best_baseline_summary.csv":
            best_baseline_summary,

        "hdhi_admissions_baseline_improvement_summary.csv":
            baseline_improvement_summary,

        "hdhi_admissions_baseline_common_date_comparison.csv":
            common_date_comparison,

        "hdhi_admissions_baseline_residual_summary.csv":
            baseline_residual_summary,

        "hdhi_admissions_baseline_volume_subgroups.csv":
            admission_volume_subgroup_summary,

        "hdhi_admissions_baseline_weekday_subgroups.csv":
            weekday_subgroup_summary,

        "hdhi_admissions_baseline_artifact_verification.csv":
            artifact_verification_summary
    }

    export_records = []

    for filename, dataframe in report_exports.items():

        path = REPORT_DIR / filename

        dataframe.to_csv(
            path,
            index=False,
            date_format="%Y-%m-%d"
        )

        export_records.append({
            "file": filename,
            "category": "research_report",
            "rows": len(dataframe),
            "columns": dataframe.shape[1]
        })

    # Save detailed predictions locally

    PREDICTIONS_PATH = (
        PROCESSED_DIR
        / "hdhi_admissions_baseline_predictions.csv"
    )

    baseline_predictions.to_csv(
        PREDICTIONS_PATH,
        index=False,
        date_format="%Y-%m-%d"
    )

    export_records.append({
        "file": PREDICTIONS_PATH.name,
        "category": "local_processed_data",
        "rows": len(baseline_predictions),
        "columns": baseline_predictions.shape[1]
    })

    # Save configuration metadata

    CONFIGURATION_PATH = (
        REPORT_DIR
        / "hdhi_admissions_baseline_configuration.json"
    )

    with CONFIGURATION_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            baseline_configuration,
            file,
            indent=2,
            allow_nan=False
        )

    export_summary = pd.DataFrame(export_records)

    EXPORT_SUMMARY_PATH = (
        REPORT_DIR
        / "hdhi_admissions_baseline_export_summary.csv"
    )

    export_summary.to_csv(
        EXPORT_SUMMARY_PATH,
        index=False
    )

    display(export_summary)

    print("\nResearch CSV reports:", len(report_exports))

    print("Export summary CSV: 1")

    print("Configuration JSON: 1")

    print("Local prediction CSV: 1")

    print("Model artifact: 1")

    print("\nAll Day 8 exports completed.")

    # Notebook cell 55
    export_verification_records = []

    files_to_verify = [
        *[
            (REPORT_DIR / filename, dataframe)
            for filename, dataframe
            in report_exports.items()
        ],

        (PREDICTIONS_PATH, baseline_predictions),

        (EXPORT_SUMMARY_PATH, export_summary)
    ]

    for path, original in files_to_verify:

        assert path.is_file(), (
            f"Missing export: {path.name}"
        )

        reloaded = pd.read_csv(
            path,
            float_precision="round_trip"
        )

        shape_match = (
            reloaded.shape == original.shape
        )

        columns_match = (
            reloaded.columns.tolist()
            == original.columns.tolist()
        )

        assert shape_match

        assert columns_match

        # Compare against the serialized representation
        # to handle dates and mixed-type summary columns.

        from io import StringIO

        expected = pd.read_csv(
            StringIO(
                original.to_csv(
                    index=False,
                    date_format="%Y-%m-%d"
                )
            ),
            float_precision="round_trip"
        )

        pd.testing.assert_frame_equal(
            expected,
            reloaded,
            check_dtype=False,
            check_exact=False,
            rtol=1e-9,
            atol=1e-9
        )

        export_verification_records.append({
            "file": path.name,
            "exists": True,
            "shape_match": shape_match,
            "columns_match": columns_match,
            "content_match": True,
            "passed": True
        })

    # Verify configuration JSON

    with CONFIGURATION_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:

        reloaded_configuration = json.load(file)

    assert reloaded_configuration == baseline_configuration

    assert reloaded_configuration["test_evaluated"] is False

    export_verification_records.append({
        "file": CONFIGURATION_PATH.name,
        "exists": True,
        "shape_match": "not_applicable",
        "columns_match": "not_applicable",
        "content_match": True,
        "passed": True
    })

    export_verification_report = pd.DataFrame(
        export_verification_records
    )

    assert len(export_verification_report) == 20

    assert export_verification_report["passed"].all()

    export_verification_report.to_csv(
        REPORT_DIR
        / "hdhi_admissions_baseline_export_verification.csv",
        index=False
    )

    display(export_verification_report)

    print(
        "\nExport verification passed:",
        export_verification_report["passed"].sum(),
        "/",
        len(export_verification_report)
    )

    print("Configuration JSON verified.")

    print("Detailed predictions verified.")

    print("Held-out test evaluated:", TEST_EVALUATED)

if __name__ == "__main__":
    main()
