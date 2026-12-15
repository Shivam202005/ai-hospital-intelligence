"""Reproduce frozen HDHI LOS evaluation from notebook 14; no retraining."""
import argparse
from pathlib import Path

def display(value):
    print(value.to_string(index=False) if hasattr(value, "to_string") else value)

def run_evaluation(data_dir, source_report_dir, source_model_dir, report_dir, model_dir):
    ROOT = Path(__file__).resolve().parents[2]
    DATA_DIR = Path(data_dir)
    SOURCE_REPORT_DIR = Path(source_report_dir)
    SOURCE_MODEL_DIR = Path(source_model_dir)
    REPORT_DIR = Path(report_dir)
    MODEL_DIR = Path(model_dir)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    # Notebook cell 2


    import json
    import sys
    import platform
    import warnings
    import hashlib

    import numpy as np
    import pandas as pd




    import joblib
    import sklearn
    import xgboost
    import catboost

    from sklearn.metrics import (
        mean_absolute_error,
        root_mean_squared_error,
        r2_score,
        median_absolute_error
    )



    RANDOM_STATE = 42

    np.random.seed(RANDOM_STATE)

    pd.set_option("display.max_columns", 50)
    pd.set_option("display.max_rows", 100)

    print("Python:", sys.version.split()[0])
    print("Architecture:", platform.machine())
    print("Pandas:", pd.__version__)
    print("NumPy:", np.__version__)
    print("Scikit-learn:", sklearn.__version__)
    print("XGBoost:", xgboost.__version__)
    print("CatBoost:", catboost.__version__)
    print("Joblib:", joblib.__version__)

    print("\nALL REQUIRED LIBRARIES IMPORTED")

    # Notebook cell 3
    DATA_PATH = (
        DATA_DIR / "hdhi_los_model_ready.csv"
    )

    BASELINE_MODEL_PATH = (
        SOURCE_MODEL_DIR / "hdhi_los_baseline_models.joblib"
    )

    ADVANCED_MODEL_PATH = (
        SOURCE_MODEL_DIR / "hdhi_los_advanced_models.joblib"
    )

    BASELINE_CONFIG_PATH = (
        SOURCE_REPORT_DIR / "hdhi_los_baseline_configuration.json"
    )

    ADVANCED_CONFIG_PATH = (
        SOURCE_REPORT_DIR / "hdhi_los_advanced_configuration.json"
    )

    CANDIDATE_PATH = (
        SOURCE_REPORT_DIR / "hdhi_los_candidate_selection_summary.csv"
    )

    VALIDATION_REPORT_PATH = (
        SOURCE_REPORT_DIR / "hdhi_los_combined_validation_comparison.csv"
    )

    RESOURCE_REPORT_PATH = (
        SOURCE_REPORT_DIR / "hdhi_los_resource_bias_summary.csv"
    )

    required_paths = [
        DATA_PATH,
        BASELINE_MODEL_PATH,
        ADVANCED_MODEL_PATH,
        BASELINE_CONFIG_PATH,
        ADVANCED_CONFIG_PATH,
        CANDIDATE_PATH,
        VALIDATION_REPORT_PATH,
        RESOURCE_REPORT_PATH
    ]

    for path in required_paths:

        assert path.is_file(), f"Missing: {path}"

        print("PASS |", path.name)

    print("\nProject root:", ROOT)

    print("ALL EVALUATION INPUT FILES VERIFIED")

    # Notebook cell 4
    baseline_config = json.loads(
        BASELINE_CONFIG_PATH.read_text()
    )

    advanced_config = json.loads(
        ADVANCED_CONFIG_PATH.read_text()
    )

    candidate_selection = pd.read_csv(
        CANDIDATE_PATH
    )

    validation_reference = pd.read_csv(
        VALIDATION_REPORT_PATH
    )

    resource_reference = pd.read_csv(
        RESOURCE_REPORT_PATH
    )

    assert baseline_config["test_evaluated"] is False

    assert advanced_config["test_evaluated"] is False

    assert (
        baseline_config["features"]
        == advanced_config["features"]
    )

    assert len(candidate_selection) == 4

    assert len(validation_reference) == 11

    print("Frozen candidate selection:")

    display(candidate_selection)

    print("\nPrevious validation leaderboard:")

    display(validation_reference.round(4))

    print("FROZEN CONFIGURATIONS VERIFIED")

    # Notebook cell 5
    FROZEN_CANDIDATES = {
        "individual_los": "catboost_mae",

        "large_error_control": "random_forest",

        "aggregate_bed_day_bias": "global_mean",

        "simple_reference": "admission_type_median"
    }

    recorded_candidates = dict(
        zip(
            candidate_selection["role"],
            candidate_selection["model"]
        )
    )

    assert recorded_candidates == FROZEN_CANDIDATES

    EVALUATION_PROTOCOL = {
        "evaluation_partition": "test",

        "model_selection_partition": "validation",

        "evaluate_all_frozen_models": True,

        "hyperparameter_tuning_on_test": False,

        "model_refitting_on_test": False,

        "candidate_reselection_on_test": False,

        "primary_individual_metric": "mae",

        "large_error_metric": "rmse",

        "aggregate_metric":
            "absolute_bed_day_error_pct",

        "bias_definition":
            "predicted_minus_actual",

        "minimum_prediction_days": 1.0,

        "prediction_rounding": False,

        "prolonged_stay_threshold_days": 14,

        "uncertainty_calibration_partition":
            "validation",

        "nominal_interval_coverage": 0.90,

        "frozen_candidates": FROZEN_CANDIDATES
    }

    print(
        json.dumps(
            EVALUATION_PROTOCOL,
            indent=2
        )
    )

    print("\nEVALUATION PROTOCOL FROZEN")

    # Notebook cell 6
    df = pd.read_csv(
        DATA_PATH,

        dtype={
            "patient_id": "string"
        },

        parse_dates=[
            "admission_date",
            "discharge_date"
        ]
    )

    assert df.shape == (13881, 13)

    partition_summary = (
        df.groupby("partition")
        .agg(
            samples=("patient_id", "size"),

            unique_patients=(
                "patient_id", "nunique"
            ),

            first_admission=(
                "admission_date", "min"
            ),

            last_admission=(
                "admission_date", "max"
            ),

            last_discharge=(
                "discharge_date", "max"
            )
        )
        .reset_index()
    )

    display(partition_summary)

    expected_counts = {
        "train": 9185,
        "train_label_pending": 117,
        "validation": 2032,
        "validation_label_pending": 105,
        "test": 2442
    }

    assert (
        df["partition"].value_counts().to_dict()
        == expected_counts
    )

    print("Dataset shape:", df.shape)

    print("DATASET PARTITIONS VERIFIED")

    # Notebook cell 7
    FEATURES = [
        "age",
        "gender",
        "residence",
        "admission_type",
        "admission_weekday",
        "admission_month",
        "admission_is_weekend"
    ]

    NUMERIC_FEATURES = [
        "age"
    ]

    CATEGORICAL_FEATURES = [
        feature
        for feature in FEATURES
        if feature not in NUMERIC_FEATURES
    ]

    TARGET = "calendar_los_days"

    EXCLUDED_FEATURES = [
        "patient_id",
        "admission_date",
        "discharge_date",
        "partition",
        "seen_in_training",
        TARGET
    ]

    assert FEATURES == baseline_config["features"]

    assert FEATURES == advanced_config["features"]

    assert TARGET == baseline_config["target"]

    assert TARGET == advanced_config["target"]

    assert not (
        set(FEATURES)
        & set(EXCLUDED_FEATURES)
    )

    assert set(FEATURES).issubset(df.columns)

    feature_contract = pd.DataFrame({
        "feature": FEATURES,

        "feature_type": [
            "numeric"
            if feature in NUMERIC_FEATURES
            else "categorical"

            for feature in FEATURES
        ]
    })

    display(feature_contract)

    print("Predictors:", len(FEATURES))

    print("Target:", TARGET)

    print("FEATURE CONTRACT VERIFIED")

    # Notebook cell 8
    TRAIN_END = pd.Timestamp("2018-08-23")

    VALIDATION_START = pd.Timestamp("2018-08-24")

    VALIDATION_END = pd.Timestamp("2018-12-11")

    TEST_START = pd.Timestamp("2018-12-12")

    TEST_END = pd.Timestamp("2019-03-31")

    train_df = df.loc[
        df["partition"] == "train"
    ].copy()

    validation_df = df.loc[
        df["partition"] == "validation"
    ].copy()

    test_df = df.loc[
        df["partition"] == "test"
    ].copy()

    assert len(train_df) == 9185

    assert len(validation_df) == 2032

    assert len(test_df) == 2442

    assert (
        train_df["discharge_date"]
        <= TRAIN_END
    ).all()

    assert (
        validation_df["admission_date"]
        >= VALIDATION_START
    ).all()

    assert (
        validation_df["discharge_date"]
        <= VALIDATION_END
    ).all()

    assert test_df["admission_date"].between(
        TEST_START,
        TEST_END
    ).all()

    assert set(train_df.index).isdisjoint(
        validation_df.index
    )

    assert set(train_df.index).isdisjoint(
        test_df.index
    )

    assert set(validation_df.index).isdisjoint(
        test_df.index
    )

    print("Training samples:", len(train_df))

    print("Validation samples:", len(validation_df))

    print("Test samples:", len(test_df))

    print(
        "Test admission range:",
        test_df["admission_date"].min().date(),
        "to",
        test_df["admission_date"].max().date()
    )

    print(
        "Last observed test discharge:",
        test_df["discharge_date"].max().date()
    )

    print("\nCHRONOLOGICAL HOLDOUT VERIFIED")

    # Notebook cell 9
    X_train = train_df[FEATURES].copy()

    y_train = train_df[TARGET].copy()

    X_validation = validation_df[FEATURES].copy()

    y_validation = validation_df[TARGET].copy()

    X_test = test_df[FEATURES].copy()

    y_test = test_df[TARGET].copy()

    partition_matrices = {
        "train": (X_train, y_train),

        "validation": (
            X_validation,
            y_validation
        ),

        "test": (X_test, y_test)
    }

    matrix_records = []

    for name, (X, y) in partition_matrices.items():

        assert X.columns.tolist() == FEATURES

        assert len(X) == len(y)

        assert X.isna().sum().sum() == 0

        assert y.isna().sum() == 0

        assert np.isfinite(
            y.to_numpy(dtype=float)
        ).all()

        assert (y >= 1).all()

        matrix_records.append({
            "partition": name,

            "samples": len(X),

            "predictors": X.shape[1],

            "missing_predictors":
                X.isna().sum().sum(),

            "missing_targets":
                y.isna().sum(),

            "validation_passed": True
        })

    evaluation_matrix_summary = pd.DataFrame(
        matrix_records
    )

    display(evaluation_matrix_summary)

    print("ALL EVALUATION MATRICES VERIFIED")

    # Notebook cell 10
    baseline_artifact = joblib.load(
        BASELINE_MODEL_PATH
    )

    advanced_artifact = joblib.load(
        ADVANCED_MODEL_PATH
    )

    assert baseline_artifact["features"] == FEATURES

    assert advanced_artifact["features"] == FEATURES

    assert baseline_artifact["target"] == TARGET

    assert advanced_artifact["target"] == TARGET

    assert advanced_artifact["test_evaluated"] is False

    baseline_models = baseline_artifact["models"]

    advanced_models = advanced_artifact["models"]

    assert len(baseline_models) == 5

    assert len(advanced_models) == 6

    assert not (
        set(baseline_models)
        & set(advanced_models)
    )

    ALL_MODEL_NAMES = (
        list(baseline_models)
        + list(advanced_models)
    )

    assert len(ALL_MODEL_NAMES) == 11

    assert set(
        FROZEN_CANDIDATES.values()
    ).issubset(ALL_MODEL_NAMES)

    print("Baseline models:")

    for name in baseline_models:
        print(" -", name)

    print("\nAdvanced models:")

    for name in advanced_models:
        print(" -", name)

    print("\nALL 11 FROZEN MODELS LOADED")

    # Notebook cell 11
    def calculate_sha256(path):

        hasher = hashlib.sha256()

        with open(path, "rb") as file:

            for chunk in iter(
                lambda: file.read(65536),
                b""
            ):
                hasher.update(chunk)

        return hasher.hexdigest()


    ORIGINAL_ARTIFACT_HASHES = {
        BASELINE_MODEL_PATH.name:
            calculate_sha256(BASELINE_MODEL_PATH),

        ADVANCED_MODEL_PATH.name:
            calculate_sha256(ADVANCED_MODEL_PATH)
    }

    artifact_integrity_summary = pd.DataFrame([
        {
            "artifact": path.name,

            "size_bytes": path.stat().st_size,

            "sha256":
                ORIGINAL_ARTIFACT_HASHES[path.name]
        }

        for path in [
            BASELINE_MODEL_PATH,
            ADVANCED_MODEL_PATH
        ]
    ])

    display(artifact_integrity_summary)

    print("ORIGINAL MODEL FINGERPRINTS RECORDED")

    # Notebook cell 12
    def constrain_predictions(predictions):

        predictions = np.asarray(
            predictions,
            dtype=float
        ).reshape(-1)

        assert np.isfinite(predictions).all()

        return np.maximum(
            predictions,
            1.0
        )


    def predict_los(model_name, X):

        X = X[FEATURES].copy()

        if model_name in baseline_models:

            model = baseline_models[model_name]

            if model_name in [
                "global_mean",
                "global_median"
            ]:

                predictions = model.predict(
                    X[["age"]]
                )

            elif model_name == "admission_type_median":

                predictions = (
                    X["admission_type"]
                    .map(model["group_medians"])
                    .fillna(model["fallback_prediction"])
                    .to_numpy(dtype=float)
                )

            else:

                predictions = model.predict(X)

        elif model_name in advanced_models:

            entry = advanced_models[model_name]

            model = entry["model"]

            if entry["input_type"] == "encoded":

                prepared = advanced_artifact[
                    "tree_preprocessor"
                ].transform(X)

            elif entry["input_type"] == "catboost":

                prepared = X.copy()

                for feature in CATEGORICAL_FEATURES:

                    prepared[feature] = (
                        prepared[feature].astype(str)
                    )

                prepared["age"] = (
                    prepared["age"].astype(float)
                )

            else:

                raise ValueError(
                    "Unsupported model input type"
                )

            predictions = model.predict(prepared)

        else:

            raise ValueError(
                f"Unknown model: {model_name}"
            )

        predictions = constrain_predictions(
            predictions
        )

        assert len(predictions) == len(X)

        return predictions


    print("UNIFIED LOS INFERENCE FUNCTION READY")

    # Notebook cell 13
    validation_predictions = {}

    validation_verification_records = []

    for name in ALL_MODEL_NAMES:

        predictions = predict_los(
            name,
            X_validation
        )

        validation_predictions[name] = predictions

        reproduced_mae = mean_absolute_error(
            y_validation,
            predictions
        )

        expected_mae = float(
            validation_reference.loc[
                validation_reference["model"] == name,
                "mae"
            ].iloc[0]
        )

        np.testing.assert_allclose(
            reproduced_mae,
            expected_mae,
            rtol=1e-8,
            atol=1e-8
        )

        validation_verification_records.append({
            "model": name,

            "expected_mae": expected_mae,

            "reproduced_mae": reproduced_mae,

            "absolute_difference":
                abs(reproduced_mae - expected_mae),

            "prediction_count":
                len(predictions),

            "verification_passed": True
        })

        print("PASS |", name)

    validation_reproduction_summary = pd.DataFrame(
        validation_verification_records
    )

    display(
        validation_reproduction_summary.round(10)
    )

    assert len(validation_predictions) == 11

    print("=" * 65)
    print("VALIDATION REPRODUCTION COMPLETE")
    print("Models verified: 11/11")
    print("Predictions generated:", 11 * len(X_validation))
    print("No test predictions generated yet")
    print("=" * 65)

    # Notebook cell 14
    def evaluate_los(model_name, y_true, y_pred):

        actual = np.asarray(
            y_true,
            dtype=float
        ).reshape(-1)

        predicted = np.asarray(
            y_pred,
            dtype=float
        ).reshape(-1)

        assert len(actual) == len(predicted)

        assert np.isfinite(actual).all()
        assert np.isfinite(predicted).all()

        assert (actual >= 1).all()
        assert (predicted >= 1).all()

        errors = predicted - actual

        absolute_errors = np.abs(errors)

        actual_bed_days = actual.sum()

        predicted_bed_days = predicted.sum()

        aggregate_error = errors.sum()

        return {
            "model": model_name,

            "samples": len(actual),

            "mae": mean_absolute_error(
                actual, predicted
            ),

            "rmse": root_mean_squared_error(
                actual, predicted
            ),

            "r2": (
                r2_score(actual, predicted)
                if len(actual) > 1
                and np.var(actual) > 0
                else np.nan
            ),

            "mean_bias": errors.mean(),

            "median_absolute_error":
                median_absolute_error(
                    actual, predicted
                ),

            "within_1_day_pct":
                (absolute_errors <= 1).mean() * 100,

            "within_2_days_pct":
                (absolute_errors <= 2).mean() * 100,

            "within_3_days_pct":
                (absolute_errors <= 3).mean() * 100,

            "actual_mean_los": actual.mean(),

            "predicted_mean_los": predicted.mean(),

            "actual_bed_days": actual_bed_days,

            "predicted_bed_days": predicted_bed_days,

            "aggregate_bed_day_error":
                aggregate_error,

            "aggregate_bed_day_error_pct":
                aggregate_error / actual_bed_days * 100,

            "absolute_bed_day_error_pct":
                abs(aggregate_error)
                / actual_bed_days * 100
        }


    print("FINAL EVALUATION METRICS READY")

    # Notebook cell 15
    validation_metrics = pd.DataFrame([
        evaluate_los(
            name,
            y_validation,
            validation_predictions[name]
        )

        for name in ALL_MODEL_NAMES
    ])

    validation_metrics["model_family"] = (
        validation_metrics["model"].map(
            lambda name:
            "baseline"
            if name in baseline_models
            else "advanced"
        )
    )

    assert len(validation_metrics) == 11

    display(
        validation_metrics[
            [
                "model",
                "mae",
                "rmse",
                "r2",
                "mean_bias",
                "aggregate_bed_day_error_pct"
            ]
        ]
        .sort_values("mae")
        .round(4)
    )

    print("COMPLETE VALIDATION METRICS REPRODUCED")

    # Notebook cell 16
    NOMINAL_COVERAGE = 0.90

    interval_calibration = {}

    calibration_records = []

    for name in ALL_MODEL_NAMES:

        absolute_residuals = np.abs(
            y_validation.to_numpy(dtype=float)
            - validation_predictions[name]
        )

        n = len(absolute_residuals)

        rank = min(
            n,
            int(
                np.ceil(
                    (n + 1) * NOMINAL_COVERAGE
                )
            )
        )

        radius = float(
            np.sort(absolute_residuals)[rank - 1]
        )

        interval_calibration[name] = radius

        calibration_records.append({
            "model": name,

            "calibration_partition": "validation",

            "calibration_samples": n,

            "nominal_coverage":
                NOMINAL_COVERAGE,

            "quantile_rank": rank,

            "interval_radius_days": radius,

            "unclipped_interval_width_days":
                2 * radius
        })

    interval_calibration_summary = pd.DataFrame(
        calibration_records
    )

    assert len(interval_calibration) == 11

    assert all(
        np.isfinite(radius) and radius >= 0

        for radius in interval_calibration.values()
    )

    display(
        interval_calibration_summary.round(4)
    )

    print("PREDICTION INTERVAL CALIBRATION FROZEN")

    print("No test residuals used")

    # Notebook cell 17
    test_predictions = {}

    test_prediction_records = []

    for name in ALL_MODEL_NAMES:

        predictions = predict_los(
            name,
            X_test
        )

        assert len(predictions) == 2442

        assert np.isfinite(predictions).all()

        assert (predictions >= 1).all()

        test_predictions[name] = predictions

        test_prediction_records.append({
            "model": name,

            "prediction_count": len(predictions),

            "finite_predictions":
                np.isfinite(predictions).all(),

            "minimum_prediction":
                predictions.min(),

            "maximum_prediction":
                predictions.max(),

            "minimum_los_constraint":
                (predictions >= 1).all(),

            "verification_passed": True
        })

        print(
            "PASS |",
            name,
            "| Predictions:",
            len(predictions)
        )

    test_prediction_validation = pd.DataFrame(
        test_prediction_records
    )

    assert len(test_predictions) == 11

    assert sum(
        len(predictions)

        for predictions in test_predictions.values()
    ) == 26862

    display(
        test_prediction_validation.round(4)
    )

    print("=" * 65)
    print("HELD-OUT TEST PREDICTIONS GENERATED")
    print("Models evaluated: 11/11")
    print("Test samples per model: 2442")
    print("Total predictions: 26862")
    print("Model retraining: False")
    print("=" * 65)

    # Notebook cell 18
    test_comparison = pd.DataFrame([
        evaluate_los(
            name,
            y_test,
            test_predictions[name]
        )

        for name in ALL_MODEL_NAMES
    ])

    test_comparison["model_family"] = (
        test_comparison["model"].map(
            lambda name:
            "baseline"
            if name in baseline_models
            else "advanced"
        )
    )

    test_comparison = (
        test_comparison
        .sort_values(["mae", "rmse"])
        .reset_index(drop=True)
    )

    test_comparison.insert(
        0,
        "rank",
        np.arange(
            1,
            len(test_comparison) + 1
        )
    )

    assert len(test_comparison) == 11

    display(
        test_comparison[
            [
                "rank",
                "model",
                "model_family",
                "mae",
                "rmse",
                "r2",
                "mean_bias",
                "within_2_days_pct",
                "aggregate_bed_day_error_pct"
            ]
        ].round(4)
    )

    print("\nObserved lowest test MAE:")

    display(
        test_comparison.nsmallest(1, "mae")
    )

    print("\nObserved lowest test RMSE:")

    display(
        test_comparison.nsmallest(1, "rmse")
    )

    print("\nObserved lowest absolute aggregate bias:")

    display(
        test_comparison.nsmallest(
            1,
            "absolute_bed_day_error_pct"
        )
    )

    print("FINAL TEST LEADERBOARD GENERATED")

    # Notebook cell 20
    comparison_metrics = [
        "mae",
        "rmse",
        "r2",
        "mean_bias",
        "within_2_days_pct",
        "aggregate_bed_day_error_pct"
    ]

    validation_test_comparison = (
        validation_metrics[
            ["model"] + comparison_metrics
        ]
        .merge(
            test_comparison[
                ["model"] + comparison_metrics
            ],

            on="model",

            suffixes=(
                "_validation",
                "_test"
            ),

            validate="one_to_one"
        )
    )

    for metric in comparison_metrics:

        validation_test_comparison[
            f"{metric}_change"
        ] = (
            validation_test_comparison[
                f"{metric}_test"
            ]
            - validation_test_comparison[
                f"{metric}_validation"
            ]
        )

    for metric in ["mae", "rmse"]:

        validation_test_comparison[
            f"{metric}_change_pct"
        ] = (
            validation_test_comparison[
                f"{metric}_change"
            ]
            / validation_test_comparison[
                f"{metric}_validation"
            ]
            * 100
        )

    assert len(validation_test_comparison) == 11

    display(
        validation_test_comparison[
            [
                "model",
                "mae_validation",
                "mae_test",
                "mae_change_pct",
                "rmse_validation",
                "rmse_test",
                "rmse_change_pct",
                "r2_validation",
                "r2_test"
            ]
        ]
        .sort_values("mae_test")
        .round(4)
    )

    print("TEMPORAL GENERALIZATION ANALYSIS COMPLETE")

    # Notebook cell 21
    candidate_test_records = []

    for role, name in FROZEN_CANDIDATES.items():

        validation_row = validation_metrics.loc[
            validation_metrics["model"] == name
        ].iloc[0]

        test_row = test_comparison.loc[
            test_comparison["model"] == name
        ].iloc[0]

        selection_metric = (
            candidate_selection.loc[
                candidate_selection["role"] == role,
                "selection_metric"
            ].iloc[0]
        )

        candidate_test_records.append({
            "role": role,

            "model": name,

            "selection_metric": selection_metric,

            "validation_value":
                float(
                    validation_row[selection_metric]
                ),

            "test_value":
                float(
                    test_row[selection_metric]
                ),

            "test_mae":
                float(test_row["mae"]),

            "test_rmse":
                float(test_row["rmse"]),

            "test_r2":
                float(test_row["r2"]),

            "test_mean_bias":
                float(test_row["mean_bias"]),

            "test_bed_day_error_pct":
                float(
                    test_row[
                        "aggregate_bed_day_error_pct"
                    ]
                ),

            "selection_partition": "validation",

            "candidate_changed_after_test": False
        })

    candidate_test_summary = pd.DataFrame(
        candidate_test_records
    )

    assert len(candidate_test_summary) == 4

    assert dict(
        zip(
            candidate_test_summary["role"],
            candidate_test_summary["model"]
        )
    ) == FROZEN_CANDIDATES

    display(
        candidate_test_summary.round(4)
    )

    print("ALL FOUR FROZEN CANDIDATES EVALUATED")

    print("Candidate reselection: False")


    # Notebook cell 22
    reference_name = FROZEN_CANDIDATES[
        "simple_reference"
    ]

    reference_row = test_comparison.loc[
        test_comparison["model"] == reference_name
    ].iloc[0]

    reference_mae = float(
        reference_row["mae"]
    )

    reference_rmse = float(
        reference_row["rmse"]
    )

    test_improvement_summary = (
        test_comparison[
            [
                "model",
                "model_family",
                "mae",
                "rmse"
            ]
        ].copy()
    )

    test_improvement_summary[
        "mae_improvement_pct"
    ] = (
        (reference_mae
         - test_improvement_summary["mae"])
        / reference_mae
        * 100
    )

    test_improvement_summary[
        "rmse_improvement_pct"
    ] = (
        (reference_rmse
         - test_improvement_summary["rmse"])
        / reference_rmse
        * 100
    )

    test_improvement_summary[
        "beats_reference_mae"
    ] = (
        test_improvement_summary["mae"]
        < reference_mae
    )

    test_improvement_summary[
        "beats_reference_rmse"
    ] = (
        test_improvement_summary["rmse"]
        < reference_rmse
    )

    display(
        test_improvement_summary
        .sort_values(
            "mae_improvement_pct",
            ascending=False
        )
        .round(4)
    )

    print("Reference model:", reference_name)

    print("Reference test MAE:", reference_mae)

    print("Reference test RMSE:", reference_rmse)

    # Notebook cell 23
    distribution_records = []

    for name, (_, y) in partition_matrices.items():

        values = y.to_numpy(dtype=float)

        distribution_records.append({
            "partition": name,

            "samples": len(values),

            "mean_los": values.mean(),

            "median_los": np.median(values),

            "std_los": values.std(ddof=1),

            "minimum_los": values.min(),

            "maximum_los": values.max(),

            "p90_los": np.quantile(
                values, 0.90
            ),

            "p95_los": np.quantile(
                values, 0.95
            ),

            "prolonged_stays":
                (values > 14).sum(),

            "prolonged_stay_pct":
                (values > 14).mean() * 100,

            "total_bed_days":
                values.sum()
        })

    los_distribution_summary = pd.DataFrame(
        distribution_records
    )

    display(
        los_distribution_summary.round(4)
    )



    # Notebook cell 24
    test_resource_bias_summary = (
        test_comparison[
            [
                "model",
                "samples",
                "actual_bed_days",
                "predicted_bed_days",
                "aggregate_bed_day_error",
                "aggregate_bed_day_error_pct",
                "absolute_bed_day_error_pct",
                "mean_bias"
            ]
        ]
        .copy()
        .sort_values(
            "absolute_bed_day_error_pct"
        )
        .reset_index(drop=True)
    )

    test_resource_bias_summary[
        "bias_direction"
    ] = np.select(
        [
            test_resource_bias_summary[
                "aggregate_bed_day_error"
            ] < -1e-8,

            test_resource_bias_summary[
                "aggregate_bed_day_error"
            ] > 1e-8
        ],

        [
            "underestimation",
            "overestimation"
        ],

        default="approximately_unbiased"
    )

    display(
        test_resource_bias_summary.round(4)
    )

    print(
        "Actual test cohort bed-days:",
        y_test.sum()
    )

    print("RESOURCE BIAS ANALYSIS COMPLETE")

    # Notebook cell 26
    artifact_post_evaluation_records = []

    for path in [
        BASELINE_MODEL_PATH,
        ADVANCED_MODEL_PATH
    ]:

        current_hash = calculate_sha256(
            path
        )

        original_hash = (
            ORIGINAL_ARTIFACT_HASHES[
                path.name
            ]
        )

        assert current_hash == original_hash

        artifact_post_evaluation_records.append({
            "artifact": path.name,

            "original_sha256": original_hash,

            "post_evaluation_sha256":
                current_hash,

            "artifact_unchanged": True
        })

    artifact_post_evaluation_summary = pd.DataFrame(
        artifact_post_evaluation_records
    )

    display(
        artifact_post_evaluation_summary
    )

    print("=" * 65)
    print("HELD-OUT TEST EVALUATION COMPLETE")
    print("=" * 65)
    print("Models evaluated: 11/11")
    print("Test samples: 2442")
    print("Test predictions: 26862")
    print("Frozen candidate roles: 4/4")
    print("Original artifacts unchanged: 2/2")
    print("Hyperparameter tuning: False")
    print("Model refitting: False")
    print("Candidate reselection: False")
    print("=" * 65)

    # Notebook cell 27
    residual_records = []

    actual_test = y_test.to_numpy(dtype=float)

    for name in ALL_MODEL_NAMES:

        predicted = test_predictions[name]

        errors = predicted - actual_test

        absolute_errors = np.abs(errors)

        residual_records.append({
            "model": name,
            "samples": len(errors),
            "mean_residual": errors.mean(),
            "median_residual": np.median(errors),
            "residual_std": errors.std(ddof=1),
            "p90_absolute_error":
                np.quantile(absolute_errors, 0.90),
            "p95_absolute_error":
                np.quantile(absolute_errors, 0.95),
            "maximum_absolute_error":
                absolute_errors.max(),
            "underprediction_pct":
                (errors < -1e-8).mean() * 100,
            "overprediction_pct":
                (errors > 1e-8).mean() * 100,
            "underprediction_above_5_days_pct":
                (errors < -5).mean() * 100,
            "overprediction_above_5_days_pct":
                (errors > 5).mean() * 100
        })

    test_residual_summary = pd.DataFrame(
        residual_records
    )

    assert len(test_residual_summary) == 11

    display(
        test_residual_summary.round(4)
    )

    print("TEST RESIDUAL ANALYSIS COMPLETE")

    # Notebook cell 28
    admission_subgroup_records = []

    for admission_type in ["E", "O"]:

        mask = (
            test_df["admission_type"]
            .eq(admission_type)
            .to_numpy()
        )

        assert mask.sum() > 0

        for name in ALL_MODEL_NAMES:

            metrics = evaluate_los(
                name,
                actual_test[mask],
                test_predictions[name][mask]
            )

            metrics["admission_type"] = admission_type

            metrics["admission_category"] = (
                "Emergency"
                if admission_type == "E"
                else "OPD"
            )

            admission_subgroup_records.append(
                metrics
            )

    test_admission_subgroups = pd.DataFrame(
        admission_subgroup_records
    )

    assert len(test_admission_subgroups) == 22

    assert (
        test_admission_subgroups
        .groupby("model")["samples"]
        .sum()
        .eq(len(test_df))
        .all()
    )

    display(
        test_admission_subgroups[
            [
                "model",
                "admission_category",
                "samples",
                "mae",
                "rmse",
                "mean_bias",
                "aggregate_bed_day_error_pct"
            ]
        ].round(4)
    )

    print("ADMISSION SUBGROUP ANALYSIS COMPLETE")

    # Notebook cell 29
    duration_groups = {
        "1-3 days":
            (actual_test >= 1)
            & (actual_test <= 3),

        "4-7 days":
            (actual_test >= 4)
            & (actual_test <= 7),

        "8-14 days":
            (actual_test >= 8)
            & (actual_test <= 14),

        "Above 14 days":
            actual_test > 14
    }

    duration_subgroup_records = []

    for group, mask in duration_groups.items():

        assert mask.sum() > 0

        for name in ALL_MODEL_NAMES:

            metrics = evaluate_los(
                name,
                actual_test[mask],
                test_predictions[name][mask]
            )

            metrics["los_group"] = group

            duration_subgroup_records.append(
                metrics
            )

    test_duration_subgroups = pd.DataFrame(
        duration_subgroup_records
    )

    assert len(test_duration_subgroups) == 44

    assert (
        test_duration_subgroups
        .groupby("model")["samples"]
        .sum()
        .eq(len(test_df))
        .all()
    )

    display(
        test_duration_subgroups[
            [
                "model",
                "los_group",
                "samples",
                "actual_mean_los",
                "predicted_mean_los",
                "mae",
                "mean_bias"
            ]
        ].round(4)
    )

    print("LOS DURATION SUBGROUP ANALYSIS COMPLETE")

    # Notebook cell 30
    prolonged_mask = actual_test > 14

    assert prolonged_mask.sum() == 126

    prolonged_stay_summary = (
        test_duration_subgroups.loc[
            test_duration_subgroups["los_group"]
            == "Above 14 days"
        ]
        .copy()
        .sort_values("mae")
        .reset_index(drop=True)
    )

    prolonged_stay_summary[
        "mean_los_underestimation_pct"
    ] = (
        (
            prolonged_stay_summary["actual_mean_los"]
            - prolonged_stay_summary["predicted_mean_los"]
        )
        / prolonged_stay_summary["actual_mean_los"]
        * 100
    )

    assert len(prolonged_stay_summary) == 11

    display(
        prolonged_stay_summary[
            [
                "model",
                "samples",
                "actual_mean_los",
                "predicted_mean_los",
                "mae",
                "mean_bias",
                "mean_los_underestimation_pct"
            ]
        ].round(4)
    )

    print("Prolonged test stays:", prolonged_mask.sum())

    print(
        "Actual prolonged mean LOS:",
        actual_test[prolonged_mask].mean()
    )

    print("PROLONGED STAY ANALYSIS COMPLETE")

    # Notebook cell 32
    training_patient_ids = set(
        train_df["patient_id"]
    )

    seen_patient_mask = (
        test_df["patient_id"]
        .isin(training_patient_ids)
        .to_numpy()
    )

    assert seen_patient_mask.sum() == 257 or (
        test_df.loc[
            seen_patient_mask,
            "patient_id"
        ].nunique() == 257
    )

    patient_groups = {
        "seen_in_training": seen_patient_mask,
        "unseen_in_training": ~seen_patient_mask
    }

    patient_subgroup_records = []

    for group, mask in patient_groups.items():

        assert mask.sum() > 0

        for name in ALL_MODEL_NAMES:

            metrics = evaluate_los(
                name,
                actual_test[mask],
                test_predictions[name][mask]
            )

            metrics["patient_group"] = group

            metrics["unique_patient_ids"] = (
                test_df.loc[
                    mask,
                    "patient_id"
                ].nunique()
            )

            patient_subgroup_records.append(
                metrics
            )

    test_patient_subgroups = pd.DataFrame(
        patient_subgroup_records
    )

    assert len(test_patient_subgroups) == 22

    assert (
        test_patient_subgroups
        .groupby("model")["samples"]
        .sum()
        .eq(len(test_df))
        .all()
    )

    display(
        test_patient_subgroups[
            [
                "model",
                "patient_group",
                "samples",
                "unique_patient_ids",
                "mae",
                "rmse",
                "mean_bias"
            ]
        ].round(4)
    )

    print("PATIENT OVERLAP ANALYSIS COMPLETE")

    # Notebook cell 33
    test_prediction_intervals = {}

    interval_evaluation_records = []

    for name in ALL_MODEL_NAMES:

        predicted = test_predictions[name]

        radius = interval_calibration[name]

        lower = np.maximum(
            predicted - radius,
            1.0
        )

        upper = predicted + radius

        covered = (
            (actual_test >= lower)
            & (actual_test <= upper)
        )

        width = upper - lower

        assert (lower >= 1).all()

        assert (upper >= lower).all()

        assert np.isfinite(width).all()

        test_prediction_intervals[name] = {
            "lower": lower,
            "upper": upper,
            "covered": covered
        }

        interval_evaluation_records.append({
            "model": name,
            "samples": len(actual_test),
            "nominal_coverage_pct":
                NOMINAL_COVERAGE * 100,
            "empirical_coverage_pct":
                covered.mean() * 100,
            "coverage_gap_percentage_points":
                (
                    covered.mean()
                    - NOMINAL_COVERAGE
                ) * 100,
            "mean_interval_width_days":
                width.mean(),
            "median_interval_width_days":
                np.median(width),
            "below_lower_bound_pct":
                (actual_test < lower).mean() * 100,
            "above_upper_bound_pct":
                (actual_test > upper).mean() * 100,
            "calibration_radius_days": radius
        })

    test_interval_summary = pd.DataFrame(
        interval_evaluation_records
    )

    assert len(test_interval_summary) == 11

    display(
        test_interval_summary.round(4)
    )

    print("TEST PREDICTION INTERVAL EVALUATION COMPLETE")

    # Notebook cell 34
    interval_subgroup_records = []

    for group, mask in duration_groups.items():

        for name in ALL_MODEL_NAMES:

            intervals = test_prediction_intervals[name]

            lower = intervals["lower"][mask]

            upper = intervals["upper"][mask]

            covered = intervals["covered"][mask]

            interval_subgroup_records.append({
                "model": name,
                "los_group": group,
                "samples": int(mask.sum()),
                "empirical_coverage_pct":
                    covered.mean() * 100,
                "mean_interval_width_days":
                    (upper - lower).mean(),
                "above_upper_bound_pct":
                    (
                        actual_test[mask] > upper
                    ).mean() * 100
            })

    test_interval_subgroups = pd.DataFrame(
        interval_subgroup_records
    )

    assert len(test_interval_subgroups) == 44

    display(
        test_interval_subgroups.round(4)
    )

    print("INTERVAL SUBGROUP COVERAGE COMPLETE")


    # Notebook cell 37
    diagnostic_tables = {
        "residual_analysis":
            (test_residual_summary, 11),

        "admission_subgroups":
            (test_admission_subgroups, 22),

        "duration_subgroups":
            (test_duration_subgroups, 44),

        "prolonged_stay_analysis":
            (prolonged_stay_summary, 11),

        "patient_subgroups":
            (test_patient_subgroups, 22),

        "interval_evaluation":
            (test_interval_summary, 11),

        "interval_subgroups":
            (test_interval_subgroups, 44)
    }

    diagnostic_validation_records = []

    for name, (table, expected_rows) in (
        diagnostic_tables.items()
    ):

        assert len(table) == expected_rows

        assert set(table["model"]) == set(
            ALL_MODEL_NAMES
        )

        diagnostic_validation_records.append({
            "analysis": name,
            "expected_rows": expected_rows,
            "actual_rows": len(table),
            "models_verified":
                table["model"].nunique(),
            "validation_passed": True
        })

        print(
            f"PASS | {name} | "
            f"Rows: {len(table)}"
        )

    diagnostic_validation_summary = pd.DataFrame(
        diagnostic_validation_records
    )

    display(
        diagnostic_validation_summary
    )

    print("=" * 65)
    print("FINAL DIAGNOSTIC ANALYSIS COMPLETE")
    print("Diagnostic tables verified: 7/7")
    print("Total diagnostic records: 165")
    print("Frozen model roles unchanged")
    print("Test-based calibration: False")
    print("=" * 65)

    # Notebook cell 38
    FINAL_MODEL_ROLES = FROZEN_CANDIDATES.copy()

    assert FINAL_MODEL_ROLES == {
        "individual_los": "catboost_mae",
        "large_error_control": "random_forest",
        "aggregate_bed_day_bias": "global_mean",
        "simple_reference": "admission_type_median"
    }

    final_decision_records = []

    role_descriptions = {
        "individual_los":
            "Experimental individual LOS estimation",

        "large_error_control":
            "Mean-oriented LOS estimation",

        "aggregate_bed_day_bias":
            "Aggregate cohort bed-day estimation",

        "simple_reference":
            "Statistical comparison baseline"
    }

    for role, name in FINAL_MODEL_ROLES.items():

        test_row = test_comparison.loc[
            test_comparison["model"] == name
        ].iloc[0]

        interval_row = test_interval_summary.loc[
            test_interval_summary["model"] == name
        ].iloc[0]

        prolonged_row = prolonged_stay_summary.loc[
            prolonged_stay_summary["model"] == name
        ].iloc[0]

        final_decision_records.append({
            "role": role,
            "model": name,
            "intended_use": role_descriptions[role],
            "selection_partition": "validation",
            "test_mae": float(test_row["mae"]),
            "test_rmse": float(test_row["rmse"]),
            "test_r2": float(test_row["r2"]),
            "test_bed_day_error_pct": float(
                test_row["aggregate_bed_day_error_pct"]
            ),
            "test_interval_coverage_pct": float(
                interval_row["empirical_coverage_pct"]
            ),
            "prolonged_stay_mae": float(
                prolonged_row["mae"]
            ),
            "clinical_deployment_approved": False,
            "candidate_reselected": False
        })

    final_model_decision = pd.DataFrame(
        final_decision_records
    )

    assert len(final_model_decision) == 4

    display(final_model_decision.round(4))

    print("FINAL MODEL ROLES CONFIRMED")

    # Notebook cell 39
    RAW_INPUT_FIELDS = [
        "age",
        "gender",
        "residence",
        "admission_type",
        "admission_date"
    ]

    age_min = float(train_df["age"].min())
    age_max = float(train_df["age"].max())

    INPUT_CONTRACT = {
        "age": {
            "type": "number",
            "minimum": age_min,
            "maximum": age_max
        },

        "gender": {
            "type": "category",
            "allowed_values": sorted(
                train_df["gender"].unique().tolist()
            )
        },

        "residence": {
            "type": "category",
            "allowed_values": sorted(
                train_df["residence"].unique().tolist()
            )
        },

        "admission_type": {
            "type": "category",
            "allowed_values": sorted(
                train_df["admission_type"].unique().tolist()
            )
        },

        "admission_date": {
            "type": "date",
            "format": "YYYY-MM-DD"
        }
    }

    print(
        json.dumps(
            INPUT_CONTRACT,
            indent=2
        )
    )

    print("INFERENCE INPUT CONTRACT READY")

    # Notebook cell 40
    from datetime import date
    import re


    def prepare_los_input(
        age,
        gender,
        residence,
        admission_type,
        admission_date
    ):

        if isinstance(age, (bool, np.bool_)):
            raise ValueError("Age must be numeric")

        try:
            age = float(age)

        except (TypeError, ValueError):
            raise ValueError("Age must be numeric")

        if not np.isfinite(age):
            raise ValueError("Age must be finite")

        if not age_min <= age <= age_max:
            raise ValueError(
                f"Age must be between "
                f"{age_min} and {age_max}"
            )

        categorical_inputs = {
            "gender": gender,
            "residence": residence,
            "admission_type": admission_type
        }

        for field, value in categorical_inputs.items():

            value = str(value).strip().upper()

            allowed = INPUT_CONTRACT[field][
                "allowed_values"
            ]

            if value not in allowed:
                raise ValueError(
                    f"Invalid {field}. "
                    f"Allowed values: {allowed}"
                )

            categorical_inputs[field] = value

        if not isinstance(admission_date, str):
            raise ValueError(
                "Admission date must be YYYY-MM-DD"
            )

        if not re.fullmatch(
            r"\d{4}-\d{2}-\d{2}",
            admission_date
        ):
            raise ValueError(
                "Admission date must be YYYY-MM-DD"
            )

        try:
            parsed_date = date.fromisoformat(
                admission_date
            )

        except ValueError:
            raise ValueError("Invalid admission date")

        weekday = parsed_date.weekday()

        prepared = pd.DataFrame([{
            "age": age,

            "gender":
                categorical_inputs["gender"],

            "residence":
                categorical_inputs["residence"],

            "admission_type":
                categorical_inputs["admission_type"],

            "admission_weekday": weekday,

            "admission_month": parsed_date.month,

            "admission_is_weekend":
                int(weekday >= 5)
        }])

        return prepared[FEATURES]


    example_input = prepare_los_input(
        age=65,
        gender="M",
        residence="U",
        admission_type="E",
        admission_date="2019-03-18"
    )

    display(example_input)

    assert example_input.columns.tolist() == FEATURES

    print("INPUT PREPARATION FUNCTION READY")

    # Notebook cell 41
    MODEL_WARNINGS = [
        "Experimental model for research and "
        "hospital planning demonstrations only.",

        "Not validated for clinical discharge decisions.",

        "Prolonged hospital stays are substantially "
        "underestimated.",

        "All evaluated prediction intervals missed "
        "every prolonged stay in the test cohort.",

        "Prediction interval coverage is empirical "
        "and is not guaranteed for individual patients.",

        "Historical single-centre cardiac hospital data; "
        "external and prospective validation required."
    ]


    def predict_patient_los(
        age,
        gender,
        residence,
        admission_type,
        admission_date,
        role="individual_los"
    ):

        if role not in FINAL_MODEL_ROLES:
            raise ValueError(
                f"Unsupported model role: {role}"
            )

        if role == "aggregate_bed_day_bias":
            raise ValueError(
                "Aggregate model is not intended "
                "for individual patient predictions"
            )

        X = prepare_los_input(
            age=age,
            gender=gender,
            residence=residence,
            admission_type=admission_type,
            admission_date=admission_date
        )

        model_name = FINAL_MODEL_ROLES[role]

        prediction = float(
            predict_los(model_name, X)[0]
        )

        radius = interval_calibration[model_name]

        lower = max(
            1.0,
            prediction - radius
        )

        upper = prediction + radius

        observed_coverage = float(
            test_interval_summary.loc[
                test_interval_summary["model"]
                == model_name,
                "empirical_coverage_pct"
            ].iloc[0]
        )

        return {
            "model": model_name,
            "role": role,

            "predicted_los_days":
                prediction,

            "prediction_interval": {
                "lower_days": lower,
                "upper_days": upper,
                "nominal_coverage_pct": 90.0,
                "historical_test_coverage_pct":
                    observed_coverage,
                "guaranteed_coverage": False
            },

            "clinical_use_approved": False,

            "warnings": MODEL_WARNINGS.copy()
        }


    example_prediction = predict_patient_los(
        age=65,
        gender="M",
        residence="U",
        admission_type="E",
        admission_date="2019-03-18"
    )

    print(
        json.dumps(
            example_prediction,
            indent=2
        )
    )

    # Notebook cell 42
    def estimate_cohort_bed_days(
        admission_count
    ):

        if (
            isinstance(admission_count, (bool, np.bool_))
            or not isinstance(
                admission_count,
                (int, np.integer)
            )
        ):
            raise ValueError(
                "Admission count must be an integer"
            )

        if admission_count < 0:
            raise ValueError(
                "Admission count cannot be negative"
            )

        model_name = FINAL_MODEL_ROLES[
            "aggregate_bed_day_bias"
        ]

        training_mean_los = float(
            predict_los(
                model_name,
                X_train.iloc[:1]
            )[0]
        )

        estimated_bed_days = (
            admission_count
            * training_mean_los
        )

        return {
            "model": model_name,

            "admission_count":
                int(admission_count),

            "estimated_mean_los_days":
                training_mean_los,

            "estimated_total_bed_days":
                float(estimated_bed_days),

            "daily_occupancy_forecast": False,

            "warning":
                "Estimated total LOS across an "
                "admission cohort, not simultaneous "
                "bed occupancy or required capacity."
        }


    for count in [0, 20, 100, 500]:

        print(
            json.dumps(
                estimate_cohort_bed_days(count),
                indent=2
            )
        )

    # Notebook cell 43
    valid_input = {
        "age": 65,
        "gender": "M",
        "residence": "U",
        "admission_type": "E",
        "admission_date": "2019-03-18"
    }

    invalid_cases = [
        ("negative_age", {"age": -5}),
        ("excessive_age", {"age": 200}),
        ("missing_age", {"age": None}),
        ("nan_age", {"age": np.nan}),
        ("infinite_age", {"age": np.inf}),
        ("boolean_age", {"age": True}),
        ("invalid_gender", {"gender": "X"}),
        ("invalid_residence", {"residence": "X"}),
        ("invalid_admission_type", {
            "admission_type": "X"
        }),
        ("invalid_date", {
            "admission_date": "2019-02-30"
        }),
        ("invalid_date_format", {
            "admission_date": "18/03/2019"
        })
    ]

    inference_test_records = []

    for name, changes in invalid_cases:

        payload = valid_input.copy()

        payload.update(changes)

        try:

            prepare_los_input(**payload)

        except ValueError:

            passed = True

        else:

            passed = False

        assert passed, f"Failed: {name}"

        inference_test_records.append({
            "test": name,
            "expected": "rejected",
            "validation_passed": passed
        })

        print("PASS |", name)


    for role in [
        "individual_los",
        "large_error_control",
        "simple_reference"
    ]:

        result = predict_patient_los(
            **valid_input,
            role=role
        )

        assert result["predicted_los_days"] >= 1

        interval = result["prediction_interval"]

        assert (
            interval["lower_days"]
            <= result["predicted_los_days"]
            <= interval["upper_days"]
        )

        json.dumps(result, allow_nan=False)

        inference_test_records.append({
            "test": f"valid_{role}",
            "expected": "accepted",
            "validation_passed": True
        })

        print("PASS |", role)


    for count in [-1, 2.5, True]:

        try:

            estimate_cohort_bed_days(count)

        except ValueError:

            passed = True

        else:

            passed = False

        assert passed

        inference_test_records.append({
            "test": f"invalid_cohort_count_{count}",
            "expected": "rejected",
            "validation_passed": True
        })


    assert (
        estimate_cohort_bed_days(0)
        ["estimated_total_bed_days"]
        == 0
    )

    try:

        predict_patient_los(
            **valid_input,
            role="aggregate_bed_day_bias"
        )

    except ValueError:

        passed = True

    else:

        passed = False

    assert passed

    inference_test_records.append({
        "test": "aggregate_role_individual_request",
        "expected": "rejected",
        "validation_passed": True
    })

    inference_validation_summary = pd.DataFrame(
        inference_test_records
    )

    assert len(inference_validation_summary) == 18

    display(inference_validation_summary)

    print("ALL 18 INFERENCE TESTS PASSED")

    # Notebook cell 44
    final_configuration = {
        "module": "hdhi_clinical_los",

        "artifact_version": "1.0.0",

        "deployment_status":
            "research_prototype",

        "dataset":
            "HDHI Hospital Admissions 2017-2019",

        "target": TARGET,

        "target_definition":
            "Inclusive calendar length of stay",

        "features": FEATURES,

        "raw_input_fields": RAW_INPUT_FIELDS,

        "input_contract": INPUT_CONTRACT,

        "model_roles": FINAL_MODEL_ROLES,

        "training_samples": len(train_df),

        "validation_samples": len(validation_df),

        "test_samples": len(test_df),

        "training_cutoff":
            str(TRAIN_END.date()),

        "validation_cutoff":
            str(VALIDATION_END.date()),

        "test_start":
            str(TEST_START.date()),

        "test_end":
            str(TEST_END.date()),

        "test_evaluated": True,

        "model_retrained": False,

        "test_based_model_selection": False,

        "minimum_prediction_days": 1.0,

        "prediction_rounding": False,

        "interval_method":
            "Validation residual quantile",

        "nominal_interval_coverage": 0.90,

        "guaranteed_interval_coverage": False,

        "interval_calibration": {
            name: float(radius)

            for name, radius in
            interval_calibration.items()
        },

        "frozen_model_results":
            final_model_decision.to_dict(
                orient="records"
            ),

        "clinical_use_approved": False,

        "warnings": MODEL_WARNINGS,

        "source_artifact_hashes":
            ORIGINAL_ARTIFACT_HASHES,

        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "catboost": catboost.__version__,
            "joblib": joblib.__version__
        }
    }

    print(
        json.dumps(
            final_configuration,
            indent=2,
            allow_nan=False
        )
    )

    print("FINAL CONFIGURATION READY")

    # Notebook cell 45
    selected_model_names = set(
        FINAL_MODEL_ROLES.values()
    )

    selected_baseline_models = {
        name: model

        for name, model in
        baseline_models.items()

        if name in selected_model_names
    }

    selected_advanced_models = {
        name: entry

        for name, entry in
        advanced_models.items()

        if name in selected_model_names
    }

    assert len(selected_baseline_models) == 2

    assert len(selected_advanced_models) == 2

    final_artifact = {
        "artifact_version": "1.0.0",

        "features": FEATURES.copy(),

        "target": TARGET,

        "categorical_features":
            CATEGORICAL_FEATURES.copy(),

        "model_roles":
            FINAL_MODEL_ROLES.copy(),

        "baseline_models":
            selected_baseline_models,

        "advanced_models":
            selected_advanced_models,

        "tree_preprocessor":
            advanced_artifact["tree_preprocessor"],

        "interval_calibration": {
            name: interval_calibration[name]

            for name in selected_model_names
        },

        "configuration":
            final_configuration
    }

    FINAL_MODEL_PATH = (
        MODEL_DIR
        / "hdhi_los_final.joblib"
    )

    joblib.dump(
        final_artifact,
        FINAL_MODEL_PATH,
        compress=3
    )

    assert FINAL_MODEL_PATH.is_file()

    print("Final model artifact:", FINAL_MODEL_PATH)

    print(
        "Artifact size (MB):",
        round(
            FINAL_MODEL_PATH.stat().st_size
            / (1024 ** 2),
            4
        )
    )

    print("Packaged model count:", 4)

    print("FINAL MODEL ARTIFACT SAVED")

    # Notebook cell 46
    loaded_final_artifact = joblib.load(
        FINAL_MODEL_PATH
    )

    assert (
        loaded_final_artifact["features"]
        == FEATURES
    )

    assert (
        loaded_final_artifact["model_roles"]
        == FINAL_MODEL_ROLES
    )


    def predict_from_final_artifact(
        artifact,
        name,
        X
    ):

        X = X[artifact["features"]].copy()

        if name in artifact["baseline_models"]:

            model = artifact[
                "baseline_models"
            ][name]

            if name == "global_mean":

                predictions = model.predict(
                    X[["age"]]
                )

            elif name == "admission_type_median":

                predictions = (
                    X["admission_type"]
                    .map(model["group_medians"])
                    .fillna(
                        model["fallback_prediction"]
                    )
                    .to_numpy(dtype=float)
                )

            else:
                raise ValueError("Unknown baseline")

        elif name in artifact["advanced_models"]:

            entry = artifact[
                "advanced_models"
            ][name]

            if entry["input_type"] == "encoded":

                prepared = artifact[
                    "tree_preprocessor"
                ].transform(X)

            elif entry["input_type"] == "catboost":

                prepared = X.copy()

                for feature in artifact[
                    "categorical_features"
                ]:

                    prepared[feature] = (
                        prepared[feature].astype(str)
                    )

                prepared["age"] = (
                    prepared["age"].astype(float)
                )

            else:

                raise ValueError(
                    "Unknown input type"
                )

            predictions = entry[
                "model"
            ].predict(prepared)

        else:

            raise ValueError(
                f"Unknown model: {name}"
            )

        return constrain_predictions(
            predictions
        )


    final_artifact_records = []

    for role, name in FINAL_MODEL_ROLES.items():

        for partition, X, reference in [
            (
                "validation",
                X_validation,
                validation_predictions[name]
            ),
            (
                "test",
                X_test,
                test_predictions[name]
            )
        ]:

            restored_predictions = (
                predict_from_final_artifact(
                    loaded_final_artifact,
                    name,
                    X
                )
            )

            np.testing.assert_allclose(
                restored_predictions,
                reference,
                rtol=1e-10,
                atol=1e-10
            )

            maximum_difference = float(
                np.max(
                    np.abs(
                        restored_predictions
                        - reference
                    )
                )
            )

            final_artifact_records.append({
                "role": role,
                "model": name,
                "partition": partition,
                "predictions": len(X),
                "maximum_absolute_difference":
                    maximum_difference,
                "verification_passed": True
            })

            print(
                f"PASS | {name} | "
                f"{partition} | "
                f"{len(X)} predictions"
            )

    final_artifact_verification = pd.DataFrame(
        final_artifact_records
    )

    assert len(final_artifact_verification) == 8

    assert (
        final_artifact_verification[
            "predictions"
        ].sum()
        == 17896
    )

    display(final_artifact_verification)

    print("=" * 65)
    print("FINAL ARTIFACT VERIFICATION COMPLETE")
    print("Models verified: 4/4")
    print("Partition checks: 8/8")
    print("Predictions verified: 17896")
    print("=" * 65)

    # Notebook cell 47
    day7_summary = pd.DataFrame([
        ("training_samples", len(train_df)),
        ("validation_samples", len(validation_df)),
        ("test_samples", len(test_df)),
        ("evaluated_models", len(ALL_MODEL_NAMES)),
        ("frozen_model_roles", len(FINAL_MODEL_ROLES)),
        ("test_predictions", 26862),
        ("prolonged_test_stays", int(prolonged_mask.sum())),
        ("prolonged_actual_mean_los",
         float(actual_test[prolonged_mask].mean())),
        ("individual_model",
         FINAL_MODEL_ROLES["individual_los"]),
        ("individual_model_test_mae",
         float(test_comparison.loc[
             test_comparison["model"] == "catboost_mae",
             "mae"
         ].iloc[0])),
        ("individual_model_interval_coverage_pct",
         float(test_interval_summary.loc[
             test_interval_summary["model"] == "catboost_mae",
             "empirical_coverage_pct"
         ].iloc[0])),
        ("prolonged_interval_coverage_pct",
         float(test_interval_subgroups.loc[
             (
                 test_interval_subgroups["model"]
                 == "catboost_mae"
             ) & (
                 test_interval_subgroups["los_group"]
                 == "Above 14 days"
             ),
             "empirical_coverage_pct"
         ].iloc[0])),
        ("aggregate_model",
         FINAL_MODEL_ROLES["aggregate_bed_day_bias"]),
        ("inference_tests_passed",
         len(inference_validation_summary)),
        ("final_artifact_predictions_verified",
         int(final_artifact_verification[
             "predictions"
         ].sum())),
        ("model_retraining", False),
        ("test_based_model_selection", False),
        ("clinical_use_approved", False)
    ], columns=["metric", "value"])

    display(day7_summary)

    print("DAY 7 SUMMARY GENERATED")

    # Notebook cell 48
    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    final_reports = {
        "day7_summary.csv":
            day7_summary,

        "hdhi_los_final_partition_summary.csv":
            partition_summary,

        "hdhi_los_final_matrix_validation.csv":
            evaluation_matrix_summary,

        "hdhi_los_final_validation_reproduction.csv":
            validation_reproduction_summary,

        "hdhi_los_final_validation_metrics.csv":
            validation_metrics,

        "hdhi_los_final_interval_calibration.csv":
            interval_calibration_summary,

        "hdhi_los_final_test_prediction_validation.csv":
            test_prediction_validation,

        "hdhi_los_final_test_comparison.csv":
            test_comparison,

        "hdhi_los_final_generalization_summary.csv":
            validation_test_comparison,

        "hdhi_los_final_candidate_test_summary.csv":
            candidate_test_summary,

        "hdhi_los_final_test_improvement.csv":
            test_improvement_summary,

        "hdhi_los_final_distribution_summary.csv":
            los_distribution_summary,

        "hdhi_los_final_resource_bias.csv":
            test_resource_bias_summary,

        "hdhi_los_final_source_artifact_integrity.csv":
            artifact_post_evaluation_summary,

        "hdhi_los_final_residual_summary.csv":
            test_residual_summary,

        "hdhi_los_final_admission_subgroups.csv":
            test_admission_subgroups,

        "hdhi_los_final_duration_subgroups.csv":
            test_duration_subgroups,

        "hdhi_los_final_prolonged_stays.csv":
            prolonged_stay_summary,

        "hdhi_los_final_patient_subgroups.csv":
            test_patient_subgroups,

        "hdhi_los_final_interval_summary.csv":
            test_interval_summary,

        "hdhi_los_final_interval_subgroups.csv":
            test_interval_subgroups,

        "hdhi_los_final_diagnostic_validation.csv":
            diagnostic_validation_summary,

        "hdhi_los_final_model_decision.csv":
            final_model_decision,

        "hdhi_los_final_inference_validation.csv":
            inference_validation_summary,

        "hdhi_los_final_artifact_verification.csv":
            final_artifact_verification
    }

    assert len(final_reports) == 25

    for filename, table in final_reports.items():

        assert not table.empty

        table.to_csv(
            REPORT_DIR / filename,
            index=False,
            date_format="%Y-%m-%d"
        )

        print(
            f"SAVED | {filename} | "
            f"{len(table)} rows"
        )

    FINAL_CONFIG_PATH = (
        REPORT_DIR
        / "hdhi_los_final_configuration.json"
    )

    FINAL_CONFIG_PATH.write_text(
        json.dumps(
            final_configuration,
            indent=2,
            allow_nan=False
        ) + "\n"
    )

    print("=" * 65)
    print("CSV reports exported: 25")
    print("JSON configurations exported: 1")
    print("TOTAL RESEARCH FILES: 26")
    print("=" * 65)

    # Notebook cell 49
    report_export_records = []

    for filename, original in final_reports.items():

        path = REPORT_DIR / filename

        assert path.is_file()

        reloaded = pd.read_csv(
            path,
            float_precision="round_trip"
        )

        assert reloaded.shape == original.shape

        assert (
            reloaded.columns.tolist()
            == original.columns.tolist()
        )

        assert "patient_id" not in reloaded.columns

        report_export_records.append({
            "filename": filename,
            "rows": len(reloaded),
            "columns": len(reloaded.columns),
            "shape_verified": True,
            "column_names_verified": True,
            "patient_id_column_absent": True
        })

        print("PASS |", filename)


    reloaded_configuration = json.loads(
        FINAL_CONFIG_PATH.read_text()
    )

    assert (
        reloaded_configuration
        == final_configuration
    )

    report_export_verification = pd.DataFrame(
        report_export_records
    )

    assert len(report_export_verification) == 25

    report_export_verification.to_csv(
        REPORT_DIR
        / "hdhi_los_final_export_verification.csv",
        index=False
    )

    print("=" * 65)
    print("CSV report exports verified: 25/25")
    print("JSON configuration verified: 1/1")
    print("Additional export verification report: 1")
    print("Total Day 7 research files: 27")
    print("=" * 65)

    # Notebook cell 50
    assert len(test_comparison) == 11

    assert len(final_model_decision) == 4

    assert len(test_interval_summary) == 11

    assert len(inference_validation_summary) == 18

    assert len(final_artifact_verification) == 8

    assert len(report_export_verification) == 25

    assert FINAL_MODEL_PATH.is_file()

    assert FINAL_CONFIG_PATH.is_file()

    for path in [
        BASELINE_MODEL_PATH,
        ADVANCED_MODEL_PATH
    ]:

        assert (
            calculate_sha256(path)
            == ORIGINAL_ARTIFACT_HASHES[path.name]
        )

    assert final_configuration[
        "test_based_model_selection"
    ] is False

    assert final_configuration[
        "clinical_use_approved"
    ] is False

    print("=" * 70)
    print("DAY 7 FINAL LOS NOTEBOOK COMPLETE")
    print("=" * 70)
    print("Training samples: 9185")
    print("Validation samples: 2032")
    print("Held-out test samples: 2442")
    print("Models evaluated: 11")
    print("Frozen model roles: 4")
    print("Test predictions: 26862")
    print("Diagnostic records: 165")
    print("Inference tests: 18")
    print("Final artifact predictions verified: 17896")
    print("Research files exported: 27")
    print("Original model artifacts unchanged: True")
    print("Test-based model selection: False")
    print("Clinical deployment approved: False")
    print("=" * 70)

    return day7_summary

def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=root / "data/processed/hdhi")
    parser.add_argument("--source-report-dir", type=Path, default=root / "reports/hdhi")
    parser.add_argument("--source-model-dir", type=Path, default=root / "models/hdhi/los")
    parser.add_argument("--report-dir", type=Path, default=root / "reports/hdhi")
    parser.add_argument("--model-dir", type=Path, default=root / "models/hdhi/los")
    args = parser.parse_args()
    run_evaluation(args.data_dir, args.source_report_dir, args.source_model_dir, args.report_dir, args.model_dir)

if __name__ == "__main__":
    main()
