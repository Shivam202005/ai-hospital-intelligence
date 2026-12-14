"""Reproduce Day 5 HDHI LOS baseline training from model-ready data."""
import argparse
# Standard libraries

from pathlib import Path
import sys
import json
import time

# Data processing

import pandas as pd
import numpy as np

# Visualization






# Model development

from sklearn.dummy import DummyRegressor

from sklearn.linear_model import (
    LinearRegression,
    Ridge
)

from sklearn.compose import ColumnTransformer

from sklearn.pipeline import Pipeline

from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)

from sklearn.impute import SimpleImputer

# Evaluation metrics

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score
)

# Model serialization

import joblib

# Reproducibility configuration

RANDOM_STATE = 42



def display(value):
    print(value.to_string() if hasattr(value, "to_string") else value)

def run_training(input_dir, registry_dir, report_dir, model_dir):
    PROCESSED_DIR = Path(input_dir)
    REGISTRY_DIR = Path(registry_dir)
    REPORT_DIR = Path(report_dir)
    MODEL_DIR = Path(model_dir)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    # Notebook cell 4
    los_df = pd.read_csv(
        PROCESSED_DIR / "hdhi_los_model_ready.csv",
        dtype={"patient_id": "string"},
        parse_dates=[
            "admission_date",
            "discharge_date"
        ]
    )

    feature_registry = pd.read_csv(
        REGISTRY_DIR / "hdhi_model_feature_registry.csv"
    )

    assert los_df.shape == (13881, 13)

    print("LOS dataset shape:", los_df.shape)

    print("\nDataset schema:")

    display(
        pd.DataFrame({
            "column": los_df.columns,
            "dtype": los_df.dtypes.astype(str).values,
            "missing_values": los_df.isna().sum().values
        })
    )

    print("\nPartition distribution:")

    display(
        los_df["partition"]
        .value_counts()
        .rename("total_stays")
        .reset_index()
    )

    print("Clinical LOS dataset loaded successfully.")

    # Notebook cell 5
    MODEL_FEATURES = feature_registry.loc[
        (
            feature_registry["model_dataset"]
            == "clinical_los"
        )
        & (
            feature_registry["role"]
            == "predictor"
        ),
        "feature"
    ].tolist()

    TARGET = "calendar_los_days"

    NUMERIC_FEATURES = [
        "age"
    ]

    CATEGORICAL_FEATURES = [
        "gender",
        "residence",
        "admission_type",
        "admission_weekday",
        "admission_month",
        "admission_is_weekend"
    ]

    FORBIDDEN_PREDICTORS = [
        "patient_id",
        "admission_date",
        "discharge_date",
        "calendar_los_days",
        "partition",
        "seen_in_training"
    ]

    assert len(MODEL_FEATURES) == 7

    assert set(MODEL_FEATURES) == set(
        NUMERIC_FEATURES + CATEGORICAL_FEATURES
    )

    assert not (
        set(MODEL_FEATURES)
        & set(FORBIDDEN_PREDICTORS)
    )

    assert los_df[MODEL_FEATURES].notna().all().all()

    assert los_df[TARGET].notna().all()

    assert (los_df[TARGET] > 0).all()

    print("Numerical features:", NUMERIC_FEATURES)

    print("\nCategorical features:",
          CATEGORICAL_FEATURES)

    print("\nTarget:", TARGET)

    print("\nALL FEATURE VALIDATION CHECKS PASSED.")

    # Notebook cell 6
    TRAIN_END = pd.Timestamp("2018-08-23")

    VALIDATION_START = pd.Timestamp("2018-08-24")

    VALIDATION_END = pd.Timestamp("2018-12-11")

    TEST_START = pd.Timestamp("2018-12-12")

    train_df = los_df.loc[
        los_df["partition"] == "train"
    ].copy()

    validation_df = los_df.loc[
        los_df["partition"] == "validation"
    ].copy()

    assert len(train_df) == 9185

    assert len(validation_df) == 2032

    assert (
        train_df["admission_date"] <= TRAIN_END
    ).all()

    assert (
        train_df["discharge_date"] <= TRAIN_END
    ).all()

    assert (
        validation_df["admission_date"]
        >= VALIDATION_START
    ).all()

    assert (
        validation_df["admission_date"]
        <= VALIDATION_END
    ).all()

    assert (
        validation_df["discharge_date"]
        <= VALIDATION_END
    ).all()

    X_train = train_df[MODEL_FEATURES].copy()

    y_train = train_df[TARGET].astype(float).copy()

    X_validation = (
        validation_df[MODEL_FEATURES].copy()
    )

    y_validation = (
        validation_df[TARGET].astype(float).copy()
    )

    assert X_train.shape == (9185, 7)

    assert X_validation.shape == (2032, 7)

    assert len(y_train) == len(X_train)

    assert len(y_validation) == len(X_validation)

    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)

    print("X_validation:", X_validation.shape)
    print("y_validation:", y_validation.shape)

    print("\nTraining mean LOS:", y_train.mean())

    print("Training median LOS:", y_train.median())

    print("\nTest partition reserved for Day 7.")

    print("ALL TEMPORAL PARTITION CHECKS PASSED.")

    # Notebook cell 7
    training_predictor_summary = pd.DataFrame({
        "feature": MODEL_FEATURES,

        "dtype": [
            str(X_train[column].dtype)
            for column in MODEL_FEATURES
        ],

        "missing_count": [
            X_train[column].isna().sum()
            for column in MODEL_FEATURES
        ],

        "unique_values": [
            X_train[column].nunique()
            for column in MODEL_FEATURES
        ]
    })

    display(training_predictor_summary)

    for column in CATEGORICAL_FEATURES:

        print(f"\nTraining categories: {column}")

        display(
            X_train[column]
            .value_counts(dropna=False)
            .rename("count")
        )

    print("\nTraining predictor inspection completed.")

    # Notebook cell 8
    def build_preprocessor():

        numeric_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            )
        ])

        categorical_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                )
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                )
            )
        ])

        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "numeric",
                    numeric_pipeline,
                    NUMERIC_FEATURES
                ),
                (
                    "categorical",
                    categorical_pipeline,
                    CATEGORICAL_FEATURES
                )
            ],
            remainder="drop"
        )

        return preprocessor


    print("Reusable preprocessing function defined.")

    # Notebook cell 9
    audit_preprocessor = build_preprocessor()

    X_train_transformed = (
        audit_preprocessor.fit_transform(X_train)
    )

    X_validation_transformed = (
        audit_preprocessor.transform(X_validation)
    )

    encoded_feature_names = (
        audit_preprocessor.get_feature_names_out()
    )

    assert X_train_transformed.shape[0] == 9185

    assert X_validation_transformed.shape[0] == 2032

    assert (
        X_train_transformed.shape[1]
        == X_validation_transformed.shape[1]
    )

    assert np.isfinite(
        X_train_transformed
    ).all()

    assert np.isfinite(
        X_validation_transformed
    ).all()

    preprocessing_summary = pd.DataFrame({
        "metric": [
            "raw_predictors",
            "encoded_predictors",
            "training_rows",
            "validation_rows",
            "missing_training_values",
            "missing_validation_values"
        ],

        "value": [
            len(MODEL_FEATURES),
            len(encoded_feature_names),
            len(X_train_transformed),
            len(X_validation_transformed),
            np.isnan(X_train_transformed).sum(),
            np.isnan(X_validation_transformed).sum()
        ]
    })

    display(preprocessing_summary)

    print("\nEncoded feature names:")

    for feature in encoded_feature_names:
        print(feature)

    print("\nPREPROCESSING VALIDATION PASSED.")

    # Notebook cell 10
    def evaluate_los_predictions(
        y_true,
        y_pred,
        model_name
    ):

        actual = np.asarray(
            y_true,
            dtype=float
        )

        predicted = np.asarray(
            y_pred,
            dtype=float
        )

        assert actual.shape == predicted.shape

        assert np.isfinite(predicted).all()

        assert (predicted >= 1).all()

        errors = predicted - actual

        absolute_errors = np.abs(errors)

        return {
            "model": model_name,

            "samples": len(actual),

            "mae": mean_absolute_error(
                actual,
                predicted
            ),

            "rmse": np.sqrt(
                mean_squared_error(
                    actual,
                    predicted
                )
            ),

            "r2": r2_score(
                actual,
                predicted
            ),

            "mean_bias": errors.mean(),

            "median_absolute_error":
                median_absolute_error(
                    actual,
                    predicted
                ),

            "within_1_day_pct": (
                absolute_errors <= 1
            ).mean() * 100,

            "within_2_days_pct": (
                absolute_errors <= 2
            ).mean() * 100,

            "actual_mean_los": actual.mean(),

            "predicted_mean_los": predicted.mean()
        }


    def enforce_valid_los(predictions):

        predictions = np.asarray(
            predictions,
            dtype=float
        )

        assert np.isfinite(predictions).all()

        return np.maximum(
            predictions,
            1.0
        )


    baseline_models = {}

    validation_predictions = {}

    training_predictions = {}

    validation_results = []

    training_results = []

    print("LOS evaluation functions initialized.")

    # Notebook cell 11
    def register_model(
        model_name,
        model,
        train_predictions,
        val_predictions
    ):

        train_predictions = enforce_valid_los(
            train_predictions
        )

        val_predictions = enforce_valid_los(
            val_predictions
        )

        baseline_models[model_name] = model

        training_predictions[model_name] = (
            train_predictions
        )

        validation_predictions[model_name] = (
            val_predictions
        )

        training_results.append(
            evaluate_los_predictions(
                y_train,
                train_predictions,
                model_name
            )
        )

        validation_results.append(
            evaluate_los_predictions(
                y_validation,
                val_predictions,
                model_name
            )
        )

        print(f"REGISTERED: {model_name}")


    print("Model registration function ready.")

    # Notebook cell 12
    mean_model = DummyRegressor(
        strategy="mean"
    )

    mean_model.fit(
        X_train[["age"]],
        y_train
    )

    register_model(
        "global_mean",
        mean_model,

        mean_model.predict(
            X_train[["age"]]
        ),

        mean_model.predict(
            X_validation[["age"]]
        )
    )

    print(
        "Global mean prediction:",
        float(mean_model.constant_.item())
    )

    display(
        pd.DataFrame(
            [validation_results[-1]]
        ).round(4)
    )

    # Notebook cell 13
    median_model = DummyRegressor(
        strategy="median"
    )

    median_model.fit(
        X_train[["age"]],
        y_train
    )

    register_model(
        "global_median",
        median_model,

        median_model.predict(
            X_train[["age"]]
        ),

        median_model.predict(
            X_validation[["age"]]
        )
    )

    print(
        "Global median prediction:",
        float(median_model.constant_.item())
    )

    display(
        pd.DataFrame(
            [validation_results[-1]]
        ).round(4)
    )

    # Notebook cell 14
    admission_type_medians = (
        train_df
        .groupby("admission_type")[TARGET]
        .median()
        .to_dict()
    )

    global_median_los = float(
        y_train.median()
    )

    admission_median_model = {
        "model_type": "admission_type_median",

        "group_medians":
            admission_type_medians,

        "fallback_prediction":
            global_median_los
    }


    def predict_admission_median(
        model,
        features
    ):

        return (
            features["admission_type"]
            .map(model["group_medians"])
            .fillna(
                model["fallback_prediction"]
            )
            .to_numpy(dtype=float)
        )


    register_model(
        "admission_type_median",

        admission_median_model,

        predict_admission_median(
            admission_median_model,
            X_train
        ),

        predict_admission_median(
            admission_median_model,
            X_validation
        )
    )

    print(
        "Admission-type medians:",
        admission_type_medians
    )

    print(
        "Fallback prediction:",
        global_median_los
    )

    display(
        pd.DataFrame(
            [validation_results[-1]]
        ).round(4)
    )

    # Notebook cell 15
    linear_model = Pipeline([
        (
            "preprocessor",
            build_preprocessor()
        ),
        (
            "regressor",
            LinearRegression()
        )
    ])

    linear_model.fit(
        X_train,
        y_train
    )

    register_model(
        "linear_regression",

        linear_model,

        linear_model.predict(X_train),

        linear_model.predict(X_validation)
    )

    display(
        pd.DataFrame(
            [validation_results[-1]]
        ).round(4)
    )

    print("Linear Regression training completed.")

    # Notebook cell 16
    RIDGE_ALPHAS = [
        0.01,
        0.1,
        1.0,
        10.0,
        100.0,
        1000.0
    ]

    ridge_candidates = {}

    ridge_tuning_records = []

    for alpha in RIDGE_ALPHAS:

        candidate = Pipeline([
            (
                "preprocessor",
                build_preprocessor()
            ),
            (
                "regressor",
                Ridge(alpha=alpha)
            )
        ])

        candidate.fit(
            X_train,
            y_train
        )

        predictions = enforce_valid_los(
            candidate.predict(X_validation)
        )

        metrics = evaluate_los_predictions(
            y_validation,
            predictions,
            f"ridge_alpha_{alpha}"
        )

        metrics["alpha"] = alpha

        ridge_candidates[alpha] = candidate

        ridge_tuning_records.append(metrics)

    ridge_tuning_summary = (
        pd.DataFrame(ridge_tuning_records)
        .sort_values(
            ["mae", "rmse", "alpha"]
        )
        .reset_index(drop=True)
    )

    BEST_RIDGE_ALPHA = float(
        ridge_tuning_summary.loc[0, "alpha"]
    )

    display(
        ridge_tuning_summary.round(4)
    )

    print(
        "Best Ridge alpha:",
        BEST_RIDGE_ALPHA
    )

    # Notebook cell 17
    ridge_model = ridge_candidates[
        BEST_RIDGE_ALPHA
    ]

    register_model(
        "ridge_regression",

        ridge_model,

        ridge_model.predict(X_train),

        ridge_model.predict(X_validation)
    )

    assert len(baseline_models) == 5

    display(
        pd.DataFrame(
            [validation_results[-1]]
        ).round(4)
    )

    print("ALL FIVE BASELINE MODELS TRAINED.")

    # Notebook cell 18
    baseline_validation_comparison = (
        pd.DataFrame(validation_results)
        .sort_values(
            ["mae", "rmse", "model"]
        )
        .reset_index(drop=True)
    )

    baseline_validation_comparison.insert(
        0,
        "rank",
        np.arange(
            1,
            len(baseline_validation_comparison) + 1
        )
    )

    BEST_BASELINE_NAME = (
        baseline_validation_comparison
        .loc[0, "model"]
    )

    BEST_BASELINE_MAE = float(
        baseline_validation_comparison
        .loc[0, "mae"]
    )

    display(
        baseline_validation_comparison.round(4)
    )

    print(
        "Best baseline model:",
        BEST_BASELINE_NAME
    )

    print(
        "Best validation MAE:",
        round(BEST_BASELINE_MAE, 4)
    )

    # Notebook cell 19
    baseline_training_comparison = (
        pd.DataFrame(training_results)
        .sort_values("model")
        .reset_index(drop=True)
    )

    generalization_summary = (
        baseline_training_comparison[
            ["model", "mae", "rmse", "r2"]
        ]
        .merge(
            baseline_validation_comparison[
                ["model", "mae", "rmse", "r2"]
            ],
            on="model",
            suffixes=("_train", "_validation"),
            validate="one_to_one"
        )
    )

    generalization_summary["mae_gap"] = (
        generalization_summary["mae_validation"]
        - generalization_summary["mae_train"]
    )

    generalization_summary["rmse_gap"] = (
        generalization_summary["rmse_validation"]
        - generalization_summary["rmse_train"]
    )

    display(
        generalization_summary.round(4)
    )

    print(
        "Training-validation comparison completed."
    )

    # Notebook cell 20
    reference_mae = float(
        baseline_validation_comparison.loc[
            baseline_validation_comparison["model"]
            == "global_median",
            "mae"
        ].iloc[0]
    )

    reference_rmse = float(
        baseline_validation_comparison.loc[
            baseline_validation_comparison["model"]
            == "global_median",
            "rmse"
        ].iloc[0]
    )

    baseline_improvement_summary = (
        baseline_validation_comparison[
            ["model", "mae", "rmse"]
        ].copy()
    )

    baseline_improvement_summary[
        "mae_improvement_pct"
    ] = (
        (
            reference_mae
            - baseline_improvement_summary["mae"]
        )
        / reference_mae
        * 100
    )

    baseline_improvement_summary[
        "rmse_improvement_pct"
    ] = (
        (
            reference_rmse
            - baseline_improvement_summary["rmse"]
        )
        / reference_rmse
        * 100
    )

    display(
        baseline_improvement_summary.round(4)
    )

    print(
        "Reference benchmark: Global Median"
    )

    # Notebook cell 22
    residual_records = []

    actual_validation = (
        y_validation.to_numpy(dtype=float)
    )

    for model_name, predictions in (
        validation_predictions.items()
    ):

        errors = (
            predictions - actual_validation
        )

        residual_records.append({
            "model": model_name,

            "mean_bias": errors.mean(),

            "median_bias": np.median(errors),

            "error_std": errors.std(),

            "error_p05": np.percentile(
                errors, 5
            ),

            "error_p95": np.percentile(
                errors, 95
            ),

            "underprediction_pct": (
                errors < -1e-8
            ).mean() * 100,

            "overprediction_pct": (
                errors > 1e-8
            ).mean() * 100,

            "exact_prediction_pct": (
                np.abs(errors) <= 1e-8
            ).mean() * 100,

            "total_actual_bed_days":
                actual_validation.sum(),

            "total_predicted_bed_days":
                predictions.sum(),

            "aggregate_bed_day_error":
                errors.sum(),

            "aggregate_bed_day_error_pct": (
                errors.sum()
                / actual_validation.sum()
                * 100
            )
        })

    baseline_residual_summary = pd.DataFrame(
        residual_records
    )

    display(
        baseline_residual_summary.round(4)
    )

    # Notebook cell 24
    subgroup_records = []

    for model_name, predictions in (
        validation_predictions.items()
    ):

        for admission_type in sorted(
            validation_df["admission_type"].unique()
        ):

            mask = (
                validation_df["admission_type"]
                .eq(admission_type)
                .to_numpy()
            )

            metrics = evaluate_los_predictions(
                actual_validation[mask],
                predictions[mask],
                model_name
            )

            metrics["admission_type"] = (
                admission_type
            )

            subgroup_records.append(metrics)

    baseline_admission_subgroup_summary = (
        pd.DataFrame(subgroup_records)
    )

    display(
        baseline_admission_subgroup_summary[
            [
                "model",
                "admission_type",
                "samples",
                "mae",
                "rmse",
                "mean_bias"
            ]
        ].round(4)
    )

    # Notebook cell 25
    LOS_GROUPS = {
        "short_1_to_3_days": (
            actual_validation <= 3
        ),

        "medium_4_to_7_days": (
            (actual_validation >= 4)
            & (actual_validation <= 7)
        ),

        "long_8_to_14_days": (
            (actual_validation >= 8)
            & (actual_validation <= 14)
        ),

        "prolonged_above_14_days": (
            actual_validation > 14
        )
    }

    assert np.all(
        np.column_stack(
            list(LOS_GROUPS.values())
        ).sum(axis=1) == 1
    )

    los_group_records = []

    for model_name, predictions in (
        validation_predictions.items()
    ):

        for group_name, mask in (
            LOS_GROUPS.items()
        ):

            if mask.sum() == 0:
                continue

            metrics = evaluate_los_predictions(
                actual_validation[mask],
                predictions[mask],
                model_name
            )

            metrics["los_group"] = group_name

            los_group_records.append(metrics)

    baseline_los_group_summary = pd.DataFrame(
        los_group_records
    )

    display(
        baseline_los_group_summary[
            [
                "model",
                "los_group",
                "samples",
                "mae",
                "rmse",
                "mean_bias",
                "actual_mean_los",
                "predicted_mean_los"
            ]
        ].round(4)
    )

    # Notebook cell 26
    patient_group_records = []

    seen_mask = (
        validation_df["seen_in_training"]
        .astype(bool)
        .to_numpy()
    )

    expected_seen_mask = (
        validation_df["patient_id"]
        .isin(set(train_df["patient_id"]))
        .to_numpy()
    )

    assert np.array_equal(
        seen_mask,
        expected_seen_mask
    )

    PATIENT_GROUPS = {
        "seen_in_training": seen_mask,

        "unseen_in_training": ~seen_mask
    }

    for model_name, predictions in (
        validation_predictions.items()
    ):

        for group_name, mask in (
            PATIENT_GROUPS.items()
        ):

            if mask.sum() == 0:
                continue

            metrics = evaluate_los_predictions(
                actual_validation[mask],
                predictions[mask],
                model_name
            )

            metrics["patient_group"] = group_name

            patient_group_records.append(metrics)

    baseline_patient_group_summary = (
        pd.DataFrame(patient_group_records)
    )

    display(
        baseline_patient_group_summary[
            [
                "model",
                "patient_group",
                "samples",
                "mae",
                "rmse",
                "mean_bias"
            ]
        ].round(4)
    )

    # Notebook cell 27
    model_validation_records = []

    for model_name, model in (
        baseline_models.items()
    ):

        train_predictions = (
            training_predictions[model_name]
        )

        val_predictions = (
            validation_predictions[model_name]
        )

        assert len(train_predictions) == 9185

        assert len(val_predictions) == 2032

        assert np.isfinite(
            train_predictions
        ).all()

        assert np.isfinite(
            val_predictions
        ).all()

        assert (
            train_predictions >= 1
        ).all()

        assert (
            val_predictions >= 1
        ).all()

        model_validation_records.append({
            "model": model_name,

            "training_prediction_count":
                len(train_predictions),

            "validation_prediction_count":
                len(val_predictions),

            "finite_predictions": True,

            "minimum_los_constraint": True,

            "validation_passed": True
        })

    baseline_model_validation = pd.DataFrame(
        model_validation_records
    )

    assert len(baseline_model_validation) == 5

    assert baseline_model_validation[
        "validation_passed"
    ].all()

    assert len(validation_results) == 5

    assert len(training_results) == 5

    display(baseline_model_validation)

    print("ALL BASELINE MODEL CHECKS PASSED.")

    # Notebook cell 28
    baseline_artifact = {
        "artifact_version": 1,

        "task": "clinical_los_regression",

        "target": TARGET,

        "features": MODEL_FEATURES,

        "numeric_features": NUMERIC_FEATURES,

        "categorical_features": CATEGORICAL_FEATURES,

        "minimum_prediction": 1.0,

        "training_cutoff": str(TRAIN_END.date()),

        "validation_cutoff": str(
            VALIDATION_END.date()
        ),

        "best_baseline_name": BEST_BASELINE_NAME,

        "best_ridge_alpha": BEST_RIDGE_ALPHA,

        "models": baseline_models
    }

    artifact_path = (
        MODEL_DIR / "hdhi_los_baseline_models.joblib"
    )

    joblib.dump(
        baseline_artifact,
        artifact_path,
        compress=3
    )

    print("Saved:", artifact_path.name)

    print(
        "Artifact size (KB):",
        round(artifact_path.stat().st_size / 1024, 2)
    )

    print("Models saved:", len(baseline_models))

    # Notebook cell 29
    loaded_artifact = joblib.load(
        artifact_path
    )

    assert loaded_artifact["features"] == MODEL_FEATURES

    assert loaded_artifact["target"] == TARGET

    assert loaded_artifact[
        "best_baseline_name"
    ] == BEST_BASELINE_NAME


    def predict_baseline_artifact(
        model_name,
        model,
        features
    ):

        if model_name in [
            "global_mean",
            "global_median"
        ]:

            predictions = model.predict(
                features[["age"]]
            )

        elif model_name == "admission_type_median":

            predictions = predict_admission_median(
                model,
                features
            )

        else:

            predictions = model.predict(
                features[MODEL_FEATURES]
            )

        return enforce_valid_los(predictions)


    artifact_verification_records = []

    for model_name, model in (
        loaded_artifact["models"].items()
    ):

        predictions = predict_baseline_artifact(
            model_name,
            model,
            X_validation
        )

        np.testing.assert_array_equal(
            predictions,
            validation_predictions[model_name]
        )

        artifact_verification_records.append({
            "model": model_name,

            "prediction_count": len(predictions),

            "serialization_verified": True,

            "prediction_values_verified": True
        })

    baseline_artifact_verification = pd.DataFrame(
        artifact_verification_records
    )

    assert len(baseline_artifact_verification) == 5

    display(baseline_artifact_verification)

    print("ALL MODEL ARTIFACT CHECKS PASSED.")

    # Notebook cell 30
    import sklearn

    baseline_configuration = {
        "task": "clinical_los_regression",

        "dataset": "hdhi_los_model_ready.csv",

        "target": TARGET,

        "features": MODEL_FEATURES,

        "numeric_features": NUMERIC_FEATURES,

        "categorical_features": CATEGORICAL_FEATURES,

        "training_samples": len(X_train),

        "validation_samples": len(X_validation),

        "training_cutoff": str(TRAIN_END.date()),

        "validation_start": str(
            VALIDATION_START.date()
        ),

        "validation_cutoff": str(
            VALIDATION_END.date()
        ),

        "test_start": str(TEST_START.date()),

        "test_evaluated": False,

        "encoded_feature_count": int(
            len(encoded_feature_names)
        ),

        "ridge_alpha_candidates": RIDGE_ALPHAS,

        "best_ridge_alpha": BEST_RIDGE_ALPHA,

        "selection_metric": "mae",

        "selection_tiebreaker": "rmse",

        "best_baseline": BEST_BASELINE_NAME,

        "best_validation_mae": BEST_BASELINE_MAE,

        "minimum_prediction_days": 1.0,

        "prediction_rounding": False,

        "bias_definition": "predicted_minus_actual",

        "random_state": RANDOM_STATE,

        "versions": {
            "python": sys.version.split()[0],
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__
        }
    }

    configuration_path = (
        REPORT_DIR / "hdhi_los_baseline_configuration.json"
    )

    with configuration_path.open("w") as file:

        json.dump(
            baseline_configuration,
            file,
            indent=2
        )

    print(
        json.dumps(
            baseline_configuration,
            indent=2
        )
    )

    print("\nBaseline configuration saved.")

    # Notebook cell 31
    day5_summary = pd.DataFrame({
        "metric": [
            "training_samples",
            "validation_samples",
            "raw_predictors",
            "encoded_predictors",
            "statistical_baselines",
            "machine_learning_baselines",
            "total_baseline_models",
            "ridge_configurations_evaluated",
            "best_ridge_alpha",
            "best_baseline_model",
            "best_validation_mae",
            "best_baseline_rmse",
            "best_baseline_bias",
            "artifact_models_verified",
            "test_evaluated"
        ],

        "value": [
            len(X_train),
            len(X_validation),
            len(MODEL_FEATURES),
            len(encoded_feature_names),
            3,
            2,
            len(baseline_models),
            len(RIDGE_ALPHAS),
            BEST_RIDGE_ALPHA,
            BEST_BASELINE_NAME,
            BEST_BASELINE_MAE,

            float(
                baseline_validation_comparison
                .loc[0, "rmse"]
            ),

            float(
                baseline_validation_comparison
                .loc[0, "mean_bias"]
            ),

            len(baseline_artifact_verification),

            False
        ]
    })

    display(day5_summary)

    # Notebook cell 32
    day5_reports = {

        "day5_summary.csv":
            day5_summary,

        "hdhi_los_training_predictor_summary.csv":
            training_predictor_summary,

        "hdhi_los_preprocessing_summary.csv":
            preprocessing_summary,

        "hdhi_los_ridge_tuning_summary.csv":
            ridge_tuning_summary,

        "hdhi_los_baseline_validation_comparison.csv":
            baseline_validation_comparison,

        "hdhi_los_baseline_training_comparison.csv":
            baseline_training_comparison,

        "hdhi_los_baseline_generalization_summary.csv":
            generalization_summary,

        "hdhi_los_baseline_improvement_summary.csv":
            baseline_improvement_summary,

        "hdhi_los_baseline_residual_summary.csv":
            baseline_residual_summary,

        "hdhi_los_baseline_admission_subgroups.csv":
            baseline_admission_subgroup_summary,

        "hdhi_los_baseline_duration_subgroups.csv":
            baseline_los_group_summary,

        "hdhi_los_baseline_patient_subgroups.csv":
            baseline_patient_group_summary,

        "hdhi_los_baseline_model_validation.csv":
            baseline_model_validation,

        "hdhi_los_baseline_artifact_verification.csv":
            baseline_artifact_verification
    }

    for filename, report in day5_reports.items():

        report.to_csv(
            REPORT_DIR / filename,
            index=False
        )

        print("EXPORTED:", filename)

    assert len(day5_reports) == 14

    print("\nTotal CSV reports:", len(day5_reports))

    print("JSON configuration files: 1")

    print("ALL DAY 5 REPORTS EXPORTED.")

    # Notebook cell 33
    for filename, original in day5_reports.items():

        path = REPORT_DIR / filename

        assert path.exists()

        reloaded = pd.read_csv(path)

        assert reloaded.shape == original.shape

        assert (
            reloaded.columns.tolist()
            == original.columns.tolist()
        )

        print(
            f"PASS | {filename} | {reloaded.shape}"
        )

    with configuration_path.open() as file:

        reloaded_configuration = json.load(file)

    assert (
        reloaded_configuration
        == baseline_configuration
    )

    assert artifact_path.exists()

    assert not reloaded_configuration[
        "test_evaluated"
    ]

    print("\nCSV reports verified: 14/14")

    print("JSON configuration verified: 1/1")

    print("Model artifact verified: 1/1")

    print("DAY 5 NOTEBOOK IMPLEMENTATION COMPLETE.")
    return baseline_configuration

def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=root / 'data/processed/hdhi')
    parser.add_argument('--registry-dir', type=Path, default=root / 'reports/hdhi')
    parser.add_argument('--report-dir', type=Path, default=root / 'reports/hdhi')
    parser.add_argument('--model-dir', type=Path, default=root / 'models/hdhi/los')
    args = parser.parse_args()
    run_training(args.input_dir, args.registry_dir, args.report_dir, args.model_dir)

if __name__ == '__main__':
    main()
