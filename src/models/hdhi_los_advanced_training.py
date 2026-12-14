"""Reproduce Day 6 HDHI advanced LOS training from the executed notebook."""
import argparse
from pathlib import Path


def display(value):
    print(value.to_string() if hasattr(value, "to_string") else value)


def run_training(root, report_dir, model_dir, baseline_report_dir, baseline_model_dir):
    # Notebook cell 2
    from pathlib import Path
    import json
    import sys
    import warnings
    import platform

    import numpy as np
    import pandas as pd


    import joblib

    import sklearn
    import xgboost
    import catboost

    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.pipeline import Pipeline
    from sklearn.ensemble import (
        RandomForestRegressor,
        GradientBoostingRegressor
    )

    from sklearn.metrics import (
        mean_absolute_error,
        root_mean_squared_error,
        r2_score,
        median_absolute_error
    )

    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import ParameterGrid

    from xgboost import XGBRegressor
    from catboost import CatBoostRegressor



    RANDOM_STATE = 42
    N_JOBS = 4

    np.random.seed(RANDOM_STATE)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.max_rows", 100)

    print("Python:", sys.version.split()[0])
    print("Architecture:", platform.machine())
    print("Scikit-learn:", sklearn.__version__)
    print("XGBoost:", xgboost.__version__)
    print("CatBoost:", catboost.__version__)

    print("\nALL DAY 6 IMPORTS SUCCESSFUL")

    # Notebook cell 3
    ROOT = root

    DATA_DIR = ROOT / "data" / "processed" / "hdhi"
    REPORT_DIR = report_dir
    MODEL_DIR = model_dir

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    DATA_PATH = DATA_DIR / "hdhi_los_model_ready.csv"

    BASELINE_REPORT_PATH = (
        baseline_report_dir /
        "hdhi_los_baseline_validation_comparison.csv"
    )

    BASELINE_CONFIG_PATH = (
        baseline_report_dir /
        "hdhi_los_baseline_configuration.json"
    )

    BASELINE_MODEL_PATH = (
        baseline_model_dir /
        "hdhi_los_baseline_models.joblib"
    )

    for path in [
        DATA_PATH,
        BASELINE_REPORT_PATH,
        BASELINE_CONFIG_PATH,
        BASELINE_MODEL_PATH
    ]:
        assert path.is_file(), f"Missing: {path}"
        print("PASS |", path.name)

    print("\nProject root:", ROOT)
    print("ALL PROJECT PATHS VERIFIED")

    # Notebook cell 4
    df = pd.read_csv(
        DATA_PATH,
        dtype={"patient_id": "string"},
        parse_dates=[
            "admission_date",
            "discharge_date"
        ]
    )

    baseline_results = pd.read_csv(
        BASELINE_REPORT_PATH
    )

    baseline_config = json.loads(
        BASELINE_CONFIG_PATH.read_text()
    )

    assert df.shape == (13881, 13)
    assert baseline_config["test_evaluated"] is False

    print("Dataset shape:", df.shape)

    print("\nPartition distribution:")
    display(
        df["partition"]
        .value_counts()
        .rename_axis("partition")
        .reset_index(name="samples")
    )

    print("\nDay 5 baseline results:")

    display(
        baseline_results[
            ["model", "mae", "rmse", "r2", "mean_bias"]
        ].sort_values("mae")
    )

    print("\nBest baseline:", baseline_config["best_baseline"])
    print("Best baseline MAE:", baseline_config["best_validation_mae"])

    print("\nDATASET AND BASELINE RESULTS LOADED")

    # Notebook cell 5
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
        "gender",
        "residence",
        "admission_type",
        "admission_weekday",
        "admission_month",
        "admission_is_weekend"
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

    assert set(FEATURES).isdisjoint(
        EXCLUDED_FEATURES
    )

    assert len(FEATURES) == 7

    assert set(
        NUMERIC_FEATURES + CATEGORICAL_FEATURES
    ) == set(FEATURES)

    print("Numerical predictors:", NUMERIC_FEATURES)
    print("Categorical predictors:", CATEGORICAL_FEATURES)
    print("Target:", TARGET)

    print("\nALL FEATURE CONFIGURATION CHECKS PASSED")

    # Notebook cell 6
    train_df = df.loc[
        df["partition"] == "train"
    ].copy()

    validation_df = df.loc[
        df["partition"] == "validation"
    ].copy()

    X_train = train_df[FEATURES].copy()
    y_train = train_df[TARGET].astype(float)

    X_validation = validation_df[FEATURES].copy()
    y_validation = validation_df[TARGET].astype(float)

    assert len(X_train) == 9185
    assert len(X_validation) == 2032

    assert X_train.isna().sum().sum() == 0
    assert X_validation.isna().sum().sum() == 0

    assert y_train.notna().all()
    assert y_validation.notna().all()

    assert (y_train >= 1).all()
    assert (y_validation >= 1).all()

    TRAIN_END = pd.Timestamp("2018-08-23")
    VALIDATION_START = pd.Timestamp("2018-08-24")
    VALIDATION_END = pd.Timestamp("2018-12-11")

    assert train_df["discharge_date"].max() <= TRAIN_END

    assert (
        validation_df["admission_date"].min()
        >= VALIDATION_START
    )

    assert (
        validation_df["discharge_date"].max()
        <= VALIDATION_END
    )

    assert set(train_df.index).isdisjoint(
        validation_df.index
    )

    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)

    print("X_validation:", X_validation.shape)
    print("y_validation:", y_validation.shape)

    print("\nTraining mean LOS:", y_train.mean())
    print("Training median LOS:", y_train.median())

    print("\nTest partition reserved for Day 7.")

    print("ALL TEMPORAL PARTITION CHECKS PASSED")

    # Notebook cell 7
    def build_tree_preprocessor():

        return ColumnTransformer(
            transformers=[
                (
                    "numeric",
                    "passthrough",
                    NUMERIC_FEATURES
                ),
                (
                    "categorical",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False
                    ),
                    CATEGORICAL_FEATURES
                )
            ],
            remainder="drop"
        )


    tree_preprocessor = build_tree_preprocessor()

    X_train_encoded = tree_preprocessor.fit_transform(
        X_train
    )

    X_validation_encoded = tree_preprocessor.transform(
        X_validation
    )

    encoded_feature_names = (
        tree_preprocessor.get_feature_names_out()
    )

    assert X_train_encoded.shape == (9185, 28)
    assert X_validation_encoded.shape == (2032, 28)

    assert np.isfinite(X_train_encoded).all()
    assert np.isfinite(X_validation_encoded).all()

    print("Raw predictors:", len(FEATURES))
    print("Encoded predictors:", len(encoded_feature_names))

    print("\nEncoded training shape:", X_train_encoded.shape)

    print(
        "Encoded validation shape:",
        X_validation_encoded.shape
    )

    print("\nEncoded feature names:")

    for feature in encoded_feature_names:
        print(feature)

    print("\nTREE PREPROCESSING CHECKS PASSED")


    # Notebook cell 8
    def prepare_catboost_input(X):

        prepared = X[FEATURES].copy()

        for column in CATEGORICAL_FEATURES:
            prepared[column] = prepared[column].astype(str)

        prepared["age"] = prepared["age"].astype(float)

        return prepared


    X_train_cat = prepare_catboost_input(X_train)

    X_validation_cat = prepare_catboost_input(
        X_validation
    )

    assert X_train_cat.shape == (9185, 7)
    assert X_validation_cat.shape == (2032, 7)

    assert X_train_cat.isna().sum().sum() == 0
    assert X_validation_cat.isna().sum().sum() == 0

    CAT_FEATURE_INDICES = [
        FEATURES.index(feature)
        for feature in CATEGORICAL_FEATURES
    ]

    print("CatBoost training shape:", X_train_cat.shape)

    print(
        "CatBoost validation shape:",
        X_validation_cat.shape
    )

    print("\nCategorical feature indices:")
    print(CAT_FEATURE_INDICES)

    print("\nCatBoost input data types:")
    display(X_train_cat.dtypes)

    print("\nCATBOOST INPUT CHECKS PASSED")

    # Notebook cell 9
    def constrain_predictions(predictions):

        predictions = np.asarray(
            predictions,
            dtype=float
        ).reshape(-1)

        assert np.isfinite(predictions).all()

        return np.maximum(predictions, 1.0)


    def evaluate_los(model_name, y_true, y_pred):

        actual = np.asarray(y_true, dtype=float)
        predicted = constrain_predictions(y_pred)

        assert len(actual) == len(predicted)

        errors = predicted - actual

        return {
            "model": model_name,
            "samples": len(actual),

            "mae": mean_absolute_error(
                actual, predicted
            ),

            "rmse": root_mean_squared_error(
                actual, predicted
            ),

            "r2": r2_score(
                actual, predicted
            ),

            "mean_bias": np.mean(errors),

            "median_absolute_error": median_absolute_error(
                actual, predicted
            ),

            "within_1_day_pct": (
                np.mean(np.abs(errors) <= 1) * 100
            ),

            "within_2_days_pct": (
                np.mean(np.abs(errors) <= 2) * 100
            ),

            "actual_mean_los": actual.mean(),

            "predicted_mean_los": predicted.mean(),

            "aggregate_bed_day_error": errors.sum(),

            "aggregate_bed_day_error_pct": (
                errors.sum() / actual.sum() * 100
            )
        }


    print("COMMON LOS EVALUATION FUNCTION READY")

    # Notebook cell 10
    training_medians = (
        train_df.groupby("admission_type")[TARGET]
        .median()
        .to_dict()
    )

    fallback_median = y_train.median()

    reference_predictions = (
        X_validation["admission_type"]
        .map(training_medians)
        .fillna(fallback_median)
        .to_numpy(dtype=float)
    )

    reference_metrics = evaluate_los(
        "admission_type_median",
        y_validation,
        reference_predictions
    )

    expected_mae = baseline_config[
        "best_validation_mae"
    ]

    assert np.isclose(
        reference_metrics["mae"],
        expected_mae,
        atol=1e-10,
        rtol=0
    )

    display(
        pd.DataFrame([reference_metrics]).round(4)
    )

    print("Expected Day 5 MAE:", expected_mae)

    print(
        "Reproduced Day 6 MAE:",
        reference_metrics["mae"]
    )

    print("\nDAY 5 EVALUATION CONSISTENCY VERIFIED")

    # Notebook cell 11
    advanced_models = {}

    training_predictions = {}

    validation_predictions = {}

    training_results = []

    validation_results = []

    tuning_results = []

    best_parameters = {}


    def register_advanced_model(
        name,
        model,
        train_pred,
        validation_pred,
        parameters,
        input_type
    ):

        train_pred = constrain_predictions(train_pred)

        validation_pred = constrain_predictions(
            validation_pred
        )

        assert len(train_pred) == len(y_train)

        assert len(validation_pred) == len(y_validation)

        advanced_models[name] = {
            "model": model,
            "input_type": input_type
        }

        training_predictions[name] = train_pred

        validation_predictions[name] = validation_pred

        training_results.append(
            evaluate_los(
                name,
                y_train,
                train_pred
            )
        )

        validation_results.append(
            evaluate_los(
                name,
                y_validation,
                validation_pred
            )
        )

        best_parameters[name] = parameters

        print("REGISTERED:", name)

        display(
            pd.DataFrame(
                [validation_results[-1]]
            ).round(4)
        )


    print("ADVANCED MODEL REGISTRY INITIALIZED")

    # Notebook cell 12
    from time import perf_counter


    def tune_advanced_model(
        name,
        estimator_factory,
        parameter_grid,
        input_type,
        selection_metric
    ):

        if input_type == "encoded":
            X_fit = X_train_encoded
            X_eval = X_validation_encoded

        elif input_type == "catboost":
            X_fit = X_train_cat
            X_eval = X_validation_cat

        else:
            raise ValueError("Invalid input type")

        configurations = list(
            ParameterGrid(parameter_grid)
        )

        best_model = None
        best_score = (float("inf"), float("inf"))
        selected_parameters = None

        secondary_metric = (
            "rmse" if selection_metric == "mae"
            else "mae"
        )

        local_results = []

        print("=" * 65)
        print("TUNING:", name)
        print("Configurations:", len(configurations))
        print("Selection metric:", selection_metric)
        print("=" * 65)

        for index, parameters in enumerate(
            configurations, 1
        ):

            start = perf_counter()

            model = estimator_factory(parameters)

            model.fit(X_fit, y_train)

            predictions = constrain_predictions(
                model.predict(X_eval)
            )

            metrics = evaluate_los(
                name,
                y_validation,
                predictions
            )

            elapsed = perf_counter() - start

            score = (
                metrics[selection_metric],
                metrics[secondary_metric]
            )

            record = {
                **metrics,
                "configuration_id": index,
                "selection_metric": selection_metric,
                "parameters": json.dumps(
                    parameters, sort_keys=True
                ),
                "training_seconds": elapsed
            }

            local_results.append(record)

            print(
                f"[{index}/{len(configurations)}] "
                f"MAE={metrics['mae']:.4f} | "
                f"RMSE={metrics['rmse']:.4f} | "
                f"Bias={metrics['mean_bias']:.4f} | "
                f"Time={elapsed:.2f}s"
            )

            if score < best_score:

                best_score = score
                best_model = model
                selected_parameters = parameters.copy()
                selected_id = index

        for record in local_results:

            record["selected"] = (
                record["configuration_id"]
                == selected_id
            )

        tuning_results.extend(local_results)

        register_advanced_model(
            name=name,
            model=best_model,
            train_pred=best_model.predict(X_fit),
            validation_pred=best_model.predict(X_eval),
            parameters=selected_parameters,
            input_type=input_type
        )

        print("\nBest parameters:", selected_parameters)
        print("TUNING COMPLETE:", name)

        return best_model


    print("COMMON HYPERPARAMETER TUNING FUNCTION READY")

    # Notebook cell 13
    rf_grid = {
        "max_depth": [4, 8, 12],
        "min_samples_leaf": [10, 30]
    }


    def build_random_forest(parameters):

        return RandomForestRegressor(
            n_estimators=200,
            criterion="squared_error",
            max_features=1.0,
            random_state=RANDOM_STATE,
            n_jobs=N_JOBS,
            **parameters
        )


    rf_model = tune_advanced_model(
        name="random_forest",
        estimator_factory=build_random_forest,
        parameter_grid=rf_grid,
        input_type="encoded",
        selection_metric="rmse"
    )

    # Notebook cell 14
    xgb_grid = {
        "max_depth": [2, 3, 4],
        "learning_rate": [0.03, 0.05]
    }


    def build_xgboost_rmse(parameters):

        return XGBRegressor(
            objective="reg:squarederror",
            n_estimators=300,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=10,
            reg_alpha=0.1,
            reg_lambda=5.0,
            tree_method="hist",
            random_state=RANDOM_STATE,
            n_jobs=N_JOBS,
            verbosity=0,
            **parameters
        )


    xgb_rmse_model = tune_advanced_model(
        name="xgboost_squared_error",
        estimator_factory=build_xgboost_rmse,
        parameter_grid=xgb_grid,
        input_type="encoded",
        selection_metric="rmse"
    )

    # Notebook cell 15
    def build_xgboost_mae(parameters):

        return XGBRegressor(
            objective="reg:absoluteerror",
            n_estimators=300,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=10,
            reg_alpha=0.1,
            reg_lambda=5.0,
            tree_method="hist",
            random_state=RANDOM_STATE,
            n_jobs=N_JOBS,
            verbosity=0,
            **parameters
        )


    xgb_mae_model = tune_advanced_model(
        name="xgboost_absolute_error",
        estimator_factory=build_xgboost_mae,
        parameter_grid=xgb_grid,
        input_type="encoded",
        selection_metric="mae"
    )

    # Notebook cell 16
    catboost_grid = {
        "depth": [3, 4, 5],
        "learning_rate": [0.03, 0.05]
    }


    def build_catboost_rmse(parameters):

        return CatBoostRegressor(
            loss_function="RMSE",
            iterations=300,
            l2_leaf_reg=5.0,
            cat_features=CAT_FEATURE_INDICES,
            random_seed=RANDOM_STATE,
            thread_count=N_JOBS,
            task_type="CPU",
            verbose=False,
            allow_writing_files=False,
            **parameters
        )


    catboost_rmse_model = tune_advanced_model(
        name="catboost_rmse",
        estimator_factory=build_catboost_rmse,
        parameter_grid=catboost_grid,
        input_type="catboost",
        selection_metric="rmse"
    )

    # Notebook cell 17
    def build_catboost_mae(parameters):

        return CatBoostRegressor(
            loss_function="MAE",
            iterations=300,
            l2_leaf_reg=5.0,
            cat_features=CAT_FEATURE_INDICES,
            random_seed=RANDOM_STATE,
            thread_count=N_JOBS,
            task_type="CPU",
            verbose=False,
            allow_writing_files=False,
            **parameters
        )


    catboost_mae_model = tune_advanced_model(
        name="catboost_mae",
        estimator_factory=build_catboost_mae,
        parameter_grid=catboost_grid,
        input_type="catboost",
        selection_metric="mae"
    )

    # Notebook cell 18
    quantile_grid = {
        "max_depth": [2, 3, 4],
        "learning_rate": [0.03, 0.05]
    }


    def build_quantile_regressor(parameters):

        return GradientBoostingRegressor(
            loss="quantile",
            alpha=0.5,
            n_estimators=200,
            min_samples_leaf=20,
            subsample=0.8,
            random_state=RANDOM_STATE,
            **parameters
        )


    quantile_model = tune_advanced_model(
        name="gradient_boosting_quantile",
        estimator_factory=build_quantile_regressor,
        parameter_grid=quantile_grid,
        input_type="encoded",
        selection_metric="mae"
    )

    # Notebook cell 19
    EXPECTED_MODELS = [
        "random_forest",
        "xgboost_squared_error",
        "xgboost_absolute_error",
        "catboost_rmse",
        "catboost_mae",
        "gradient_boosting_quantile"
    ]

    assert set(advanced_models) == set(EXPECTED_MODELS)

    assert len(advanced_models) == 6

    assert len(tuning_results) == 36

    assert len(training_results) == 6

    assert len(validation_results) == 6

    model_validation_records = []

    for name in EXPECTED_MODELS:

        train_pred = training_predictions[name]
        val_pred = validation_predictions[name]

        assert len(train_pred) == 9185
        assert len(val_pred) == 2032

        assert np.isfinite(train_pred).all()
        assert np.isfinite(val_pred).all()

        assert (train_pred >= 1).all()
        assert (val_pred >= 1).all()

        model_validation_records.append({
            "model": name,
            "training_prediction_count": len(train_pred),
            "validation_prediction_count": len(val_pred),
            "finite_predictions": True,
            "minimum_los_constraint": True,
            "validation_passed": True
        })

    advanced_model_validation = pd.DataFrame(
        model_validation_records
    )

    display(advanced_model_validation)

    print("\nAdvanced models trained: 6/6")
    print("Hyperparameter configurations: 36/36")

    print("\nALL ADVANCED MODEL CHECKS PASSED")

    # Notebook cell 20
    advanced_tuning_summary = pd.DataFrame(
        tuning_results
    )

    assert advanced_tuning_summary["selected"].sum() == 6

    assert (
        advanced_tuning_summary
        .groupby("model")
        .size()
        .eq(6)
        .all()
    )

    display(
        advanced_tuning_summary[
            [
                "model",
                "configuration_id",
                "parameters",
                "mae",
                "rmse",
                "mean_bias",
                "selected"
            ]
        ].round(4)
    )

    print("\nSelected configurations:")

    display(
        advanced_tuning_summary.loc[
            advanced_tuning_summary["selected"],
            [
                "model",
                "parameters",
                "mae",
                "rmse",
                "mean_bias"
            ]
        ].round(4)
    )

    print(
        "\nTotal tuning time (seconds):",
        round(
            advanced_tuning_summary[
                "training_seconds"
            ].sum(),
            2
        )
    )

    # Notebook cell 21
    advanced_validation_comparison = (
        pd.DataFrame(validation_results)
        .sort_values(["mae", "rmse"])
        .reset_index(drop=True)
    )

    advanced_validation_comparison.insert(
        0,
        "rank",
        np.arange(
            1,
            len(advanced_validation_comparison) + 1
        )
    )

    display(
        advanced_validation_comparison.round(4)
    )

    best_advanced_mae = (
        advanced_validation_comparison
        .sort_values(["mae", "rmse"])
        .iloc[0]
    )

    best_advanced_rmse = (
        advanced_validation_comparison
        .sort_values(["rmse", "mae"])
        .iloc[0]
    )

    print("Best advanced MAE model:")

    print(best_advanced_mae["model"])

    print(
        "MAE:",
        round(best_advanced_mae["mae"], 4)
    )

    print("\nBest advanced RMSE model:")

    print(best_advanced_rmse["model"])

    print(
        "RMSE:",
        round(best_advanced_rmse["rmse"], 4)
    )

    # Notebook cell 22
    baseline_comparison = baseline_results.copy()

    baseline_comparison["model_family"] = "baseline"

    advanced_comparison = (
        advanced_validation_comparison.copy()
    )

    advanced_comparison["model_family"] = "advanced"

    comparison_columns = [
        "model",
        "model_family",
        "samples",
        "mae",
        "rmse",
        "r2",
        "mean_bias",
        "median_absolute_error",
        "within_1_day_pct",
        "within_2_days_pct"
    ]

    combined_validation_comparison = pd.concat(
        [
            baseline_comparison[comparison_columns],
            advanced_comparison[comparison_columns]
        ],
        ignore_index=True
    )

    combined_validation_comparison = (
        combined_validation_comparison
        .sort_values(["mae", "rmse"])
        .reset_index(drop=True)
    )

    combined_validation_comparison.insert(
        0,
        "rank",
        np.arange(
            1,
            len(combined_validation_comparison) + 1
        )
    )

    assert len(combined_validation_comparison) == 11

    display(
        combined_validation_comparison.round(4)
    )

    print("\nTotal models compared: 11")

    print("Baseline models: 5")

    print("Advanced models: 6")

    # Notebook cell 24
    BASELINE_MAE = float(
        baseline_config["best_validation_mae"]
    )

    BASELINE_RMSE = float(
        baseline_results["rmse"].min()
    )

    advanced_improvement_summary = (
        advanced_validation_comparison[
            ["model", "mae", "rmse"]
        ].copy()
    )

    advanced_improvement_summary[
        "mae_improvement_pct"
    ] = (
        (
            BASELINE_MAE
            - advanced_improvement_summary["mae"]
        )
        / BASELINE_MAE
        * 100
    )

    advanced_improvement_summary[
        "rmse_improvement_pct"
    ] = (
        (
            BASELINE_RMSE
            - advanced_improvement_summary["rmse"]
        )
        / BASELINE_RMSE
        * 100
    )

    advanced_improvement_summary[
        "beats_best_baseline_mae"
    ] = (
        advanced_improvement_summary["mae"]
        < BASELINE_MAE
    )

    advanced_improvement_summary[
        "beats_best_baseline_rmse"
    ] = (
        advanced_improvement_summary["rmse"]
        < BASELINE_RMSE
    )

    display(
        advanced_improvement_summary.round(4)
    )

    print(
        "Advanced models beating baseline MAE:",
        advanced_improvement_summary[
            "beats_best_baseline_mae"
        ].sum()
    )

    print(
        "Advanced models beating baseline RMSE:",
        advanced_improvement_summary[
            "beats_best_baseline_rmse"
        ].sum()
    )

    # Notebook cell 25
    advanced_training_comparison = pd.DataFrame(
        training_results
    )

    advanced_generalization_summary = (
        advanced_training_comparison[
            ["model", "mae", "rmse", "r2"]
        ]
        .merge(
            advanced_validation_comparison[
                ["model", "mae", "rmse", "r2"]
            ],
            on="model",
            suffixes=("_train", "_validation"),
            validate="one_to_one"
        )
    )

    for metric in ["mae", "rmse"]:
        advanced_generalization_summary[
            f"{metric}_gap"
        ] = (
            advanced_generalization_summary[
                f"{metric}_validation"
            ]
            - advanced_generalization_summary[
                f"{metric}_train"
            ]
        )

    display(
        advanced_generalization_summary.round(4)
    )

    # Notebook cell 26
    baseline_artifact = joblib.load(
        BASELINE_MODEL_PATH
    )

    assert baseline_artifact["features"] == FEATURES

    all_validation_predictions = {}

    for name, model in baseline_artifact["models"].items():

        if name in ["global_mean", "global_median"]:

            predictions = model.predict(
                X_validation[["age"]]
            )

        elif name == "admission_type_median":

            predictions = (
                X_validation["admission_type"]
                .map(model["group_medians"])
                .fillna(model["fallback_prediction"])
                .to_numpy(dtype=float)
            )

        else:

            predictions = model.predict(
                X_validation[FEATURES]
            )

        all_validation_predictions[name] = (
            constrain_predictions(predictions)
        )

    all_validation_predictions.update(
        validation_predictions
    )

    assert len(all_validation_predictions) == 11

    for name, predictions in all_validation_predictions.items():

        assert len(predictions) == 2032
        assert np.isfinite(predictions).all()

        expected_mae = combined_validation_comparison.loc[
            combined_validation_comparison["model"] == name,
            "mae"
        ].iloc[0]

        np.testing.assert_allclose(
            mean_absolute_error(
                y_validation,
                predictions
            ),
            expected_mae,
            rtol=1e-9,
            atol=1e-9
        )

    print("ALL 11 MODEL PREDICTIONS VERIFIED")


    # Notebook cell 27
    actual_validation = y_validation.to_numpy(
        dtype=float
    )

    resource_records = []

    for name, predictions in all_validation_predictions.items():

        errors = predictions - actual_validation

        resource_records.append({
            "model": name,

            "actual_bed_days":
                actual_validation.sum(),

            "predicted_bed_days":
                predictions.sum(),

            "aggregate_bed_day_error":
                errors.sum(),

            "aggregate_bed_day_error_pct":
                errors.sum() / actual_validation.sum() * 100,

            "mean_bias":
                errors.mean(),

            "absolute_mean_bias":
                abs(errors.mean()),

            "underprediction_pct":
                (errors < -1e-8).mean() * 100,

            "overprediction_pct":
                (errors > 1e-8).mean() * 100
        })

    resource_bias_summary = pd.DataFrame(
        resource_records
    )

    resource_bias_summary[
        "absolute_bed_day_error_pct"
    ] = resource_bias_summary[
        "aggregate_bed_day_error_pct"
    ].abs()

    resource_bias_summary = (
        resource_bias_summary
        .sort_values(
            ["absolute_bed_day_error_pct", "model"]
        )
        .reset_index(drop=True)
    )

    display(resource_bias_summary.round(4))

    # Notebook cell 28
    admission_subgroup_records = []

    for name, predictions in all_validation_predictions.items():

        for group in sorted(
            validation_df["admission_type"].unique()
        ):

            mask = (
                validation_df["admission_type"]
                .eq(group)
                .to_numpy()
            )

            metrics = evaluate_los(
                name,
                actual_validation[mask],
                predictions[mask]
            )

            metrics["admission_type"] = group

            admission_subgroup_records.append(metrics)

    advanced_admission_subgroups = pd.DataFrame(
        admission_subgroup_records
    )

    assert len(advanced_admission_subgroups) == 22

    display(
        advanced_admission_subgroups[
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

    # Notebook cell 29
    LOS_GROUPS = {
        "short_1_to_3_days":
            actual_validation <= 3,

        "medium_4_to_7_days":
            (actual_validation >= 4)
            & (actual_validation <= 7),

        "long_8_to_14_days":
            (actual_validation >= 8)
            & (actual_validation <= 14),

        "prolonged_above_14_days":
            actual_validation > 14
    }

    assert np.all(
        np.column_stack(
            list(LOS_GROUPS.values())
        ).sum(axis=1) == 1
    )

    duration_records = []

    for name, predictions in all_validation_predictions.items():

        for group, mask in LOS_GROUPS.items():

            if not mask.any():
                continue

            metrics = evaluate_los(
                name,
                actual_validation[mask],
                predictions[mask]
            )

            metrics["los_group"] = group

            duration_records.append(metrics)

    advanced_duration_subgroups = pd.DataFrame(
        duration_records
    )

    display(
        advanced_duration_subgroups[
            [
                "model",
                "los_group",
                "samples",
                "mae",
                "mean_bias",
                "actual_mean_los",
                "predicted_mean_los"
            ]
        ].round(4)
    )

    print("\nProlonged-stay performance:")

    display(
        advanced_duration_subgroups.loc[
            advanced_duration_subgroups["los_group"]
            == "prolonged_above_14_days",
            [
                "model",
                "samples",
                "mae",
                "mean_bias",
                "actual_mean_los",
                "predicted_mean_los"
            ]
        ].sort_values("mae").round(4)
    )

    # Notebook cell 30
    seen_mask = (
        validation_df["patient_id"]
        .isin(set(train_df["patient_id"]))
        .to_numpy()
    )

    patient_groups = {
        "seen_in_training": seen_mask,
        "unseen_in_training": ~seen_mask
    }

    patient_records = []

    for name, predictions in all_validation_predictions.items():

        for group, mask in patient_groups.items():

            if not mask.any():
                continue

            metrics = evaluate_los(
                name,
                actual_validation[mask],
                predictions[mask]
            )

            metrics["patient_group"] = group

            patient_records.append(metrics)

    advanced_patient_subgroups = pd.DataFrame(
        patient_records
    )

    display(
        advanced_patient_subgroups[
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

    # Notebook cell 31
    def predict_advanced_model(
        entry,
        features,
        preprocessor=tree_preprocessor
    ):

        if entry["input_type"] == "encoded":

            prepared = preprocessor.transform(
                features[FEATURES]
            )

        elif entry["input_type"] == "catboost":

            prepared = prepare_catboost_input(
                features
            )

        else:

            raise ValueError("Unknown input type")

        predictions = entry["model"].predict(
            prepared
        )

        return constrain_predictions(predictions)


    for name, entry in advanced_models.items():

        reproduced = predict_advanced_model(
            entry,
            X_validation
        )

        np.testing.assert_allclose(
            reproduced,
            validation_predictions[name],
            rtol=1e-9,
            atol=1e-9
        )

    print("UNIFIED PREDICTION FUNCTION VERIFIED")

    # Notebook cell 32
    importance_records = []

    N_REPEATS = 10

    for name, entry in advanced_models.items():

        reference_mae = mean_absolute_error(
            y_validation,
            validation_predictions[name]
        )

        for feature_index, feature in enumerate(FEATURES):

            differences = []

            for repeat in range(N_REPEATS):

                rng = np.random.default_rng(
                    RANDOM_STATE + repeat
                )

                shuffled = X_validation.copy()

                shuffled[feature] = rng.permutation(
                    shuffled[feature].to_numpy()
                )

                predictions = predict_advanced_model(
                    entry,
                    shuffled
                )

                shuffled_mae = mean_absolute_error(
                    y_validation,
                    predictions
                )

                differences.append(
                    shuffled_mae - reference_mae
                )

            importance_records.append({
                "model": name,

                "feature": feature,

                "importance_mean":
                    np.mean(differences),

                "importance_std":
                    np.std(differences),

                "repeats": N_REPEATS
            })

        print("IMPORTANCE COMPLETE:", name)

    advanced_feature_importance = pd.DataFrame(
        importance_records
    )

    assert len(advanced_feature_importance) == 42

    display(
        advanced_feature_importance
        .sort_values(
            ["model", "importance_mean"],
            ascending=[True, False]
        )
        .round(4)
    )

    # Notebook cell 34
    candidate_records = []

    selection_rules = [
        (
            "individual_los",
            "mae",
            combined_validation_comparison
        ),
        (
            "large_error_control",
            "rmse",
            combined_validation_comparison
        ),
        (
            "aggregate_bed_day_bias",
            "absolute_bed_day_error_pct",
            resource_bias_summary
        )
    ]

    for role, metric, table in selection_rules:

        selected = table.sort_values(
            [metric, "model"]
        ).iloc[0]

        candidate_records.append({
            "role": role,
            "model": selected["model"],
            "selection_metric": metric,
            "validation_value": float(
                selected[metric]
            ),
            "selection_partition": "validation",
            "test_evaluated": False
        })

    candidate_records.append({
        "role": "simple_reference",
        "model": "admission_type_median",
        "selection_metric": "mae",
        "validation_value": BASELINE_MAE,
        "selection_partition": "validation",
        "test_evaluated": False
    })

    candidate_selection_summary = pd.DataFrame(
        candidate_records
    )

    assert len(candidate_selection_summary) == 4

    display(candidate_selection_summary)

    print("DAY 7 CANDIDATES FROZEN")

    # Notebook cell 35
    advanced_artifact = {
        "artifact_version": 1,

        "task": "clinical_los_regression",

        "target": TARGET,

        "features": FEATURES,

        "numeric_features": NUMERIC_FEATURES,

        "categorical_features": CATEGORICAL_FEATURES,

        "minimum_prediction": 1.0,

        "prediction_rounding": False,

        "tree_preprocessor": tree_preprocessor,

        "encoded_feature_names":
            encoded_feature_names.tolist(),

        "cat_feature_indices": CAT_FEATURE_INDICES,

        "models": advanced_models,

        "best_parameters": best_parameters,

        "candidate_selection":
            candidate_selection_summary.to_dict(
                orient="records"
            ),

        "training_cutoff": str(TRAIN_END.date()),

        "validation_cutoff": str(
            VALIDATION_END.date()
        ),

        "test_evaluated": False
    }

    advanced_artifact_path = (
        MODEL_DIR /
        "hdhi_los_advanced_models.joblib"
    )

    joblib.dump(
        advanced_artifact,
        advanced_artifact_path,
        compress=3
    )

    print("Saved:", advanced_artifact_path.name)

    print(
        "Artifact size (MB):",
        round(
            advanced_artifact_path.stat().st_size
            / (1024 ** 2),
            3
        )
    )

    print("Models saved:", len(advanced_models))

    # Notebook cell 36
    loaded_advanced_artifact = joblib.load(
        advanced_artifact_path
    )

    assert loaded_advanced_artifact["features"] == FEATURES

    assert loaded_advanced_artifact["target"] == TARGET

    assert len(
        loaded_advanced_artifact["models"]
    ) == 6

    artifact_verification_records = []

    for name, entry in (
        loaded_advanced_artifact["models"].items()
    ):

        predictions = predict_advanced_model(
            entry,
            X_validation,
            preprocessor=loaded_advanced_artifact[
                "tree_preprocessor"
            ]
        )

        np.testing.assert_allclose(
            predictions,
            validation_predictions[name],
            rtol=1e-9,
            atol=1e-9
        )

        artifact_verification_records.append({
            "model": name,

            "prediction_count":
                len(predictions),

            "maximum_prediction_difference":
                np.max(
                    np.abs(
                        predictions
                        - validation_predictions[name]
                    )
                ),

            "serialization_verified": True
        })

    advanced_artifact_verification = pd.DataFrame(
        artifact_verification_records
    )

    assert len(advanced_artifact_verification) == 6

    display(advanced_artifact_verification)

    print("ALL ADVANCED MODEL ARTIFACTS VERIFIED")

    # Notebook cell 37
    advanced_configuration = {
        "task": "clinical_los_regression",

        "dataset": DATA_PATH.name,

        "target": TARGET,

        "features": FEATURES,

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

        "encoded_feature_count":
            len(encoded_feature_names),

        "random_state": RANDOM_STATE,

        "n_jobs": N_JOBS,

        "minimum_prediction": 1.0,

        "prediction_rounding": False,

        "hyperparameter_configurations": 36,

        "advanced_model_count": 6,

        "baseline_model_count": 5,

        "best_parameters": best_parameters,

        "candidate_selection":
            candidate_selection_summary.to_dict(
                orient="records"
            ),

        "test_evaluated": False,

        "versions": {
            "python": sys.version.split()[0],
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "catboost": catboost.__version__,
            "joblib": joblib.__version__
        }
    }

    advanced_configuration_path = (
        REPORT_DIR /
        "hdhi_los_advanced_configuration.json"
    )

    advanced_configuration_path.write_text(
        json.dumps(
            advanced_configuration,
            indent=2
        )
    )

    print(
        json.dumps(
            advanced_configuration,
            indent=2
        )
    )

    print("ADVANCED CONFIGURATION SAVED")

    # Notebook cell 38
    day6_summary = pd.DataFrame({
        "metric": [
            "training_samples",
            "validation_samples",
            "raw_predictors",
            "encoded_predictors",
            "advanced_models_trained",
            "hyperparameter_configurations",
            "total_models_compared",
            "best_advanced_mae_model",
            "best_advanced_mae",
            "best_advanced_rmse_model",
            "best_advanced_rmse",
            "advanced_models_beating_baseline_mae",
            "advanced_models_beating_baseline_rmse",
            "feature_importance_records",
            "candidate_roles",
            "artifact_models_verified",
            "test_evaluated"
        ],

        "value": [
            len(X_train),
            len(X_validation),
            len(FEATURES),
            len(encoded_feature_names),
            len(advanced_models),
            len(tuning_results),
            len(combined_validation_comparison),
            best_advanced_mae["model"],
            best_advanced_mae["mae"],
            best_advanced_rmse["model"],
            best_advanced_rmse["rmse"],

            advanced_improvement_summary[
                "beats_best_baseline_mae"
            ].sum(),

            advanced_improvement_summary[
                "beats_best_baseline_rmse"
            ].sum(),

            len(advanced_feature_importance),
            len(candidate_selection_summary),
            len(advanced_artifact_verification),
            False
        ]
    })

    display(day6_summary)

    # Notebook cell 39
    day6_reports = {

        "day6_summary.csv":
            day6_summary,

        "hdhi_los_advanced_tuning_summary.csv":
            advanced_tuning_summary,

        "hdhi_los_advanced_validation_comparison.csv":
            advanced_validation_comparison,

        "hdhi_los_advanced_training_comparison.csv":
            advanced_training_comparison,

        "hdhi_los_combined_validation_comparison.csv":
            combined_validation_comparison,

        "hdhi_los_advanced_improvement_summary.csv":
            advanced_improvement_summary,

        "hdhi_los_advanced_generalization_summary.csv":
            advanced_generalization_summary,

        "hdhi_los_resource_bias_summary.csv":
            resource_bias_summary,

        "hdhi_los_advanced_admission_subgroups.csv":
            advanced_admission_subgroups,

        "hdhi_los_advanced_duration_subgroups.csv":
            advanced_duration_subgroups,

        "hdhi_los_advanced_patient_subgroups.csv":
            advanced_patient_subgroups,

        "hdhi_los_advanced_feature_importance.csv":
            advanced_feature_importance,

        "hdhi_los_candidate_selection_summary.csv":
            candidate_selection_summary,

        "hdhi_los_advanced_model_validation.csv":
            advanced_model_validation,

        "hdhi_los_advanced_artifact_verification.csv":
            advanced_artifact_verification
    }

    assert len(day6_reports) == 15

    for filename, report in day6_reports.items():

        report.to_csv(
            REPORT_DIR / filename,
            index=False
        )

        print("EXPORTED:", filename)

    print("\nCSV reports exported: 15")
    print("JSON configuration exported: 1")
    print("ALL DAY 6 REPORTS EXPORTED")

    # Notebook cell 40
    for filename, original in day6_reports.items():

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

    reloaded_config = json.loads(
        advanced_configuration_path.read_text()
    )

    assert reloaded_config == advanced_configuration

    assert advanced_artifact_path.exists()

    assert not reloaded_config["test_evaluated"]

    assert len(advanced_models) == 6

    assert len(all_validation_predictions) == 11

    assert len(advanced_feature_importance) == 42

    print("=" * 65)
    print("DAY 6 FINAL NOTEBOOK VERIFICATION")
    print("=" * 65)
    print("Advanced models trained: 6/6")
    print("Configurations evaluated: 36/36")
    print("Total models compared: 11/11")
    print("Feature importance records: 42/42")
    print("Model artifacts verified: 6/6")
    print("CSV reports verified: 15/15")
    print("JSON configuration verified: 1/1")
    print("Test evaluated: False")
    print("=" * 65)
    print("DAY 6 NOTEBOOK IMPLEMENTATION COMPLETE")
    print("=" * 65)


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=root / "reports/hdhi")
    parser.add_argument("--model-dir", type=Path, default=root / "models/hdhi/los")
    parser.add_argument("--baseline-report-dir", type=Path, default=root / "reports/hdhi")
    parser.add_argument("--baseline-model-dir", type=Path, default=root / "models/hdhi/los")
    args = parser.parse_args()
    run_training(root, args.report_dir, args.model_dir, args.baseline_report_dir, args.baseline_model_dir)


if __name__ == "__main__":
    main()
