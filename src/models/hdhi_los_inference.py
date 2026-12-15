"""Research-only LOS inference. Load only trusted local joblib artifacts."""
from pathlib import Path
from datetime import date
import re
import numpy as np
import pandas as pd
import joblib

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



class HDHILOSInference:
    def __init__(self, artifact_path=None):
        if artifact_path is None:
            artifact_path = Path(__file__).resolve().parents[2] / "models/hdhi/los/hdhi_los_final.joblib"
        self.artifact = joblib.load(artifact_path)
        if self.artifact["artifact_version"] != "1.0.0":
            raise ValueError("Unsupported artifact version")
        self.config = self.artifact["configuration"]
        self.features = self.artifact["features"]
        self.roles = self.artifact["model_roles"]
        self.input_contract = self.config["input_contract"]
        self.age_min = self.input_contract["age"]["minimum"]
        self.age_max = self.input_contract["age"]["maximum"]

    def predict_features(self, model_name, X):
        """Internal interface for already prepared feature matrices."""
        return predict_from_final_artifact(self.artifact, model_name, X)

    def prepare_los_input(
        self,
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

        if not self.age_min <= age <= self.age_max:
            raise ValueError(
                f"Age must be between "
                f"{self.age_min} and {self.age_max}"
            )

        categorical_inputs = {
            "gender": gender,
            "residence": residence,
            "admission_type": admission_type
        }

        for field, value in categorical_inputs.items():

            value = str(value).strip().upper()

            allowed = self.input_contract[field][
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

        return prepared[self.features]



    def predict_patient_los(
        self,
        age,
        gender,
        residence,
        admission_type,
        admission_date,
        role="individual_los"
    ):

        if role not in self.roles:
            raise ValueError(
                f"Unsupported model role: {role}"
            )

        if role == "aggregate_bed_day_bias":
            raise ValueError(
                "Aggregate model is not intended "
                "for individual patient predictions"
            )

        X = self.prepare_los_input(
            age=age,
            gender=gender,
            residence=residence,
            admission_type=admission_type,
            admission_date=admission_date
        )

        model_name = self.roles[role]

        prediction = float(
            self.predict_features(model_name, X)[0]
        )

        radius = self.artifact["interval_calibration"][model_name]

        lower = max(
            1.0,
            prediction - radius
        )

        upper = prediction + radius

        observed_coverage = next(float(row["test_interval_coverage_pct"]) for row in self.config["frozen_model_results"] if row["model"] == model_name)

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

            "warnings": list(self.config["warnings"])
        }



    def estimate_cohort_bed_days(
        self, admission_count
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

        model_name = self.roles[
            "aggregate_bed_day_bias"
        ]

        training_mean_los = float(
            self.artifact["baseline_models"][model_name].constant_.ravel()[0]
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
