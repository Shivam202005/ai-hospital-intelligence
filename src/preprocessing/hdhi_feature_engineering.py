"""Reproduce Day 4 HDHI EDA and feature engineering from cleaned inputs."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np

def display(value):
    print(value.to_string() if hasattr(value, "to_string") else value)

def run_feature_engineering(input_dir, processed_dir, report_dir):
    INPUT_DIR = Path(input_dir)
    PROCESSED_DIR = Path(processed_dir)
    REPORT_DIR = Path(report_dir)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    # Notebook cell 4
    # Load hospital activity and clinical datasets

    strict_daily = pd.read_csv(
        INPUT_DIR / "hdhi_daily_forecasting_strict.csv",
        parse_dates=["date"]
    )

    extended_daily = pd.read_csv(
        INPUT_DIR / "hdhi_daily_forecasting_extended.csv",
        parse_dates=["date"]
    )

    strict_activity = pd.read_csv(
        INPUT_DIR / "hdhi_daily_activity_strict.csv",
        parse_dates=["date"]
    )

    extended_activity = pd.read_csv(
        INPUT_DIR / "hdhi_daily_activity_extended.csv",
        parse_dates=["date"]
    )

    clinical_df = pd.read_csv(
        INPUT_DIR / "hdhi_clinical_modeling.csv",
        parse_dates=[
            "admission_date",
            "discharge_date"
        ],
        dtype={"patient_id": "string"}
    )

    print("Strict daily:", strict_daily.shape)
    print("Extended daily:", extended_daily.shape)
    print("Strict activity:", strict_activity.shape)
    print("Extended activity:", extended_activity.shape)
    print("Clinical modeling:", clinical_df.shape)

    print("\nAll primary datasets loaded successfully.")

    # Notebook cell 5
    # Validate expected dataset dimensions

    assert strict_daily.shape == (730, 19)
    assert extended_daily.shape == (730, 19)

    assert strict_activity.shape == (753, 21)
    assert extended_activity.shape == (753, 21)

    assert clinical_df.shape == (13881, 63)

    # Validate daily forecasting calendars

    for dataset in [strict_daily, extended_daily]:

        assert dataset["date"].is_unique

        assert dataset["date"].is_monotonic_increasing

        assert dataset.isna().sum().sum() == 0

        assert (
            dataset["date"].diff().dropna()
            == pd.Timedelta(days=1)
        ).all()

        assert dataset["date"].min() == pd.Timestamp(
            "2017-04-01"
        )

        assert dataset["date"].max() == pd.Timestamp(
            "2019-03-31"
        )

    # Validate clinical target

    assert clinical_df["calendar_los_days"].notna().all()

    assert (
        clinical_df["calendar_los_days"] > 0
    ).all()

    print("ALL DAY 4 INITIAL VALIDATION CHECKS PASSED.")


    # Notebook cell 8
    # Define chronological development periods

    N_DAYS = len(strict_daily)

    TRAIN_RATIO = 0.70
    VALIDATION_RATIO = 0.15

    train_end_index = int(N_DAYS * TRAIN_RATIO)
    validation_end_index = int(
        N_DAYS * (TRAIN_RATIO + VALIDATION_RATIO)
    )

    TRAIN_END = strict_daily.iloc[
        train_end_index - 1
    ]["date"]

    VALIDATION_END = strict_daily.iloc[
        validation_end_index - 1
    ]["date"]

    TEST_END = strict_daily["date"].max()

    TRAIN_START = strict_daily["date"].min()

    VALIDATION_START = TRAIN_END + pd.Timedelta(days=1)
    TEST_START = VALIDATION_END + pd.Timedelta(days=1)

    temporal_split_summary = pd.DataFrame({
        "partition": ["train", "validation", "test"],
        "start_date": [
            TRAIN_START,
            VALIDATION_START,
            TEST_START
        ],
        "end_date": [
            TRAIN_END,
            VALIDATION_END,
            TEST_END
        ]
    })

    temporal_split_summary["calendar_days"] = (
        temporal_split_summary["end_date"]
        - temporal_split_summary["start_date"]
    ).dt.days + 1

    assert temporal_split_summary[
        "calendar_days"
    ].sum() == N_DAYS

    display(temporal_split_summary)

    eda_daily = strict_daily.loc[
        strict_daily["date"] <= TRAIN_END
    ].copy()

    eda_extended = extended_daily.loc[
        extended_daily["date"] <= TRAIN_END
    ].copy()

    print("Training-period EDA shape:", eda_daily.shape)
    print("Chronological boundaries configured.")

    # Notebook cell 9
    ACTIVITY_COLUMNS = [
        "cohort_admissions",
        "cohort_discharges",
        "emergency_admissions",
        "opd_admissions",
        "ambiguous_admissions",
        "estimated_eod_occupancy",
        "inclusive_bed_day_proxy",
        "unique_patient_eod_occupancy"
    ]

    training_activity_statistics = (
        eda_daily[ACTIVITY_COLUMNS]
        .describe()
        .T
        .round(3)
        .reset_index()
        .rename(columns={"index": "metric"})
    )

    display(training_activity_statistics)

    print("Training-period activity statistics generated.")

    # Notebook cell 11
    WEEKDAY_ORDER = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday"
    ]

    eda_daily["day_of_week"] = (
        eda_daily["date"].dt.day_name()
    )

    eda_daily["weekday_number"] = (
        eda_daily["date"].dt.dayofweek
    )

    eda_daily["month"] = eda_daily["date"].dt.month

    eda_daily["year"] = eda_daily["date"].dt.year

    eda_daily["year_month"] = (
        eda_daily["date"].dt.strftime("%Y-%m")
    )

    eda_daily["is_weekend"] = (
        eda_daily["weekday_number"] >= 5
    )

    display(
        eda_daily[
            [
                "date",
                "day_of_week",
                "weekday_number",
                "month",
                "year_month",
                "is_weekend"
            ]
        ].head(10)
    )

    print("EDA calendar variables created.")

    # Notebook cell 12
    weekly_admission_summary = (
        eda_daily
        .groupby("day_of_week")
        .agg(
            observation_days=("date", "size"),
            mean_admissions=("cohort_admissions", "mean"),
            median_admissions=("cohort_admissions", "median"),
            std_admissions=("cohort_admissions", "std"),
            mean_emergency=("emergency_admissions", "mean"),
            mean_opd=("opd_admissions", "mean"),
            mean_discharges=("cohort_discharges", "mean")
        )
        .reindex(WEEKDAY_ORDER)
        .round(3)
        .reset_index()
    )

    display(weekly_admission_summary)


    # Notebook cell 13
    weekend_summary = (
        eda_daily
        .groupby("is_weekend")
        .agg(
            observation_days=("date", "size"),
            mean_admissions=("cohort_admissions", "mean"),
            mean_emergency=("emergency_admissions", "mean"),
            mean_opd=("opd_admissions", "mean"),
            mean_discharges=("cohort_discharges", "mean")
        )
        .round(3)
        .reset_index()
    )

    weekend_summary["day_type"] = (
        weekend_summary["is_weekend"]
        .map({
            False: "Weekday",
            True: "Weekend"
        })
    )

    display(weekend_summary)


    # Notebook cell 14
    monthly_activity_summary = (
        eda_daily
        .groupby("year_month")
        .agg(
            observed_days=("date", "size"),
            total_admissions=("cohort_admissions", "sum"),
            total_discharges=("cohort_discharges", "sum"),
            mean_daily_admissions=("cohort_admissions", "mean"),
            mean_daily_emergency=("emergency_admissions", "mean"),
            mean_daily_opd=("opd_admissions", "mean")
        )
        .reset_index()
    )

    monthly_activity_summary["expected_days"] = (
        pd.to_datetime(
            monthly_activity_summary["year_month"] + "-01"
        ).dt.days_in_month
    )

    monthly_activity_summary["is_complete_month"] = (
        monthly_activity_summary["observed_days"]
        == monthly_activity_summary["expected_days"]
    )

    monthly_activity_summary = (
        monthly_activity_summary.round(3)
    )

    display(monthly_activity_summary)


    # Notebook cell 15
    seasonal_admission_summary = (
        eda_daily
        .groupby("month")
        .agg(
            observed_days=("date", "size"),
            observed_years=("year", "nunique"),
            mean_admissions=("cohort_admissions", "mean"),
            mean_emergency=("emergency_admissions", "mean"),
            mean_opd=("opd_admissions", "mean")
        )
        .round(3)
        .reset_index()
    )

    display(seasonal_admission_summary)

    print(
        "Seasonality findings are exploratory because "
        "the dataset contains limited annual cycles."
    )

    # Notebook cell 16
    admission_mix_summary = pd.DataFrame({
        "admission_class": [
            "Emergency",
            "OPD",
            "Ambiguous",
            "Unknown"
        ],
        "total_admissions": [
            eda_daily["emergency_admissions"].sum(),
            eda_daily["opd_admissions"].sum(),
            eda_daily["ambiguous_admissions"].sum(),
            eda_daily["unknown_admissions"].sum()
        ]
    })

    admission_mix_summary["percentage"] = (
        admission_mix_summary["total_admissions"]
        / admission_mix_summary["total_admissions"].sum()
        * 100
    ).round(3)

    assert (
        admission_mix_summary["total_admissions"].sum()
        == eda_daily["cohort_admissions"].sum()
    )

    display(admission_mix_summary)


    # Notebook cell 18
    warmup_records = []

    for dataset_name, dataset in [
        ("strict", eda_daily),
        ("extended", eda_extended)
    ]:

        strategies = {
            "no_warmup": dataset,
            "primary_30_day": dataset.loc[
                dataset["occupancy_forecast_eligible"]
            ],
            "conservative_98_day": dataset.loc[
                dataset["occupancy_conservative_eligible"]
            ]
        }

        for strategy, subset in strategies.items():

            occupancy = subset["estimated_eod_occupancy"]

            warmup_records.append({
                "dataset": dataset_name,
                "strategy": strategy,
                "observation_days": len(subset),
                "mean_occupancy": occupancy.mean(),
                "median_occupancy": occupancy.median(),
                "std_occupancy": occupancy.std(),
                "minimum_occupancy": occupancy.min(),
                "maximum_occupancy": occupancy.max(),
                "p95_occupancy": occupancy.quantile(0.95)
            })

    warmup_sensitivity_summary = (
        pd.DataFrame(warmup_records)
        .round(3)
    )

    display(warmup_sensitivity_summary)

    print("Warm-up sensitivity analysis completed.")

    # Notebook cell 19
    eda_occupancy = eda_daily.loc[
        eda_daily["occupancy_forecast_eligible"]
    ].copy()


    # Notebook cell 20
    AUTOCORRELATION_LAGS = range(1, 29)

    autocorrelation_records = []

    series_map = {
        "admissions": eda_daily["cohort_admissions"],
        "discharges": eda_daily["cohort_discharges"],
        "emergency": eda_daily["emergency_admissions"],
        "opd": eda_daily["opd_admissions"],
        "occupancy": eda_occupancy["estimated_eod_occupancy"]
    }

    for series_name, series in series_map.items():

        for lag in AUTOCORRELATION_LAGS:

            autocorrelation_records.append({
                "series": series_name,
                "lag_days": lag,
                "autocorrelation": series.autocorr(lag=lag)
            })

    autocorrelation_summary = pd.DataFrame(
        autocorrelation_records
    )

    display(
        autocorrelation_summary.loc[
            autocorrelation_summary["lag_days"].isin(
                [1, 2, 3, 7, 14, 28]
            )
        ].round(4)
    )


    # Notebook cell 21
    CORRELATION_COLUMNS = [
        "cohort_admissions",
        "cohort_discharges",
        "emergency_admissions",
        "opd_admissions",
        "estimated_eod_occupancy",
        "inclusive_bed_day_proxy"
    ]

    activity_correlation = (
        eda_occupancy[CORRELATION_COLUMNS]
        .corr()
        .round(4)
    )

    display(activity_correlation)

    print(
        "Contemporaneous correlations do not establish "
        "causality or future predictive availability."
    )

    # Notebook cell 22
    clinical_train_eda = clinical_df.loc[
        (clinical_df["admission_date"] <= TRAIN_END)
        & (clinical_df["discharge_date"] <= TRAIN_END)
    ].copy()

    clinical_pending_at_cutoff = clinical_df.loc[
        (clinical_df["admission_date"] <= TRAIN_END)
        & (clinical_df["discharge_date"] > TRAIN_END)
    ].copy()

    assert (
        clinical_train_eda["discharge_date"] <= TRAIN_END
    ).all()

    print("Complete clinical dataset:", clinical_df.shape)

    print(
        "Training-period completed stays:",
        clinical_train_eda.shape
    )

    print(
        "Stays with unavailable LOS labels at training cutoff:",
        len(clinical_pending_at_cutoff)
    )

    print("Clinical EDA cohort prepared.")

    # Notebook cell 23
    los = clinical_train_eda["calendar_los_days"]

    clinical_los_summary = pd.DataFrame({
        "metric": [
            "total_stays",
            "mean_los",
            "median_los",
            "std_los",
            "minimum_los",
            "maximum_los",
            "q1_los",
            "q3_los",
            "p90_los",
            "p95_los",
            "p99_los",
            "skewness",
            "stays_above_14_days",
            "stays_above_30_days",
            "stays_above_60_days"
        ],
        "value": [
            len(los),
            los.mean(),
            los.median(),
            los.std(),
            los.min(),
            los.max(),
            los.quantile(0.25),
            los.quantile(0.75),
            los.quantile(0.90),
            los.quantile(0.95),
            los.quantile(0.99),
            los.skew(),
            (los > 14).sum(),
            (los > 30).sum(),
            (los > 60).sum()
        ]
    })

    clinical_los_summary["value"] = (
        clinical_los_summary["value"].round(4)
    )

    display(clinical_los_summary)

    # Notebook cell 25
    clinical_admission_los_summary = (
        clinical_train_eda
        .groupby("admission_type", dropna=False)
        .agg(
            total_stays=("calendar_los_days", "size"),
            mean_los=("calendar_los_days", "mean"),
            median_los=("calendar_los_days", "median"),
            std_los=("calendar_los_days", "std"),
            maximum_los=("calendar_los_days", "max")
        )
        .round(3)
        .reset_index()
    )

    display(clinical_admission_los_summary)


    # Notebook cell 26
    AGE_BINS = [0, 18, 40, 60, 75, np.inf]

    AGE_LABELS = [
        "0-17",
        "18-39",
        "40-59",
        "60-74",
        "75+"
    ]

    clinical_train_eda["age_group"] = pd.cut(
        clinical_train_eda["age"],
        bins=AGE_BINS,
        labels=AGE_LABELS,
        right=False
    )

    age_los_summary = (
        clinical_train_eda
        .groupby("age_group", observed=True)
        .agg(
            total_stays=("calendar_los_days", "size"),
            mean_los=("calendar_los_days", "mean"),
            median_los=("calendar_los_days", "median"),
            std_los=("calendar_los_days", "std")
        )
        .round(3)
        .reset_index()
    )

    display(age_los_summary)


    # Notebook cell 27
    clinical_missing_summary = pd.DataFrame({
        "column": clinical_train_eda.columns,
        "missing_count": (
            clinical_train_eda.isna().sum().values
        ),
        "dtype": (
            clinical_train_eda.dtypes.astype(str).values
        )
    })

    clinical_missing_summary["missing_percentage"] = (
        clinical_missing_summary["missing_count"]
        / len(clinical_train_eda)
        * 100
    ).round(3)

    clinical_missing_summary = (
        clinical_missing_summary
        .sort_values(
            "missing_percentage",
            ascending=False
        )
        .reset_index(drop=True)
    )

    display(
        clinical_missing_summary.loc[
            clinical_missing_summary["missing_count"] > 0
        ]
    )

    missing_plot = clinical_missing_summary.loc[
        clinical_missing_summary["missing_count"] > 0
    ]

    print("No imputation has been performed.")

    # Notebook cell 29
    PRIMARY_CLINICAL_FEATURES = [
        "age",
        "gender",
        "residence",
        "admission_type"
    ]

    CLINICAL_METADATA = [
        "sno",
        "patient_id",
        "admission_date",
        "month_year",
        "admission_date_raw"
    ]

    LEAKAGE_COLUMNS = [
        "discharge_date",
        "discharge_date_raw",
        "los_days",
        "recorded_los_days",
        "calendar_los_days",
        "icu_days",
        "outcome"
    ]

    QUALITY_COLUMNS = [
        "date_resolution_status",
        "repeated_admission_identity",
        "conflicting_admission_identity"
    ]

    feature_records = []

    for column in clinical_df.columns:

        if column in PRIMARY_CLINICAL_FEATURES:
            status = "primary_predictor"
            reason = "Likely available at admission"

        elif column in CLINICAL_METADATA:
            status = "metadata_only"
            reason = "Identifier or calendar source"

        elif column in LEAKAGE_COLUMNS:
            status = "excluded"
            reason = "Target or post-admission information"

        elif column in QUALITY_COLUMNS:
            status = "excluded"
            reason = "Retrospective data quality information"

        else:
            status = "conditional"
            reason = "Admission-time availability unverified"

        feature_records.append({
            "column": column,
            "status": status,
            "reason": reason
        })

    clinical_feature_review = pd.DataFrame(
        feature_records
    )

    assert len(clinical_feature_review) == 63

    display(clinical_feature_review)

    display(
        clinical_feature_review["status"]
        .value_counts()
        .rename("feature_count")
    )

    print("Clinical predictor availability review completed.")

    # Notebook cell 30
    clinical_features = clinical_df[
        [
            "patient_id",
            "admission_date",
            "discharge_date",
            "calendar_los_days"
        ] + PRIMARY_CLINICAL_FEATURES
    ].copy()

    clinical_features["admission_weekday"] = (
        clinical_features["admission_date"].dt.dayofweek
    )

    clinical_features["admission_month"] = (
        clinical_features["admission_date"].dt.month
    )

    clinical_features["admission_is_weekend"] = (
        clinical_features["admission_weekday"] >= 5
    ).astype(int)

    CLINICAL_MODEL_FEATURES = (
        PRIMARY_CLINICAL_FEATURES
        + [
            "admission_weekday",
            "admission_month",
            "admission_is_weekend"
        ]
    )

    CLINICAL_TARGET = "calendar_los_days"

    assert len(CLINICAL_MODEL_FEATURES) == 7

    assert not (
        set(CLINICAL_MODEL_FEATURES)
        & set(LEAKAGE_COLUMNS)
    )

    assert len(clinical_features) == len(clinical_df)

    display(
        clinical_features[
            CLINICAL_MODEL_FEATURES
        ].head()
    )

    print("Clinical predictors:", CLINICAL_MODEL_FEATURES)
    print("Clinical target:", CLINICAL_TARGET)
    print("Clinical feature dataset:", clinical_features.shape)

    # Notebook cell 31
    clinical_features["partition"] = np.select(
        [
            (
                clinical_features["admission_date"]
                <= TRAIN_END
            )
            & (
                clinical_features["discharge_date"]
                <= TRAIN_END
            ),

            (
                clinical_features["admission_date"]
                <= TRAIN_END
            )
            & (
                clinical_features["discharge_date"]
                > TRAIN_END
            ),

            (
                clinical_features["admission_date"]
                >= VALIDATION_START
            )
            & (
                clinical_features["admission_date"]
                <= VALIDATION_END
            )
            & (
                clinical_features["discharge_date"]
                <= VALIDATION_END
            ),

            (
                clinical_features["admission_date"]
                >= VALIDATION_START
            )
            & (
                clinical_features["admission_date"]
                <= VALIDATION_END
            )
            & (
                clinical_features["discharge_date"]
                > VALIDATION_END
            ),

            (
                clinical_features["admission_date"]
                >= TEST_START
            )
        ],
        [
            "train",
            "train_label_pending",
            "validation",
            "validation_label_pending",
            "test"
        ],
        default="unassigned"
    )

    assert not (
        clinical_features["partition"] == "unassigned"
    ).any()

    clinical_partition_summary = (
        clinical_features
        .groupby("partition")
        .agg(
            total_stays=("patient_id", "size"),
            unique_patients=("patient_id", "nunique"),
            first_admission=("admission_date", "min"),
            last_admission=("admission_date", "max"),
            last_discharge=("discharge_date", "max")
        )
        .reset_index()
    )

    display(clinical_partition_summary)

    clinical_train = clinical_features.loc[
        clinical_features["partition"] == "train"
    ].copy()

    clinical_validation = clinical_features.loc[
        clinical_features["partition"] == "validation"
    ].copy()

    clinical_test = clinical_features.loc[
        clinical_features["partition"] == "test"
    ].copy()

    assert len(clinical_train) == 9185

    assert (
        clinical_train["discharge_date"] <= TRAIN_END
    ).all()

    assert (
        clinical_validation["discharge_date"]
        <= VALIDATION_END
    ).all()

    print("Clinical partitions prepared.")

    # Notebook cell 32
    train_patients = set(
        clinical_train["patient_id"]
    )

    validation_patients = set(
        clinical_validation["patient_id"]
    )

    test_patients = set(
        clinical_test["patient_id"]
    )

    clinical_patient_overlap = pd.DataFrame([
        {
            "comparison": "train_validation",
            "shared_patient_ids": len(
                train_patients & validation_patients
            )
        },
        {
            "comparison": "train_test",
            "shared_patient_ids": len(
                train_patients & test_patients
            )
        },
        {
            "comparison": "validation_test",
            "shared_patient_ids": len(
                validation_patients & test_patients
            )
        }
    ])

    clinical_features["seen_in_training"] = (
        clinical_features["patient_id"]
        .isin(train_patients)
    )

    display(clinical_patient_overlap)

    print(
        "Patient identifiers are retained only for "
        "partition auditing and sensitivity evaluation."
    )

    print(
        "They must not be supplied as model predictors."
    )

    # Notebook cell 34
    FORECAST_HORIZONS = [1, 3, 7]

    LAG_PERIODS = [1, 2, 3, 7, 14, 28]

    ROLLING_WINDOWS = [7, 14, 28]

    ADMISSION_HISTORY_COLUMNS = [
        "cohort_admissions",
        "emergency_admissions",
        "opd_admissions"
    ]

    OCCUPANCY_HISTORY_COLUMNS = [
        "cohort_admissions",
        "cohort_discharges",
        "emergency_admissions",
        "opd_admissions",
        "estimated_eod_occupancy"
    ]

    FORECAST_TASKS = {
        "admissions": {
            "target": "cohort_admissions",
            "history": ADMISSION_HISTORY_COLUMNS,
            "eligibility": "admission_forecast_eligible"
        },

        "occupancy": {
            "target": "estimated_eod_occupancy",
            "history": OCCUPANCY_HISTORY_COLUMNS,
            "eligibility": "occupancy_forecast_eligible"
        }
    }

    print("Forecast horizons:", FORECAST_HORIZONS)
    print("Lag periods:", LAG_PERIODS)
    print("Rolling windows:", ROLLING_WINDOWS)

    # Notebook cell 35
    def build_forecast_features(
        daily,
        task,
        horizon,
        eligibility_column=None
    ):

        config = FORECAST_TASKS[task]

        source = (
            daily.sort_values("date")
            .reset_index(drop=True)
            .copy()
        )

        target_column = config["target"]

        history_columns = config["history"]

        eligibility_column = (
            eligibility_column
            or config["eligibility"]
        )

        features = {
            "origin_date": source["date"],

            "target_date": (
                source["date"]
                + pd.to_timedelta(horizon, unit="D")
            )
        }

        predictor_names = []

        for column in history_columns:

            current_name = f"{column}_lag_0"

            features[current_name] = source[column]

            predictor_names.append(current_name)

            for lag in LAG_PERIODS:

                name = f"{column}_lag_{lag}"

                features[name] = source[column].shift(lag)

                predictor_names.append(name)

            for window in ROLLING_WINDOWS:

                rolling = source[column].rolling(
                    window=window,
                    min_periods=window
                )

                for statistic in ["mean", "std"]:

                    name = (
                        f"{column}_rolling_"
                        f"{statistic}_{window}"
                    )

                    features[name] = getattr(
                        rolling,
                        statistic
                    )()

                    predictor_names.append(name)

        result = pd.DataFrame(features)

        target_dates = result["target_date"]

        calendar_features = {
            "target_weekday": target_dates.dt.dayofweek,
            "target_month": target_dates.dt.month,
            "target_day_of_month": target_dates.dt.day,
            "target_is_weekend": (
                target_dates.dt.dayofweek >= 5
            ).astype(int),

            "target_weekday_sin": np.sin(
                2 * np.pi
                * target_dates.dt.dayofweek / 7
            ),

            "target_weekday_cos": np.cos(
                2 * np.pi
                * target_dates.dt.dayofweek / 7
            ),

            "target_month_sin": np.sin(
                2 * np.pi
                * (target_dates.dt.month - 1) / 12
            ),

            "target_month_cos": np.cos(
                2 * np.pi
                * (target_dates.dt.month - 1) / 12
            )
        }

        for name, values in calendar_features.items():

            result[name] = values

            predictor_names.append(name)

        result["target_value"] = (
            source[target_column].shift(-horizon)
        )

        history_span = max(
            max(LAG_PERIODS) + 1,
            max(ROLLING_WINDOWS)
        )

        eligible_history = (
            source[eligibility_column]
            .astype(int)
            .rolling(
                history_span,
                min_periods=history_span
            )
            .sum()
            .eq(history_span)
        )

        eligible_target = (
            source[eligibility_column]
            .shift(-horizon, fill_value=False)
            .astype(bool)
        )

        result = result.loc[
            eligible_history & eligible_target
        ].copy()

        result = result.dropna(
            subset=predictor_names + ["target_value"]
        )

        result["horizon_days"] = horizon

        return (
            result.reset_index(drop=True),
            predictor_names
        )


    print("Forecast feature function defined.")

    # Notebook cell 36
    forecast_datasets = {}

    forecast_feature_registry = {}

    for task in FORECAST_TASKS:

        for horizon in FORECAST_HORIZONS:

            key = f"{task}_{horizon}d"

            dataset, predictors = (
                build_forecast_features(
                    strict_daily,
                    task,
                    horizon
                )
            )

            forecast_datasets[key] = dataset

            forecast_feature_registry[key] = predictors

            print(
                key,
                "| shape:", dataset.shape,
                "| predictors:", len(predictors)
            )

    assert len(forecast_datasets) == 6

    print("All primary forecast datasets generated.")

    # Notebook cell 37
    sensitivity_forecast_datasets = {}

    for horizon in FORECAST_HORIZONS:

        conservative, _ = build_forecast_features(
            strict_daily,
            "occupancy",
            horizon,
            eligibility_column=(
                "occupancy_conservative_eligible"
            )
        )

        extended, _ = build_forecast_features(
            extended_daily,
            "occupancy",
            horizon
        )

        sensitivity_forecast_datasets[
            f"occupancy_conservative_{horizon}d"
        ] = conservative

        sensitivity_forecast_datasets[
            f"occupancy_extended_{horizon}d"
        ] = extended

    for key, dataset in (
        sensitivity_forecast_datasets.items()
    ):

        print(key, dataset.shape)

    assert len(sensitivity_forecast_datasets) == 6

    # Notebook cell 38
    def assign_forecast_partitions(dataset):

        result = dataset.copy()

        result["partition"] = np.select(
            [
                result["target_date"] <= TRAIN_END,

                (
                    result["origin_date"] >= TRAIN_END
                )
                & (
                    result["target_date"]
                    >= VALIDATION_START
                )
                & (
                    result["target_date"]
                    <= VALIDATION_END
                ),

                (
                    result["origin_date"]
                    >= VALIDATION_END
                )
                & (
                    result["target_date"] >= TEST_START
                )
                & (
                    result["target_date"] <= TEST_END
                )
            ],
            [
                "train",
                "validation",
                "test"
            ],
            default="boundary_excluded"
        )

        return result


    for collection in [
        forecast_datasets,
        sensitivity_forecast_datasets
    ]:

        for key in collection:

            collection[key] = assign_forecast_partitions(
                collection[key]
            )

    forecast_partition_records = []

    all_forecast_datasets = {
        **forecast_datasets,
        **sensitivity_forecast_datasets
    }

    for key, dataset in all_forecast_datasets.items():

        for partition, subset in dataset.groupby(
            "partition"
        ):

            forecast_partition_records.append({
                "dataset": key,
                "partition": partition,
                "rows": len(subset),
                "first_origin": subset["origin_date"].min(),
                "last_origin": subset["origin_date"].max(),
                "first_target": subset["target_date"].min(),
                "last_target": subset["target_date"].max()
            })

    forecast_partition_summary = pd.DataFrame(
        forecast_partition_records
    )

    display(forecast_partition_summary)

    # Notebook cell 39
    def validate_forecast_dataset(
        dataset,
        source,
        task,
        horizon,
        predictors,
        eligibility_column
    ):

        source = source.set_index("date")

        origins = pd.DatetimeIndex(
            dataset["origin_date"]
        )

        targets = pd.DatetimeIndex(
            dataset["target_date"]
        )

        assert dataset["origin_date"].is_unique

        assert dataset["origin_date"].is_monotonic_increasing

        assert (
            targets - origins
            == pd.Timedelta(days=horizon)
        ).all()

        assert dataset[predictors].notna().all().all()

        assert np.isfinite(
            dataset[predictors].to_numpy(dtype=float)
        ).all()

        assert not (
            set(predictors)
            & {
                "target_value",
                "partition",
                "origin_date",
                "target_date",
                "horizon_days"
            }
        )

        target_column = FORECAST_TASKS[task]["target"]

        np.testing.assert_allclose(
            dataset["target_value"].to_numpy(),
            source.loc[targets, target_column].to_numpy()
        )

        assert source.loc[
            targets,
            eligibility_column
        ].all()

        for column in FORECAST_TASKS[task]["history"]:

            for lag in [0] + LAG_PERIODS:

                historical_dates = (
                    origins - pd.Timedelta(days=lag)
                )

                expected = source.loc[
                    historical_dates,
                    column
                ].to_numpy()

                np.testing.assert_allclose(
                    dataset[
                        f"{column}_lag_{lag}"
                    ].to_numpy(),
                    expected
                )

                assert source.loc[
                    historical_dates,
                    eligibility_column
                ].all()

            for window in ROLLING_WINDOWS:

                rolling = source[column].rolling(
                    window,
                    min_periods=window
                )

                for statistic in ["mean", "std"]:

                    expected = getattr(
                        rolling,
                        statistic
                    )().loc[origins].to_numpy()

                    np.testing.assert_allclose(
                        dataset[
                            f"{column}_rolling_"
                            f"{statistic}_{window}"
                        ].to_numpy(),
                        expected
                    )

                for offset in range(window):

                    dates = (
                        origins
                        - pd.Timedelta(days=offset)
                    )

                    assert source.loc[
                        dates,
                        eligibility_column
                    ].all()

        train = dataset.loc[
            dataset["partition"] == "train"
        ]

        validation = dataset.loc[
            dataset["partition"] == "validation"
        ]

        test = dataset.loc[
            dataset["partition"] == "test"
        ]

        assert len(train) > 0
        assert len(validation) > 0
        assert len(test) > 0

        assert (
            train["target_date"] <= TRAIN_END
        ).all()

        assert (
            validation["origin_date"] >= TRAIN_END
        ).all()

        assert (
            validation["target_date"] <= VALIDATION_END
        ).all()

        assert (
            test["origin_date"] >= VALIDATION_END
        ).all()

        assert (
            test["target_date"] <= TEST_END
        ).all()

        return True


    forecast_validation_records = []

    for key, dataset in all_forecast_datasets.items():

        task = key.split("_")[0]

        horizon = int(
            key.split("_")[-1].replace("d", "")
        )

        predictors = forecast_feature_registry[
            f"{task}_{horizon}d"
        ]

        source = (
            extended_daily
            if "extended" in key
            else strict_daily
        )

        eligibility = (
            "occupancy_conservative_eligible"
            if "conservative" in key
            else FORECAST_TASKS[task]["eligibility"]
        )

        passed = validate_forecast_dataset(
            dataset,
            source,
            task,
            horizon,
            predictors,
            eligibility
        )

        forecast_validation_records.append({
            "dataset": key,
            "rows": len(dataset),
            "predictors": len(predictors),
            "validation_passed": passed
        })

    forecast_leakage_validation = pd.DataFrame(
        forecast_validation_records
    )

    display(forecast_leakage_validation)

    assert forecast_leakage_validation[
        "validation_passed"
    ].all()

    print("ALL FORECAST LEAKAGE CHECKS PASSED.")

    # Notebook cell 40
    assert len(CLINICAL_MODEL_FEATURES) == 7

    assert clinical_features[
        CLINICAL_TARGET
    ].notna().all()

    assert (
        clinical_features[CLINICAL_TARGET] > 0
    ).all()

    assert clinical_features[
        CLINICAL_MODEL_FEATURES
    ].notna().all().all()

    assert clinical_features[
        "admission_weekday"
    ].between(0, 6).all()

    assert clinical_features[
        "admission_month"
    ].between(1, 12).all()

    assert not (
        set(CLINICAL_MODEL_FEATURES)
        & {
            "patient_id",
            "discharge_date",
            "calendar_los_days",
            "seen_in_training",
            "partition"
        }
    )

    clinical_validation_report = pd.DataFrame({
        "check": [
            "primary_predictor_count",
            "missing_targets",
            "non_positive_targets",
            "missing_primary_predictors",
            "unassigned_partitions",
            "training_label_cutoff_violations",
            "validation_label_cutoff_violations"
        ],

        "value": [
            len(CLINICAL_MODEL_FEATURES),

            clinical_features[
                CLINICAL_TARGET
            ].isna().sum(),

            (
                clinical_features[CLINICAL_TARGET] <= 0
            ).sum(),

            clinical_features[
                CLINICAL_MODEL_FEATURES
            ].isna().sum().sum(),

            (
                clinical_features["partition"]
                == "unassigned"
            ).sum(),

            (
                clinical_train["discharge_date"]
                > TRAIN_END
            ).sum(),

            (
                clinical_validation["discharge_date"]
                > VALIDATION_END
            ).sum()
        ]
    })

    display(clinical_validation_report)

    print("ALL CLINICAL FEATURE CHECKS PASSED.")

    # Notebook cell 41
    feature_registry_records = []

    for key, predictors in (
        forecast_feature_registry.items()
    ):

        for feature in predictors:

            feature_registry_records.append({
                "model_dataset": key,
                "feature": feature,
                "role": "predictor"
            })

        feature_registry_records.append({
            "model_dataset": key,
            "feature": "target_value",
            "role": "target"
        })

    for feature in CLINICAL_MODEL_FEATURES:

        feature_registry_records.append({
            "model_dataset": "clinical_los",
            "feature": feature,
            "role": "predictor"
        })

    feature_registry_records.append({
        "model_dataset": "clinical_los",
        "feature": CLINICAL_TARGET,
        "role": "target"
    })

    model_feature_registry = pd.DataFrame(
        feature_registry_records
    )

    display(
        model_feature_registry
        .groupby(["model_dataset", "role"])
        .size()
        .rename("feature_count")
        .reset_index()
    )

    print("Model feature registry prepared.")

    # Notebook cell 42
    day4_datasets = {
        "hdhi_los_model_ready.csv": clinical_features
    }

    for key, dataset in all_forecast_datasets.items():

        filename = f"hdhi_forecast_{key}.csv"

        day4_datasets[filename] = dataset

    day4_export_records = []

    for filename, dataset in day4_datasets.items():

        path = PROCESSED_DIR / filename

        dataset.to_csv(
            path,
            index=False,
            date_format="%Y-%m-%d"
        )

        day4_export_records.append({
            "filename": filename,
            "rows": dataset.shape[0],
            "columns": dataset.shape[1],
            "file_size_kb": round(
                path.stat().st_size / 1024,
                2
            )
        })

    day4_export_summary = pd.DataFrame(
        day4_export_records
    )

    assert len(day4_datasets) == 13

    display(day4_export_summary)

    print("All 13 Day 4 datasets exported.")

    # Notebook cell 43
    day4_verification_records = []

    for filename, original in day4_datasets.items():

        path = PROCESSED_DIR / filename

        read_options = {}

        if "patient_id" in original.columns:

            read_options["dtype"] = {
                "patient_id": "string"
            }

        reloaded = pd.read_csv(
            path,
            float_precision="round_trip",
            **read_options
        )

        for column in original.columns:

            if pd.api.types.is_datetime64_any_dtype(
                original[column]
            ):

                reloaded[column] = pd.to_datetime(
                    reloaded[column]
                )

        assert original.shape == reloaded.shape

        assert (
            original.columns.tolist()
            == reloaded.columns.tolist()
        )

        pd.testing.assert_frame_equal(
            original.reset_index(drop=True),
            reloaded.reset_index(drop=True),
            check_dtype=False,
            check_exact=True
        )

        day4_verification_records.append({
            "filename": filename,
            "shape_verified": True,
            "columns_verified": True,
            "values_verified": True
        })

    day4_export_verification = pd.DataFrame(
        day4_verification_records
    )

    display(day4_export_verification)

    print("ALL DAY 4 EXPORT CHECKS PASSED.")

    # Notebook cell 44
    day4_summary = pd.DataFrame({
        "metric": [
            "observation_days",
            "training_calendar_days",
            "validation_calendar_days",
            "test_calendar_days",
            "clinical_total_stays",
            "clinical_training_stays",
            "clinical_validation_stays",
            "clinical_test_stays",
            "clinical_training_labels_pending",
            "clinical_primary_predictors",
            "training_mean_los",
            "training_median_los",
            "primary_forecast_datasets",
            "sensitivity_forecast_datasets",
            "total_exported_datasets"
        ],

        "value": [
            len(strict_daily),

            temporal_split_summary.iloc[0][
                "calendar_days"
            ],

            temporal_split_summary.iloc[1][
                "calendar_days"
            ],

            temporal_split_summary.iloc[2][
                "calendar_days"
            ],

            len(clinical_features),
            len(clinical_train),
            len(clinical_validation),
            len(clinical_test),
            len(clinical_pending_at_cutoff),
            len(CLINICAL_MODEL_FEATURES),

            round(
                clinical_train[CLINICAL_TARGET].mean(),
                4
            ),

            clinical_train[CLINICAL_TARGET].median(),

            len(forecast_datasets),
            len(sensitivity_forecast_datasets),
            len(day4_datasets)
        ]
    })

    display(day4_summary)

    # Notebook cell 45
    day4_reports = {
        "day4_summary.csv":
            day4_summary,

        "hdhi_temporal_split_summary.csv":
            temporal_split_summary,

        "hdhi_training_activity_statistics.csv":
            training_activity_statistics,

        "hdhi_weekly_admission_summary.csv":
            weekly_admission_summary,

        "hdhi_weekend_summary.csv":
            weekend_summary,

        "hdhi_monthly_activity_summary.csv":
            monthly_activity_summary,

        "hdhi_seasonal_admission_summary.csv":
            seasonal_admission_summary,

        "hdhi_training_admission_mix.csv":
            admission_mix_summary,

        "hdhi_warmup_sensitivity_summary.csv":
            warmup_sensitivity_summary,

        "hdhi_autocorrelation_summary.csv":
            autocorrelation_summary,

        "hdhi_activity_correlation.csv":
            activity_correlation.reset_index(),

        "hdhi_clinical_los_summary.csv":
            clinical_los_summary,

        "hdhi_clinical_admission_los_summary.csv":
            clinical_admission_los_summary,

        "hdhi_age_los_summary.csv":
            age_los_summary,

        "hdhi_clinical_missing_summary.csv":
            clinical_missing_summary,

        "hdhi_clinical_feature_review.csv":
            clinical_feature_review,

        "hdhi_clinical_partition_summary.csv":
            clinical_partition_summary,

        "hdhi_clinical_patient_overlap.csv":
            clinical_patient_overlap,

        "hdhi_forecast_partition_summary.csv":
            forecast_partition_summary,

        "hdhi_forecast_leakage_validation.csv":
            forecast_leakage_validation,

        "hdhi_clinical_feature_validation.csv":
            clinical_validation_report,

        "hdhi_model_feature_registry.csv":
            model_feature_registry,

        "hdhi_day4_export_summary.csv":
            day4_export_summary,

        "hdhi_day4_export_verification.csv":
            day4_export_verification
    }

    for filename, report in day4_reports.items():

        report.to_csv(
            REPORT_DIR / filename,
            index=False,
            date_format="%Y-%m-%d"
        )

        print("EXPORTED:", filename)

    assert len(day4_reports) == 24

    print("\nTotal aggregate reports:", len(day4_reports))
    print("ALL DAY 4 REPORTS EXPORTED.")

    return day4_summary

def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=root / "data/processed/hdhi")
    parser.add_argument("--processed-dir", type=Path, default=root / "data/processed/hdhi")
    parser.add_argument("--report-dir", type=Path, default=root / "reports/hdhi")
    args = parser.parse_args()
    run_feature_engineering(args.input_dir, args.processed_dir, args.report_dir)

if __name__ == "__main__":
    main()
