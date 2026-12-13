"""Reconstruct HDHI daily activity from Day 2 cleaned datasets.
Derived from notebook 10; snapshot-specific validation assertions retained.
"""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np


def display(value):
    print(value.to_string() if hasattr(value, "to_string") else value)


def run_activity(input_dir, processed_dir, report_dir):
    INPUT_DIR = Path(input_dir)
    PROCESSED_DIR = Path(processed_dir)
    REPORT_DIR = Path(report_dir)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Notebook cell 4
    # Define input dataset paths

    strict_flow_path = INPUT_DIR / "hdhi_patient_flow.csv"

    extended_flow_path = (
        INPUT_DIR / "hdhi_extended_patient_flow.csv"
    )

    strict_master_path = (
        INPUT_DIR / "hdhi_strict_cleaned.csv"
    )

    extended_master_path = (
        INPUT_DIR / "hdhi_extended_cleaned.csv"
    )

    # Load patient-flow datasets

    strict_flow = pd.read_csv(
        strict_flow_path,
        parse_dates=["admission_date", "discharge_date"]
    )

    extended_flow = pd.read_csv(
        extended_flow_path,
        parse_dates=["admission_date", "discharge_date"]
    )

    # Load cleaned master datasets

    strict_master = pd.read_csv(
        strict_master_path,
        parse_dates=["admission_date", "discharge_date"]
    )

    extended_master = pd.read_csv(
        extended_master_path,
        parse_dates=["admission_date", "discharge_date"]
    )

    # Verify successful loading

    print("All required datasets loaded successfully.")

    print("\nStrict patient-flow:", strict_flow.shape)
    print("Extended patient-flow:", extended_flow.shape)
    print("Strict cleaned master:", strict_master.shape)
    print("Extended cleaned master:", extended_master.shape)

    # Notebook cell 5
    # Inspect patient-flow dataset structure

    print("Strict patient-flow columns:")

    for column in strict_flow.columns:
        print("-", column)

    print("\nStrict patient-flow data types:")

    display(
        strict_flow.dtypes.to_frame(
            name="data_type"
        )
    )

    print("\nExtended patient-flow data types:")

    display(
        extended_flow.dtypes.to_frame(
            name="data_type"
        )
    )

    # Verify required patient-flow columns

    required_flow_columns = {
        "patient_id",
        "admission_date",
        "discharge_date",
        "calendar_los_days"
    }

    assert required_flow_columns.issubset(strict_flow.columns)

    assert required_flow_columns.issubset(extended_flow.columns)

    print("\nAll required patient-flow columns verified.")

    # Notebook cell 6
    # Define provisional admission identity

    IDENTITY_COLUMNS = [
        "patient_id",
        "admission_date",
        "discharge_date"
    ]

    # Define input validation function

    def validate_patient_flow(df, dataset_name):

        calculated_los = (
            df["discharge_date"] - df["admission_date"]
        ).dt.days + 1

        validation = {
            "dataset": dataset_name,
            "total_records": len(df),

            "missing_patient_ids": int(
                df["patient_id"].isna().sum()
            ),

            "missing_admission_dates": int(
                df["admission_date"].isna().sum()
            ),

            "missing_discharge_dates": int(
                df["discharge_date"].isna().sum()
            ),

            "missing_los_values": int(
                df["calendar_los_days"].isna().sum()
            ),

            "chronology_errors": int(
                (
                    df["discharge_date"] <
                    df["admission_date"]
                ).sum()
            ),

            "non_positive_los": int(
                (df["calendar_los_days"] <= 0).sum()
            ),

            "non_integer_los": int(
                (df["calendar_los_days"].dropna() % 1 != 0).sum()
            ),

            "calendar_los_mismatches": int(
                (
                    calculated_los !=
                    df["calendar_los_days"]
                ).sum()
            ),

            "duplicate_admission_identities": int(
                df.duplicated(
                    subset=IDENTITY_COLUMNS
                ).sum()
            )
        }

        return validation


    # Validate both patient-flow datasets

    input_validation = pd.DataFrame([
        validate_patient_flow(
            strict_flow,
            "strict_patient_flow"
        ),

        validate_patient_flow(
            extended_flow,
            "extended_patient_flow"
        )
    ])

    display(input_validation.T)

    # Define critical validation metrics

    critical_metrics = [
        column
        for column in input_validation.columns
        if column not in ["dataset", "total_records"]
    ]

    # Ensure all critical checks pass

    assert (
        input_validation[critical_metrics] == 0
    ).all().all(), "Input data validation failed."

    print("\nAll critical input validation checks passed.")

    # Notebook cell 7
    # Define comparison columns

    comparison_columns = (
        IDENTITY_COLUMNS + ["calendar_los_days"]
    )

    # Compare strict and extended datasets

    flow_comparison = strict_flow[
        comparison_columns
    ].merge(
        extended_flow[comparison_columns],
        on=comparison_columns,
        how="outer",
        indicator=True,
        validate="one_to_one"
    )

    # Count matching and additional records

    common_records = int(
        (flow_comparison["_merge"] == "both").sum()
    )

    strict_only_records = int(
        (flow_comparison["_merge"] == "left_only").sum()
    )

    extended_only_records = int(
        (flow_comparison["_merge"] == "right_only").sum()
    )

    # Create comparison summary

    flow_consistency_summary = pd.DataFrame({
        "metric": [
            "strict_records",
            "extended_records",
            "common_records",
            "strict_only_records",
            "extended_only_records"
        ],

        "value": [
            len(strict_flow),
            len(extended_flow),
            common_records,
            strict_only_records,
            extended_only_records
        ]
    })

    display(flow_consistency_summary)

    # Validate dataset relationship

    assert strict_only_records == 0

    assert common_records == len(strict_flow)

    assert extended_only_records == 32

    print("\nStrict and extended dataset consistency verified.")

    # Notebook cell 8
    # Define temporal coverage function

    def summarize_temporal_coverage(df, dataset_name):

        first_admission = df["admission_date"].min()

        last_admission = df["admission_date"].max()

        first_discharge = df["discharge_date"].min()

        last_discharge = df["discharge_date"].max()

        admission_window_days = (
            last_admission - first_admission
        ).days + 1

        reconstruction_window_days = (
            last_discharge - first_admission
        ).days + 1

        return {
            "dataset": dataset_name,
            "first_admission": first_admission,
            "last_admission": last_admission,
            "first_discharge": first_discharge,
            "last_discharge": last_discharge,
            "admission_window_days": admission_window_days,
            "reconstruction_window_days": reconstruction_window_days
        }


    # Summarize temporal coverage

    temporal_coverage = pd.DataFrame([
        summarize_temporal_coverage(
            strict_flow,
            "strict_patient_flow"
        ),

        summarize_temporal_coverage(
            extended_flow,
            "extended_patient_flow"
        )
    ])

    display(temporal_coverage.T)

    print("\nTemporal coverage analysis completed.")

    # Notebook cell 10
    # Define primary admission observation period

    OBSERVATION_START = pd.Timestamp("2017-04-01")

    OBSERVATION_END = pd.Timestamp("2019-03-31")

    # Define full cohort reconstruction period

    RECONSTRUCTION_START = OBSERVATION_START

    RECONSTRUCTION_END = max(
        strict_flow["discharge_date"].max(),
        extended_flow["discharge_date"].max()
    )

    # Validate admission coverage

    for dataset_name, dataset in [
        ("strict", strict_flow),
        ("extended", extended_flow)
    ]:

        assert dataset["admission_date"].between(
            OBSERVATION_START,
            OBSERVATION_END
        ).all(), (
            f"Admissions outside observation period: "
            f"{dataset_name}"
        )

    # Calculate window durations

    observation_days = (
        OBSERVATION_END - OBSERVATION_START
    ).days + 1

    reconstruction_days = (
        RECONSTRUCTION_END - RECONSTRUCTION_START
    ).days + 1

    # Validate observation duration

    assert observation_days == 730

    # Display configured windows

    print("PRIMARY OBSERVATION WINDOW")

    print("Start:", OBSERVATION_START.date())
    print("End:", OBSERVATION_END.date())
    print("Total days:", observation_days)

    print("\nFULL COHORT RECONSTRUCTION WINDOW")

    print("Start:", RECONSTRUCTION_START.date())
    print("End:", RECONSTRUCTION_END.date())
    print("Total days:", reconstruction_days)

    print("\nPost-observation follow-up days:",
          reconstruction_days - observation_days)

    print("\nObservation windows configured successfully.")

    # Notebook cell 11
    # Construct complete reconstruction calendar

    calendar_index = pd.date_range(
        start=RECONSTRUCTION_START,
        end=RECONSTRUCTION_END,
        freq="D",
        name="date"
    )

    # Create hospital activity calendar

    hospital_calendar = pd.DataFrame({
        "date": calendar_index
    })

    # Identify primary observation period

    hospital_calendar["is_observation_period"] = (
        hospital_calendar["date"].between(
            OBSERVATION_START,
            OBSERVATION_END
        )
    )

    # Identify post-observation follow-up period

    hospital_calendar["is_followup_period"] = (
        hospital_calendar["date"] > OBSERVATION_END
    )

    # Validate calendar construction

    assert len(hospital_calendar) == reconstruction_days

    assert hospital_calendar["date"].is_unique

    assert hospital_calendar["date"].is_monotonic_increasing

    assert (
        hospital_calendar["date"]
        .diff()
        .dropna()
        .eq(pd.Timedelta(days=1))
    ).all()

    assert hospital_calendar[
        "is_observation_period"
    ].sum() == observation_days

    assert (
        hospital_calendar["is_observation_period"] ^
        hospital_calendar["is_followup_period"]
    ).all()

    # Display calendar summary

    print("Hospital calendar created successfully.")

    print("\nCalendar shape:", hospital_calendar.shape)

    print(
        "Observation days:",
        hospital_calendar["is_observation_period"].sum()
    )

    print(
        "Follow-up days:",
        hospital_calendar["is_followup_period"].sum()
    )

    print("\nFirst five calendar dates:")

    display(hospital_calendar.head())

    print("\nLast five calendar dates:")

    display(hospital_calendar.tail())

    print("\nAll calendar validation checks passed.")

    # Notebook cell 12
    # Define reusable daily event counting function

    def calculate_daily_event_counts(
        df,
        date_column,
        calendar,
        output_name
    ):

        daily_counts = (
            df.groupby(date_column)
            .size()
            .reindex(calendar, fill_value=0)
            .astype("int64")
        )

        daily_counts.name = output_name

        return daily_counts


    # Calculate strict daily admissions

    strict_daily_admissions = (
        calculate_daily_event_counts(
            strict_flow,
            "admission_date",
            calendar_index,
            "strict_cohort_admissions"
        )
    )

    # Calculate extended daily admissions

    extended_daily_admissions = (
        calculate_daily_event_counts(
            extended_flow,
            "admission_date",
            calendar_index,
            "extended_cohort_admissions"
        )
    )

    # Validate admission totals

    assert strict_daily_admissions.sum() == len(
        strict_flow
    )

    assert extended_daily_admissions.sum() == len(
        extended_flow
    )

    assert (strict_daily_admissions >= 0).all()

    assert (extended_daily_admissions >= 0).all()

    assert (
        extended_daily_admissions >=
        strict_daily_admissions
    ).all()

    # Display results

    print("Daily admission counts calculated.")

    print(
        "\nStrict total admissions:",
        strict_daily_admissions.sum()
    )

    print(
        "Extended total admissions:",
        extended_daily_admissions.sum()
    )

    print("\nFirst ten strict daily admission counts:")

    display(strict_daily_admissions.head(10))

    print("\nAll admission count checks passed.")

    # Notebook cell 13
    # Select primary observation window

    strict_observed_admissions = (
        strict_daily_admissions.loc[
            OBSERVATION_START:OBSERVATION_END
        ]
    )

    extended_observed_admissions = (
        extended_daily_admissions.loc[
            OBSERVATION_START:OBSERVATION_END
        ]
    )

    # Define admission statistics function

    def summarize_daily_admissions(
        daily_admissions,
        dataset_name
    ):

        return {
            "dataset": dataset_name,

            "observation_days": len(
                daily_admissions
            ),

            "total_admissions": int(
                daily_admissions.sum()
            ),

            "mean_daily_admissions": round(
                daily_admissions.mean(), 2
            ),

            "median_daily_admissions": float(
                daily_admissions.median()
            ),

            "std_daily_admissions": round(
                daily_admissions.std(), 2
            ),

            "minimum_daily_admissions": int(
                daily_admissions.min()
            ),

            "maximum_daily_admissions": int(
                daily_admissions.max()
            ),

            "zero_admission_days": int(
                (daily_admissions == 0).sum()
            ),

            "peak_admission_date": (
                daily_admissions.idxmax().date()
            )
        }


    # Generate admission statistics

    admission_statistics = pd.DataFrame([

        summarize_daily_admissions(
            strict_observed_admissions,
            "strict"
        ),

        summarize_daily_admissions(
            extended_observed_admissions,
            "extended"
        )

    ])

    display(admission_statistics.T)

    print("\nDaily admission statistics generated.")

    # Notebook cell 14
    # Calculate strict daily discharges

    strict_daily_discharges = (
        calculate_daily_event_counts(
            strict_flow,
            "discharge_date",
            calendar_index,
            "strict_cohort_discharges"
        )
    )

    # Calculate extended daily discharges

    extended_daily_discharges = (
        calculate_daily_event_counts(
            extended_flow,
            "discharge_date",
            calendar_index,
            "extended_cohort_discharges"
        )
    )

    # Validate discharge totals

    assert strict_daily_discharges.sum() == len(
        strict_flow
    )

    assert extended_daily_discharges.sum() == len(
        extended_flow
    )

    assert (strict_daily_discharges >= 0).all()

    assert (extended_daily_discharges >= 0).all()

    assert (
        extended_daily_discharges >=
        strict_daily_discharges
    ).all()

    # Display results

    print("Daily discharge counts calculated.")

    print(
        "\nStrict total discharges:",
        strict_daily_discharges.sum()
    )

    print(
        "Extended total discharges:",
        extended_daily_discharges.sum()
    )

    print("\nFirst ten strict daily discharge counts:")

    display(strict_daily_discharges.head(10))

    print("\nAll discharge count checks passed.")

    # Notebook cell 15
    # Define cohort activity summary function

    def summarize_cohort_activity(
        admissions,
        discharges,
        dataset_name
    ):

        observation_mask = (
            admissions.index <= OBSERVATION_END
        )

        followup_mask = (
            admissions.index > OBSERVATION_END
        )

        return {
            "dataset": dataset_name,

            "total_cohort_admissions": int(
                admissions.sum()
            ),

            "total_cohort_discharges": int(
                discharges.sum()
            ),

            "observation_admissions": int(
                admissions.loc[observation_mask].sum()
            ),

            "observation_discharges": int(
                discharges.loc[observation_mask].sum()
            ),

            "followup_cohort_admissions": int(
                admissions.loc[followup_mask].sum()
            ),

            "followup_cohort_discharges": int(
                discharges.loc[followup_mask].sum()
            ),

            "remaining_stays_at_observation_end": int(
                admissions.loc[observation_mask].sum()
                -
                discharges.loc[observation_mask].sum()
            )
        }


    # Generate cohort activity summary

    cohort_activity_summary = pd.DataFrame([

        summarize_cohort_activity(
            strict_daily_admissions,
            strict_daily_discharges,
            "strict"
        ),

        summarize_cohort_activity(
            extended_daily_admissions,
            extended_daily_discharges,
            "extended"
        )

    ])

    display(cohort_activity_summary.T)

    # Validate cohort follow-up consistency

    assert (
        cohort_activity_summary[
            "followup_cohort_admissions"
        ] == 0
    ).all()

    assert (
        cohort_activity_summary[
            "remaining_stays_at_observation_end"
        ]
        ==
        cohort_activity_summary[
            "followup_cohort_discharges"
        ]
    ).all()

    assert (
        cohort_activity_summary[
            "remaining_stays_at_observation_end"
        ] >= 0
    ).all()

    print("\nCohort activity validation passed.")

    # Notebook cell 16
    # Create strict hospital activity dataset

    strict_daily_activity = hospital_calendar.copy()

    strict_daily_activity["cohort_admissions"] = (
        strict_daily_admissions.to_numpy()
    )

    strict_daily_activity["cohort_discharges"] = (
        strict_daily_discharges.to_numpy()
    )

    # Create extended hospital activity dataset

    extended_daily_activity = hospital_calendar.copy()

    extended_daily_activity["cohort_admissions"] = (
        extended_daily_admissions.to_numpy()
    )

    extended_daily_activity["cohort_discharges"] = (
        extended_daily_discharges.to_numpy()
    )

    # Validate initial activity datasets

    for dataset_name, activity in [

        ("strict", strict_daily_activity),

        ("extended", extended_daily_activity)

    ]:

        assert len(activity) == reconstruction_days

        assert activity["date"].is_unique

        assert pd.DatetimeIndex(
            activity["date"]
        ).equals(calendar_index)

        assert activity[
            ["cohort_admissions", "cohort_discharges"]
        ].notna().all().all()

        print(
            f"{dataset_name.capitalize()} "
            f"daily activity shape: {activity.shape}"
        )

    # Display initial strict activity

    print("\nStrict daily hospital activity:")

    display(strict_daily_activity.head(10))

    print("\nFinal ten reconstruction days:")

    display(strict_daily_activity.tail(10))

    print("\nInitial hospital activity datasets created.")

    # Notebook cell 17
    # Verify required master dataset columns

    required_master_columns = set(
        IDENTITY_COLUMNS + ["admission_type"]
    )

    for dataset_name, master in [
        ("strict", strict_master),
        ("extended", extended_master)
    ]:

        assert required_master_columns.issubset(
            master.columns
        ), f"Required columns missing: {dataset_name}"

        print(f"\n{dataset_name.upper()} MASTER DATASET")

        print("Total records:", len(master))

        print(
            "Missing admission types:",
            master["admission_type"].isna().sum()
        )

        print("\nAdmission type distribution:")

        display(
            master["admission_type"]
            .value_counts(dropna=False)
            .to_frame("record_count")
        )

    print("\nAdmission type availability verified.")

    # Notebook cell 19
    # Define admission classification function

    def classify_admission_type(values):

        normalized = (
            values.astype("string")
            .str.strip()
            .str.upper()
        )

        valid_types = set(
            normalized.dropna().tolist()
        )

        # Conflicting emergency and OPD records

        if {"E", "O"}.issubset(valid_types):
            return "Ambiguous"

        # Missing or unexpected admission types

        if normalized.isna().any():
            return "Unknown"

        if not valid_types.issubset({"E", "O"}):
            return "Unknown"

        # Consistent admission classifications

        if valid_types == {"E"}:
            return "Emergency"

        if valid_types == {"O"}:
            return "OPD"

        return "Unknown"


    # Define stay-level classification reconstruction

    def reconstruct_admission_types(
        master,
        flow,
        dataset_name
    ):

        classified_types = (
            master.groupby(
                IDENTITY_COLUMNS,
                dropna=False
            )["admission_type"]
            .agg(classify_admission_type)
            .reset_index(
                name="admission_class"
            )
        )

        classified_flow = flow.merge(
            classified_types,
            on=IDENTITY_COLUMNS,
            how="left",
            validate="one_to_one",
            indicator=True
        )

        # Verify all stays matched master records

        assert (
            classified_flow["_merge"] == "both"
        ).all(), f"Unmatched identities: {dataset_name}"

        classified_flow = classified_flow.drop(
            columns="_merge"
        )

        # Verify classification completeness

        assert len(classified_flow) == len(flow)

        assert classified_flow[
            "admission_class"
        ].notna().all()

        assert classified_flow[
            "admission_class"
        ].isin([
            "Emergency",
            "OPD",
            "Ambiguous",
            "Unknown"
        ]).all()

        return classified_flow


    # Reconstruct strict admission classifications

    strict_classified_flow = reconstruct_admission_types(
        strict_master,
        strict_flow,
        "strict"
    )

    # Reconstruct extended admission classifications

    extended_classified_flow = reconstruct_admission_types(
        extended_master,
        extended_flow,
        "extended"
    )

    print("Admission classification completed.")

    print(
        "\nStrict classified flow:",
        strict_classified_flow.shape
    )

    print(
        "Extended classified flow:",
        extended_classified_flow.shape
    )

    print("\nAll classification checks passed.")

    # Notebook cell 20
    # Define admission classification categories

    ADMISSION_CLASSES = [
        "Emergency",
        "OPD",
        "Ambiguous",
        "Unknown"
    ]

    # Calculate classification counts

    strict_class_counts = (
        strict_classified_flow["admission_class"]
        .value_counts()
        .reindex(ADMISSION_CLASSES, fill_value=0)
    )

    extended_class_counts = (
        extended_classified_flow["admission_class"]
        .value_counts()
        .reindex(ADMISSION_CLASSES, fill_value=0)
    )

    # Construct classification summary

    admission_type_summary = pd.DataFrame({

        "admission_class": ADMISSION_CLASSES,

        "strict_count":
            strict_class_counts.to_numpy(),

        "extended_count":
            extended_class_counts.to_numpy()
    })

    # Calculate percentages

    admission_type_summary["strict_percentage"] = (
        admission_type_summary["strict_count"]
        / len(strict_flow) * 100
    ).round(2)

    admission_type_summary["extended_percentage"] = (
        admission_type_summary["extended_count"]
        / len(extended_flow) * 100
    ).round(2)

    # Validate classification totals

    assert (
        admission_type_summary["strict_count"].sum()
        == len(strict_flow)
    )

    assert (
        admission_type_summary["extended_count"].sum()
        == len(extended_flow)
    )

    display(admission_type_summary)

    print("\nAdmission classification totals verified.")

    # Notebook cell 21
    # Define daily admission classification function

    def add_daily_admission_types(
        activity,
        classified_flow,
        dataset_name
    ):

        activity = activity.copy()

        daily_types = (
            classified_flow.groupby([
                "admission_date",
                "admission_class"
            ])
            .size()
            .unstack(fill_value=0)
            .reindex(
                index=calendar_index,
                columns=ADMISSION_CLASSES,
                fill_value=0
            )
            .astype("int64")
        )

        # Map admission classes to daily columns

        column_mapping = {
            "Emergency": "emergency_admissions",
            "OPD": "opd_admissions",
            "Ambiguous": "ambiguous_admissions",
            "Unknown": "unknown_admissions"
        }

        for category, column_name in column_mapping.items():

            activity[column_name] = (
                daily_types[category].to_numpy()
            )

        classification_columns = list(
            column_mapping.values()
        )

        # Verify daily admission count conservation

        assert (
            activity[classification_columns].sum(axis=1)
            == activity["cohort_admissions"]
        ).all(), f"Daily classification mismatch: {dataset_name}"

        assert (
            activity[classification_columns] >= 0
        ).all().all()

        return activity


    # Add strict daily admission classifications

    strict_daily_activity = add_daily_admission_types(
        strict_daily_activity,
        strict_classified_flow,
        "strict"
    )

    # Add extended daily admission classifications

    extended_daily_activity = add_daily_admission_types(
        extended_daily_activity,
        extended_classified_flow,
        "extended"
    )

    print("Daily admission classifications reconstructed.")

    print(
        "\nStrict activity shape:",
        strict_daily_activity.shape
    )

    print(
        "Extended activity shape:",
        extended_daily_activity.shape
    )

    print("\nFirst ten days of strict admission activity:")

    display(
        strict_daily_activity[[
            "date",
            "cohort_admissions",
            "emergency_admissions",
            "opd_admissions",
            "ambiguous_admissions",
            "unknown_admissions"
        ]].head(10)
    )

    print("\nDaily admission classification conservation passed.")

    # Notebook cell 22
    # Define end-of-day occupancy reconstruction

    def reconstruct_eod_occupancy(
        activity,
        dataset_name
    ):

        activity = activity.copy()

        # Calculate daily net patient flow

        activity["net_patient_flow"] = (
            activity["cohort_admissions"]
            - activity["cohort_discharges"]
        )

        # Calculate cumulative end-of-day occupancy

        activity["estimated_eod_occupancy"] = (
            activity["net_patient_flow"]
            .cumsum()
            .astype("int64")
        )

        # Validate non-negative occupancy

        assert (
            activity["estimated_eod_occupancy"] >= 0
        ).all(), f"Negative occupancy: {dataset_name}"

        # Verify complete cohort closure

        assert (
            activity["estimated_eod_occupancy"].iloc[-1]
            == 0
        ), f"Cohort closure failed: {dataset_name}"

        return activity


    # Reconstruct strict end-of-day occupancy

    strict_daily_activity = reconstruct_eod_occupancy(
        strict_daily_activity,
        "strict"
    )

    # Reconstruct extended end-of-day occupancy

    extended_daily_activity = reconstruct_eod_occupancy(
        extended_daily_activity,
        "extended"
    )

    print("End-of-day occupancy reconstructed.")

    print("\nStrict hospital activity:")

    display(
        strict_daily_activity[[
            "date",
            "cohort_admissions",
            "cohort_discharges",
            "net_patient_flow",
            "estimated_eod_occupancy"
        ]].head(10)
    )

    print("\nFinal strict cohort occupancy:")

    print(
        strict_daily_activity[
            "estimated_eod_occupancy"
        ].iloc[-1]
    )

    print("\nAll initial occupancy checks passed.")

    # Notebook cell 23
    # Define inclusive calendar bed-day reconstruction

    def reconstruct_inclusive_bed_days(
        activity,
        flow,
        dataset_name
    ):

        activity = activity.copy()

        # Inclusive counting ends one day after discharge

        inclusive_end_dates = (
            flow["discharge_date"]
            + pd.Timedelta(days=1)
        )

        # Include one additional day for closure validation

        inclusive_calendar = pd.date_range(
            start=RECONSTRUCTION_START,
            end=RECONSTRUCTION_END + pd.Timedelta(days=1),
            freq="D",
            name="date"
        )

        # Count interval start events

        start_events = (
            flow["admission_date"]
            .value_counts()
            .reindex(inclusive_calendar, fill_value=0)
            .astype("int64")
        )

        # Count interval end events

        end_events = (
            inclusive_end_dates
            .value_counts()
            .reindex(inclusive_calendar, fill_value=0)
            .astype("int64")
        )

        # Calculate inclusive daily presence

        inclusive_presence = (
            start_events - end_events
        ).cumsum()

        # Validate complete interval closure

        assert inclusive_presence.iloc[-1] == 0

        assert (inclusive_presence >= 0).all()

        # Align with main reconstruction calendar

        activity["inclusive_bed_day_proxy"] = (
            inclusive_presence
            .reindex(calendar_index)
            .to_numpy()
        )

        # Validate total inclusive bed-days

        expected_bed_days = int(
            flow["calendar_los_days"].sum()
        )

        actual_bed_days = int(
            activity["inclusive_bed_day_proxy"].sum()
        )

        assert actual_bed_days == expected_bed_days, (
            f"Inclusive bed-day mismatch: {dataset_name}"
        )

        # Validate relationship with EOD occupancy

        assert (
            activity["inclusive_bed_day_proxy"]
            ==
            activity["estimated_eod_occupancy"]
            + activity["cohort_discharges"]
        ).all()

        return activity


    # Reconstruct strict inclusive bed-days

    strict_daily_activity = reconstruct_inclusive_bed_days(
        strict_daily_activity,
        strict_flow,
        "strict"
    )

    # Reconstruct extended inclusive bed-days

    extended_daily_activity = reconstruct_inclusive_bed_days(
        extended_daily_activity,
        extended_flow,
        "extended"
    )

    print("Inclusive calendar bed-days reconstructed.")

    print(
        "\nStrict total inclusive bed-days:",
        strict_daily_activity[
            "inclusive_bed_day_proxy"
        ].sum()
    )

    print(
        "Extended total inclusive bed-days:",
        extended_daily_activity[
            "inclusive_bed_day_proxy"
        ].sum()
    )

    print("\nFirst ten days of occupancy comparison:")

    display(
        strict_daily_activity[[
            "date",
            "cohort_discharges",
            "estimated_eod_occupancy",
            "inclusive_bed_day_proxy"
        ]].head(10)
    )

    print("\nInclusive bed-day validation passed.")

    # Notebook cell 24
    # Define comprehensive occupancy validation

    def validate_reconstructed_occupancy(
        activity,
        flow,
        dataset_name
    ):

        previous_occupancy = (
            activity["estimated_eod_occupancy"]
            .shift(1, fill_value=0)
        )

        expected_occupancy = (
            previous_occupancy
            + activity["cohort_admissions"]
            - activity["cohort_discharges"]
        )

        expected_eod_bed_days = int(
            (
                flow["calendar_los_days"] - 1
            ).sum()
        )

        expected_inclusive_bed_days = int(
            flow["calendar_los_days"].sum()
        )

        cutoff_occupancy = int(
            activity.loc[
                activity["date"] == OBSERVATION_END,
                "estimated_eod_occupancy"
            ].iloc[0]
        )

        followup_discharges = int(
            activity.loc[
                activity["is_followup_period"],
                "cohort_discharges"
            ].sum()
        )

        return {

            "dataset": dataset_name,

            "daily_flow_mismatches": int(
                (
                    expected_occupancy
                    != activity["estimated_eod_occupancy"]
                ).sum()
            ),

            "negative_occupancy_days": int(
                (
                    activity["estimated_eod_occupancy"] < 0
                ).sum()
            ),

            "final_cohort_occupancy": int(
                activity["estimated_eod_occupancy"].iloc[-1]
            ),

            "eod_bed_day_difference": int(
                activity["estimated_eod_occupancy"].sum()
                - expected_eod_bed_days
            ),

            "inclusive_bed_day_difference": int(
                activity["inclusive_bed_day_proxy"].sum()
                - expected_inclusive_bed_days
            ),

            "cutoff_occupancy_difference": (
                cutoff_occupancy - followup_discharges
            ),

            "admission_discharge_difference": int(
                activity["cohort_admissions"].sum()
                - activity["cohort_discharges"].sum()
            )
        }


    # Generate occupancy validation report

    occupancy_validation = pd.DataFrame([

        validate_reconstructed_occupancy(
            strict_daily_activity,
            strict_flow,
            "strict"
        ),

        validate_reconstructed_occupancy(
            extended_daily_activity,
            extended_flow,
            "extended"
        )
    ])

    display(occupancy_validation.T)

    # Identify critical validation columns

    occupancy_validation_metrics = [
        column
        for column in occupancy_validation.columns
        if column != "dataset"
    ]

    # Verify all critical checks

    assert (
        occupancy_validation[
            occupancy_validation_metrics
        ] == 0
    ).all().all(), "Occupancy validation failed."

    print("\nALL OCCUPANCY VALIDATION CHECKS PASSED.")

    print(
        "\nStrict daily activity shape:",
        strict_daily_activity.shape
    )

    print(
        "Extended daily activity shape:",
        extended_daily_activity.shape
    )

    # Notebook cell 25
    # Investigate overlapping provisional hospital stays

    def analyze_overlapping_stays(flow, dataset_name):

        ordered = flow.sort_values(
            IDENTITY_COLUMNS
        ).copy()

        ordered["previous_max_discharge"] = (
            ordered.groupby("patient_id")["discharge_date"]
            .transform(lambda dates: dates.cummax().shift(1))
        )

        overlap_mask = (
            ordered["admission_date"]
            < ordered["previous_max_discharge"]
        )

        same_day_mask = (
            ordered["admission_date"]
            == ordered["previous_max_discharge"]
        )

        return {
            "dataset": dataset_name,
            "total_stays": len(ordered),
            "unique_patient_ids": ordered["patient_id"].nunique(),
            "overlapping_stays": int(overlap_mask.sum()),
            "patients_with_overlaps": int(
                ordered.loc[overlap_mask, "patient_id"].nunique()
            ),
            "same_day_transitions": int(same_day_mask.sum())
        }


    overlap_summary = pd.DataFrame([

        analyze_overlapping_stays(strict_flow, "strict"),

        analyze_overlapping_stays(extended_flow, "extended")

    ])

    display(overlap_summary.T)

    print("\nOverlap analysis completed.")

    # Notebook cell 27
    # Calculate unique-patient daily occupancy

    def reconstruct_unique_patient_occupancy(
        activity,
        flow,
        dataset_name
    ):

        activity = activity.copy()

        patient_days = flow[
            IDENTITY_COLUMNS
        ].copy()

        # Generate inclusive calendar dates for each stay

        patient_days["date"] = [

            pd.date_range(start, end, freq="D")

            for start, end in zip(
                patient_days["admission_date"],
                patient_days["discharge_date"]
            )
        ]

        patient_days = patient_days.explode(
            "date",
            ignore_index=True
        )

        patient_days["date"] = pd.to_datetime(
            patient_days["date"]
        )

        # Independently validate expanded bed-days

        assert len(patient_days) == int(
            flow["calendar_los_days"].sum()
        )

        # End-of-day patient presence

        eod_patient_days = patient_days.loc[
            patient_days["date"]
            < patient_days["discharge_date"]
        ]

        # Independent stay-based occupancy verification

        independent_eod = (
            eod_patient_days.groupby("date")
            .size()
            .reindex(calendar_index, fill_value=0)
        )

        assert np.array_equal(
            independent_eod.to_numpy(),
            activity["estimated_eod_occupancy"].to_numpy()
        )

        # Unique-patient EOD occupancy

        unique_eod = (
            eod_patient_days.groupby("date")["patient_id"]
            .nunique()
            .reindex(calendar_index, fill_value=0)
        )

        # Unique-patient inclusive presence

        unique_inclusive = (
            patient_days.groupby("date")["patient_id"]
            .nunique()
            .reindex(calendar_index, fill_value=0)
        )

        activity["unique_patient_eod_occupancy"] = (
            unique_eod.to_numpy()
        )

        activity["unique_patient_inclusive_presence"] = (
            unique_inclusive.to_numpy()
        )

        # Calculate overlap-related differences

        activity["eod_overlap_difference"] = (
            activity["estimated_eod_occupancy"]
            - activity["unique_patient_eod_occupancy"]
        )

        activity["inclusive_overlap_difference"] = (
            activity["inclusive_bed_day_proxy"]
            - activity["unique_patient_inclusive_presence"]
        )

        assert (
            activity["eod_overlap_difference"] >= 0
        ).all()

        assert (
            activity["inclusive_overlap_difference"] >= 0
        ).all()

        print(
            f"{dataset_name}: independent occupancy "
            "verification passed."
        )

        return activity


    strict_daily_activity = (
        reconstruct_unique_patient_occupancy(
            strict_daily_activity,
            strict_flow,
            "strict"
        )
    )

    extended_daily_activity = (
        reconstruct_unique_patient_occupancy(
            extended_daily_activity,
            extended_flow,
            "extended"
        )
    )

    print("\nUnique-patient occupancy reconstructed.")

    print("Strict shape:", strict_daily_activity.shape)
    print("Extended shape:", extended_daily_activity.shape)


    # Notebook cell 28
    # Summarize occupancy sensitivity to overlapping stays

    def summarize_overlap_impact(activity, dataset_name):

        observed = activity.loc[
            activity["is_observation_period"]
        ]

        return {

            "dataset": dataset_name,

            "stay_based_eod_bed_days": int(
                activity["estimated_eod_occupancy"].sum()
            ),

            "unique_patient_eod_days": int(
                activity["unique_patient_eod_occupancy"].sum()
            ),

            "excess_eod_stay_days": int(
                activity["eod_overlap_difference"].sum()
            ),

            "observation_days_affected": int(
                (observed["eod_overlap_difference"] > 0).sum()
            ),

            "maximum_daily_eod_difference": int(
                activity["eod_overlap_difference"].max()
            ),

            "mean_daily_eod_difference": round(
                observed["eod_overlap_difference"].mean(), 4
            ),

            "inclusive_presence_difference": int(
                activity["inclusive_overlap_difference"].sum()
            )
        }


    overlap_impact_summary = pd.DataFrame([

        summarize_overlap_impact(
            strict_daily_activity, "strict"
        ),

        summarize_overlap_impact(
            extended_daily_activity, "extended"
        )

    ])

    display(overlap_impact_summary.T)

    print("\nOverlap sensitivity analysis completed.")

    # Notebook cell 29
    # Compare strict and extended daily hospital activity

    sensitivity_columns = [

        "cohort_admissions",
        "cohort_discharges",
        "estimated_eod_occupancy",
        "inclusive_bed_day_proxy",
        "unique_patient_eod_occupancy"

    ]

    daily_sensitivity = hospital_calendar.copy()

    for column in sensitivity_columns:

        daily_sensitivity[f"{column}_difference"] = (

            extended_daily_activity[column].to_numpy()

            - strict_daily_activity[column].to_numpy()

        )

    # Validate expected direction of differences

    difference_columns = [
        f"{column}_difference"
        for column in sensitivity_columns
    ]

    assert (
        daily_sensitivity[difference_columns] >= 0
    ).all().all()

    assert (
        daily_sensitivity[
            "cohort_admissions_difference"
        ].sum() == 32
    )

    assert (
        daily_sensitivity[
            "cohort_discharges_difference"
        ].sum() == 32
    )

    assert (
        daily_sensitivity[
            "inclusive_bed_day_proxy_difference"
        ].sum() == 332
    )

    assert (
        daily_sensitivity[
            "estimated_eod_occupancy_difference"
        ].sum() == 300
    )

    print("Strict versus extended comparison completed.")

    print("\nTotal differences:")

    display(
        daily_sensitivity[difference_columns]
        .sum()
        .to_frame("total_difference")
    )

    # Notebook cell 30
    # Generate aggregate sensitivity analysis

    sensitivity_records = []

    observed_mask = daily_sensitivity[
        "is_observation_period"
    ]

    for metric in sensitivity_columns:

        difference = daily_sensitivity[
            f"{metric}_difference"
        ]

        observed_difference = difference.loc[
            observed_mask
        ]

        strict_observed = strict_daily_activity.loc[
            observed_mask, metric
        ]

        extended_observed = extended_daily_activity.loc[
            observed_mask, metric
        ]

        strict_total = strict_observed.sum()

        percentage_change = (
            observed_difference.sum()
            / strict_total * 100
            if strict_total > 0
            else np.nan
        )

        sensitivity_records.append({

            "metric": metric,

            "strict_observation_mean": round(
                strict_observed.mean(), 4
            ),

            "extended_observation_mean": round(
                extended_observed.mean(), 4
            ),

            "full_cohort_total_difference": int(
                difference.sum()
            ),

            "observation_days_affected": int(
                (observed_difference != 0).sum()
            ),

            "mean_daily_absolute_difference": round(
                observed_difference.abs().mean(), 4
            ),

            "maximum_daily_absolute_difference": int(
                observed_difference.abs().max()
            ),

            "observation_percentage_change": round(
                percentage_change, 4
            )
        })


    sensitivity_summary = pd.DataFrame(
        sensitivity_records
    )

    display(sensitivity_summary)

    print("\nSensitivity report generated.")

    # Notebook cell 31
    # Configure observation boundary sensitivity

    WARMUP_DAYS = 30

    MAX_RECORDED_LOS = int(
        max(
            strict_flow["calendar_los_days"].max(),
            extended_flow["calendar_los_days"].max()
        )
    )

    WARMUP_END = (
        OBSERVATION_START
        + pd.Timedelta(days=WARMUP_DAYS)
    )

    CONSERVATIVE_WARMUP_END = (
        OBSERVATION_START
        + pd.Timedelta(days=MAX_RECORDED_LOS)
    )

    for activity in [
        strict_daily_activity,
        extended_daily_activity
    ]:

        activity["is_initial_warmup"] = (
            activity["date"] < WARMUP_END
        )

        activity["is_conservative_warmup"] = (
            activity["date"] < CONSERVATIVE_WARMUP_END
        )

        activity["admission_forecast_eligible"] = (
            activity["is_observation_period"]
        )

        activity["occupancy_forecast_eligible"] = (

            activity["is_observation_period"]

            & ~activity["is_initial_warmup"]

        )

        activity["occupancy_conservative_eligible"] = (

            activity["is_observation_period"]

            & ~activity["is_conservative_warmup"]

        )


    print("Primary warm-up days:", WARMUP_DAYS)

    print("Maximum recorded LOS:", MAX_RECORDED_LOS)

    print("Primary occupancy eligibility starts:",
          WARMUP_END.date())

    print("Conservative eligibility starts:",
          CONSERVATIVE_WARMUP_END.date())

    print("\nBoundary flags configured.")

    # Notebook cell 33
    # Define core hospital activity metrics

    ACTIVITY_METRICS = [

        "cohort_admissions",
        "cohort_discharges",
        "emergency_admissions",
        "opd_admissions",
        "estimated_eod_occupancy",
        "inclusive_bed_day_proxy",
        "unique_patient_eod_occupancy"

    ]

    strict_observed_activity = strict_daily_activity.loc[
        strict_daily_activity["is_observation_period"]
    ].copy()

    extended_observed_activity = extended_daily_activity.loc[
        extended_daily_activity["is_observation_period"]
    ].copy()

    activity_statistics = (
        strict_observed_activity[ACTIVITY_METRICS]
        .describe()
        .T
        .round(2)
        .reset_index()
        .rename(columns={"index": "metric"})
    )

    display(activity_statistics)

    print("\nHospital activity statistics generated.")

    # Notebook cell 34
    # Summarize peak reconstructed occupancy

    peak_records = []

    for dataset_name, activity in [

        ("strict", strict_observed_activity),

        ("extended", extended_observed_activity)

    ]:

        for metric in [

            "estimated_eod_occupancy",
            "inclusive_bed_day_proxy",
            "unique_patient_eod_occupancy"

        ]:

            peak_index = activity[metric].idxmax()

            peak_records.append({

                "dataset": dataset_name,

                "metric": metric,

                "peak_value": int(
                    activity.loc[peak_index, metric]
                ),

                "first_peak_date": (
                    activity.loc[peak_index, "date"].date()
                ),

                "mean_daily_value": round(
                    activity[metric].mean(), 2
                ),

                "median_daily_value": float(
                    activity[metric].median()
                ),

                "p95_daily_value": round(
                    activity[metric].quantile(0.95), 2
                )
            })


    peak_occupancy_summary = pd.DataFrame(
        peak_records
    )

    display(peak_occupancy_summary)

    print("\nPeak occupancy analysis completed.")

    # Notebook cell 38
    # Define final daily forecasting dataset structure

    FORECAST_COLUMNS = [

        "date",

        "cohort_admissions",
        "cohort_discharges",

        "emergency_admissions",
        "opd_admissions",
        "ambiguous_admissions",
        "unknown_admissions",

        "net_patient_flow",

        "estimated_eod_occupancy",
        "inclusive_bed_day_proxy",

        "unique_patient_eod_occupancy",
        "unique_patient_inclusive_presence",

        "eod_overlap_difference",
        "inclusive_overlap_difference",

        "is_initial_warmup",
        "is_conservative_warmup",

        "admission_forecast_eligible",
        "occupancy_forecast_eligible",
        "occupancy_conservative_eligible"

    ]

    strict_forecasting_daily = (
        strict_observed_activity[FORECAST_COLUMNS]
        .reset_index(drop=True)
        .copy()
    )

    extended_forecasting_daily = (
        extended_observed_activity[FORECAST_COLUMNS]
        .reset_index(drop=True)
        .copy()
    )

    # Verify final forecasting dataset dimensions

    assert strict_forecasting_daily.shape == (730, 19)

    assert extended_forecasting_daily.shape == (730, 19)

    print(
        "Strict forecasting dataset:",
        strict_forecasting_daily.shape
    )

    print(
        "Extended forecasting dataset:",
        extended_forecasting_daily.shape
    )

    print("\nFinal forecasting datasets prepared.")

    # Notebook cell 39
    # Validate final daily forecasting datasets

    def validate_final_daily_dataset(df, dataset_name):

        classification_columns = [

            "emergency_admissions",
            "opd_admissions",
            "ambiguous_admissions",
            "unknown_admissions"

        ]

        count_columns = [

            "cohort_admissions",
            "cohort_discharges",
            "estimated_eod_occupancy",
            "inclusive_bed_day_proxy",
            "unique_patient_eod_occupancy"

        ]

        return {

            "dataset": dataset_name,

            "row_count": len(df),

            "column_count": len(df.columns),

            "missing_values": int(
                df.isna().sum().sum()
            ),

            "duplicate_dates": int(
                df["date"].duplicated().sum()
            ),

            "calendar_gaps": int(
                (
                    df["date"].diff().dropna()
                    != pd.Timedelta(days=1)
                ).sum()
            ),

            "dates_outside_observation": int(
                (
                    ~df["date"].between(
                        OBSERVATION_START,
                        OBSERVATION_END
                    )
                ).sum()
            ),

            "negative_count_values": int(
                (df[count_columns] < 0).sum().sum()
            ),

            "classification_mismatches": int(
                (
                    df[classification_columns].sum(axis=1)
                    != df["cohort_admissions"]
                ).sum()
            ),

            "occupancy_relationship_mismatches": int(
                (
                    df["inclusive_bed_day_proxy"]
                    != df["estimated_eod_occupancy"]
                    + df["cohort_discharges"]
                ).sum()
            ),

            "unique_patient_occupancy_violations": int(
                (
                    df["unique_patient_eod_occupancy"]
                    > df["estimated_eod_occupancy"]
                ).sum()
            )
        }


    final_daily_validation = pd.DataFrame([

        validate_final_daily_dataset(
            strict_forecasting_daily, "strict"
        ),

        validate_final_daily_dataset(
            extended_forecasting_daily, "extended"
        )

    ])

    display(final_daily_validation.T)

    critical_columns = [

        column

        for column in final_daily_validation.columns

        if column not in [
            "dataset",
            "row_count",
            "column_count"
        ]

    ]

    assert (
        final_daily_validation[critical_columns] == 0
    ).all().all()

    assert (
        final_daily_validation["row_count"] == 730
    ).all()

    assert (
        final_daily_validation["column_count"] == 19
    ).all()

    print("\nALL FINAL DAILY DATASET CHECKS PASSED.")

    # Notebook cell 40
    # Summarize available forecasting observations

    eligibility_summary = pd.DataFrame({

        "forecasting_strategy": [

            "Admission forecasting",

            "Occupancy forecasting - primary warm-up",

            "Occupancy forecasting - conservative warm-up"

        ],

        "eligible_days": [

            int(
                strict_forecasting_daily[
                    "admission_forecast_eligible"
                ].sum()
            ),

            int(
                strict_forecasting_daily[
                    "occupancy_forecast_eligible"
                ].sum()
            ),

            int(
                strict_forecasting_daily[
                    "occupancy_conservative_eligible"
                ].sum()
            )
        ]
    })

    display(eligibility_summary)

    print("\nForecasting eligibility analysis completed.")

    # Notebook cell 41
    # Define Day 3 processed dataset exports

    day3_datasets = {

        "hdhi_daily_activity_strict.csv":
            strict_daily_activity,

        "hdhi_daily_activity_extended.csv":
            extended_daily_activity,

        "hdhi_daily_forecasting_strict.csv":
            strict_forecasting_daily,

        "hdhi_daily_forecasting_extended.csv":
            extended_forecasting_daily,

        "hdhi_daily_activity_sensitivity.csv":
            daily_sensitivity

    }

    dataset_export_records = []

    for filename, dataset in day3_datasets.items():

        output_path = PROCESSED_DIR / filename

        dataset.to_csv(

            output_path,

            index=False,

            date_format="%Y-%m-%d"

        )

        dataset_export_records.append({

            "filename": filename,

            "rows": len(dataset),

            "columns": len(dataset.columns),

            "file_size_kb": round(
                output_path.stat().st_size / 1024, 2
            )
        })

    day3_export_summary = pd.DataFrame(
        dataset_export_records
    )

    display(day3_export_summary)

    print("\nAll Day 3 datasets exported.")

    # Notebook cell 42
    # Verify exported CSV datasets

    export_verification_records = []

    for filename, original in day3_datasets.items():

        path = PROCESSED_DIR / filename

        reloaded = pd.read_csv(path)

        reloaded["date"] = pd.to_datetime(
            reloaded["date"]
        )

        assert reloaded.shape == original.shape

        assert list(reloaded.columns) == list(
            original.columns
        )

        pd.testing.assert_frame_equal(

            original.reset_index(drop=True),

            reloaded.reset_index(drop=True),

            check_dtype=False,

            check_exact=True

        )

        export_verification_records.append({

            "filename": filename,

            "shape_verified": True,

            "columns_verified": True,

            "values_verified": True

        })

    day3_export_verification = pd.DataFrame(
        export_verification_records
    )

    display(day3_export_verification)

    print("\nAll exported datasets verified successfully.")

    # Notebook cell 43
    # Generate Day 3 aggregate summary

    day3_summary = pd.DataFrame({

        "metric": [

            "strict_cohort_stays",
            "extended_cohort_stays",
            "observation_days",
            "reconstruction_days",
            "strict_emergency_admissions",
            "strict_opd_admissions",
            "strict_ambiguous_admissions",
            "strict_unknown_admissions",
            "strict_eod_bed_days",
            "strict_inclusive_bed_days",
            "strict_peak_eod_occupancy",
            "strict_mean_eod_occupancy",
            "remaining_stays_at_observation_end",
            "primary_warmup_days",
            "conservative_warmup_days",
            "forecasting_dataset_rows",
            "forecasting_dataset_columns",
            "exported_datasets"

        ],

        "value": [

            len(strict_flow),

            len(extended_flow),

            observation_days,

            reconstruction_days,

            int(strict_class_counts["Emergency"]),

            int(strict_class_counts["OPD"]),

            int(strict_class_counts["Ambiguous"]),

            int(strict_class_counts["Unknown"]),

            int(
                strict_daily_activity[
                    "estimated_eod_occupancy"
                ].sum()
            ),

            int(
                strict_daily_activity[
                    "inclusive_bed_day_proxy"
                ].sum()
            ),

            int(
                strict_forecasting_daily[
                    "estimated_eod_occupancy"
                ].max()
            ),

            round(
                strict_forecasting_daily[
                    "estimated_eod_occupancy"
                ].mean(), 2
            ),

            int(
                strict_forecasting_daily[
                    "estimated_eod_occupancy"
                ].iloc[-1]
            ),

            WARMUP_DAYS,

            MAX_RECORDED_LOS,

            len(strict_forecasting_daily),

            len(strict_forecasting_daily.columns),

            len(day3_datasets)

        ]
    })

    display(day3_summary)

    print("\nDay 3 summary generated.")

    # Notebook cell 44
    # Define Day 3 aggregate report exports

    day3_reports = {

        "day3_summary.csv":
            day3_summary,

        "hdhi_activity_input_validation.csv":
            input_validation,

        "hdhi_flow_consistency_summary.csv":
            flow_consistency_summary,

        "hdhi_temporal_coverage.csv":
            temporal_coverage,

        "hdhi_daily_admission_statistics.csv":
            admission_statistics,

        "hdhi_cohort_activity_summary.csv":
            cohort_activity_summary,

        "hdhi_admission_type_summary.csv":
            admission_type_summary,

        "hdhi_occupancy_validation.csv":
            occupancy_validation,

        "hdhi_activity_overlap_summary.csv":
            overlap_summary,

        "hdhi_overlap_impact_summary.csv":
            overlap_impact_summary,

        "hdhi_activity_sensitivity_summary.csv":
            sensitivity_summary,

        "hdhi_daily_activity_statistics.csv":
            activity_statistics,

        "hdhi_peak_occupancy_summary.csv":
            peak_occupancy_summary,

        "hdhi_forecasting_eligibility.csv":
            eligibility_summary,

        "hdhi_daily_dataset_validation.csv":
            final_daily_validation,

        "hdhi_activity_export_summary.csv":
            day3_export_summary,

        "hdhi_activity_export_verification.csv":
            day3_export_verification

    }

    for filename, report in day3_reports.items():

        path = REPORT_DIR / filename

        report.to_csv(

            path,

            index=False,

            date_format="%Y-%m-%d"

        )

        print("EXPORTED:", filename)

    print("\nTotal aggregate reports:", len(day3_reports))

    print("All Day 3 reports exported successfully.")
    return day3_summary


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=root / "data/processed/hdhi")
    parser.add_argument("--processed-dir", type=Path, default=root / "data/processed/hdhi")
    parser.add_argument("--report-dir", type=Path, default=root / "reports/hdhi")
    args = parser.parse_args()
    run_activity(args.input_dir, args.processed_dir, args.report_dir)


if __name__ == "__main__":
    main()
