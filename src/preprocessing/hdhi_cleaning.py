"""Reproduce HDHI Day 2 cleaning for the audited dataset snapshot."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np

def display(value):
    print(value.to_string() if hasattr(value, "to_string") else value)

def run_cleaning(raw_dir, processed_dir, report_dir):
    RAW_DIR = Path(raw_dir)
    PROCESSED_DIR = Path(processed_dir)
    REPORT_DIR = Path(report_dir)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    # Notebook cell 4
    admissions = pd.read_csv(
        RAW_DIR / "HDHI Admission data.csv"
    )

    df = admissions.copy()

    print("Original dataset shape:", admissions.shape)
    print("Working dataset shape:", df.shape)

    assert df.shape == (15757, 56), (
        "Unexpected dataset dimensions"
    )

    # Notebook cell 6
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(r"[^a-z0-9]+", "_", regex=True)
        .str.strip("_")
    )

    rename_mapping = {
        "mrd_no": "patient_id",
        "d_o_a": "admission_date",
        "d_o_d": "discharge_date",
        "duration_of_stay": "los_days",
        "duration_of_intensive_unit_stay": "icu_days",
        "type_of_admission_emergency_opd": "admission_type",
        "rural": "residence"
    }

    df = df.rename(columns=rename_mapping)

    assert df.columns.is_unique

    required_columns = [
        "patient_id",
        "admission_date",
        "discharge_date",
        "month_year",
        "los_days",
        "icu_days",
        "admission_type",
        "outcome"
    ]

    assert set(required_columns).issubset(df.columns)

    print("Column standardization successful.")
    print("Dataset shape:", df.shape)

    print("\nRequired columns verified:")

    for column in required_columns:
        print(column)

    # Notebook cell 7
    df["admission_date_raw"] = df["admission_date"].copy()

    df["discharge_date_raw"] = df["discharge_date"].copy()

    print("Original date values preserved.")
    print("Updated dataset shape:", df.shape)

    # Notebook cell 9
    # Create an independent date resolution dataframe

    date_resolution = pd.DataFrame(index=df.index)

    date_resolution["recorded_month"] = pd.to_datetime(
        df["month_year"].astype("string").str.strip(),
        format="%b-%y",
        errors="coerce"
    ).dt.to_period("M")

    date_resolution["recorded_los"] = pd.to_numeric(
        df["los_days"],
        errors="coerce"
    )

    print("Total records:", len(date_resolution))

    print(
        "Invalid recorded months:",
        date_resolution["recorded_month"].isna().sum()
    )

    print(
        "Invalid recorded LOS:",
        date_resolution["recorded_los"].isna().sum()
    )

    # Notebook cell 10
    # Generate both possible admission date formats

    date_resolution["admission_dmy"] = pd.to_datetime(
        df["admission_date_raw"].astype("string").str.strip(),
        format="%d/%m/%Y",
        errors="coerce"
    )

    date_resolution["admission_mdy"] = pd.to_datetime(
        df["admission_date_raw"].astype("string").str.strip(),
        format="%m/%d/%Y",
        errors="coerce"
    )

    # Generate both possible discharge date formats

    date_resolution["discharge_dmy"] = pd.to_datetime(
        df["discharge_date_raw"].astype("string").str.strip(),
        format="%d/%m/%Y",
        errors="coerce"
    )

    date_resolution["discharge_mdy"] = pd.to_datetime(
        df["discharge_date_raw"].astype("string").str.strip(),
        format="%m/%d/%Y",
        errors="coerce"
    )

    print("All possible date interpretations generated.")

    print(
        date_resolution.notna().sum()
    )

    # Notebook cell 11
    # Compare possible admission dates with recorded month

    dmy_month_match = (
        date_resolution["admission_dmy"].dt.to_period("M")
        == date_resolution["recorded_month"]
    )

    mdy_month_match = (
        date_resolution["admission_mdy"].dt.to_period("M")
        == date_resolution["recorded_month"]
    )

    admission_month_summary = pd.Series({
        "Only DMY matches": (
            dmy_month_match & ~mdy_month_match
        ).sum(),

        "Only MDY matches": (
            mdy_month_match & ~dmy_month_match
        ).sum(),

        "Both formats match": (
            dmy_month_match & mdy_month_match
        ).sum(),

        "Neither format matches": (
            ~dmy_month_match & ~mdy_month_match
        ).sum()
    })

    display(
        admission_month_summary.to_frame("Records")
    )

    # Notebook cell 12
    # Identify records where both formats represent
    # the same actual calendar date

    same_admission_date = (
        date_resolution["admission_dmy"]
        == date_resolution["admission_mdy"]
    )

    # Initialize resolved admission dates

    date_resolution["resolved_admission"] = pd.Series(
        pd.NaT,
        index=df.index,
        dtype="datetime64[ns]"
    )

    # Resolve DMY-only matches

    dmy_only = dmy_month_match & ~mdy_month_match

    date_resolution.loc[
        dmy_only,
        "resolved_admission"
    ] = date_resolution.loc[
        dmy_only,
        "admission_dmy"
    ]

    # Resolve MDY-only matches

    mdy_only = mdy_month_match & ~dmy_month_match

    date_resolution.loc[
        mdy_only,
        "resolved_admission"
    ] = date_resolution.loc[
        mdy_only,
        "admission_mdy"
    ]

    # Resolve identical calendar dates

    both_same = (
        dmy_month_match
        & mdy_month_match
        & same_admission_date
    )

    date_resolution.loc[
        both_same,
        "resolved_admission"
    ] = date_resolution.loc[
        both_same,
        "admission_dmy"
    ]

    print(
        "Resolved admission dates:",
        date_resolution["resolved_admission"].notna().sum()
    )

    print(
        "Unresolved admission dates:",
        date_resolution["resolved_admission"].isna().sum()
    )

    # Notebook cell 13
    # Calculate inclusive LOS for both discharge formats

    date_resolution["calculated_los_dmy"] = (
        date_resolution["discharge_dmy"]
        - date_resolution["resolved_admission"]
    ).dt.days + 1

    date_resolution["calculated_los_mdy"] = (
        date_resolution["discharge_mdy"]
        - date_resolution["resolved_admission"]
    ).dt.days + 1

    print("Possible LOS values calculated.")

    # Notebook cell 14
    # Validate DMY discharge candidate

    valid_discharge_dmy = (
        date_resolution["discharge_dmy"].notna()
        & date_resolution["resolved_admission"].notna()
        & (date_resolution["calculated_los_dmy"] >= 1)
        & (
            date_resolution["calculated_los_dmy"]
            == date_resolution["recorded_los"]
        )
    )

    # Validate MDY discharge candidate

    valid_discharge_mdy = (
        date_resolution["discharge_mdy"].notna()
        & date_resolution["resolved_admission"].notna()
        & (date_resolution["calculated_los_mdy"] >= 1)
        & (
            date_resolution["calculated_los_mdy"]
            == date_resolution["recorded_los"]
        )
    )

    discharge_validation_summary = pd.Series({
        "Only DMY valid": (
            valid_discharge_dmy & ~valid_discharge_mdy
        ).sum(),

        "Only MDY valid": (
            valid_discharge_mdy & ~valid_discharge_dmy
        ).sum(),

        "Both formats valid": (
            valid_discharge_dmy & valid_discharge_mdy
        ).sum(),

        "Neither format valid": (
            ~valid_discharge_dmy & ~valid_discharge_mdy
        ).sum()
    })

    display(
        discharge_validation_summary.to_frame("Records")
    )

    # Notebook cell 15
    # Initialize resolved discharge dates

    date_resolution["resolved_discharge"] = pd.Series(
        pd.NaT,
        index=df.index,
        dtype="datetime64[ns]"
    )

    # DMY-only valid records

    discharge_dmy_only = (
        valid_discharge_dmy & ~valid_discharge_mdy
    )

    date_resolution.loc[
        discharge_dmy_only,
        "resolved_discharge"
    ] = date_resolution.loc[
        discharge_dmy_only,
        "discharge_dmy"
    ]

    # MDY-only valid records

    discharge_mdy_only = (
        valid_discharge_mdy & ~valid_discharge_dmy
    )

    date_resolution.loc[
        discharge_mdy_only,
        "resolved_discharge"
    ] = date_resolution.loc[
        discharge_mdy_only,
        "discharge_mdy"
    ]

    # Both formats represent the same valid date

    same_discharge_date = (
        date_resolution["discharge_dmy"]
        == date_resolution["discharge_mdy"]
    )

    both_discharge_same = (
        valid_discharge_dmy
        & valid_discharge_mdy
        & same_discharge_date
    )

    date_resolution.loc[
        both_discharge_same,
        "resolved_discharge"
    ] = date_resolution.loc[
        both_discharge_same,
        "discharge_dmy"
    ]

    print(
        "Resolved discharge dates:",
        date_resolution["resolved_discharge"].notna().sum()
    )

    print(
        "Unresolved discharge dates:",
        date_resolution["resolved_discharge"].isna().sum()
    )

    # Notebook cell 16
    # Assign a resolution status to every record

    date_resolution["date_status"] = "unresolved"

    resolved_mask = (
        date_resolution["resolved_admission"].notna()
        & date_resolution["resolved_discharge"].notna()
    )

    date_resolution.loc[
        resolved_mask,
        "date_status"
    ] = "resolved"

    date_resolution.loc[
        date_resolution["resolved_admission"].isna(),
        "date_status"
    ] = "admission_unresolved"

    date_resolution.loc[
        date_resolution["resolved_admission"].notna()
        & date_resolution["resolved_discharge"].isna(),
        "date_status"
    ] = "discharge_unresolved"

    status_summary = (
        date_resolution["date_status"]
        .value_counts()
        .to_frame("records")
    )

    status_summary["percentage"] = (
        status_summary["records"] / len(df) * 100
    ).round(2)

    display(status_summary)

    # Notebook cell 17
    total_records = len(date_resolution)

    resolved_records = (
        date_resolution["date_status"] == "resolved"
    ).sum()

    unresolved_records = total_records - resolved_records

    resolution_rate = (
        resolved_records / total_records * 100
    )

    print("Total records:", total_records)
    print("Resolved records:", resolved_records)
    print("Unresolved records:", unresolved_records)

    print(
        f"Date resolution success rate: "
        f"{resolution_rate:.2f}%"
    )

    assert (
        resolved_records + unresolved_records
        == total_records
    )

    # Notebook cell 18
    # Validate the internally resolved date pairs

    resolved_dates = date_resolution.loc[
        resolved_mask
    ].copy()

    resolved_dates["verified_los"] = (
        resolved_dates["resolved_discharge"]
        - resolved_dates["resolved_admission"]
    ).dt.days + 1

    chronology_errors = (
        resolved_dates["resolved_discharge"]
        < resolved_dates["resolved_admission"]
    ).sum()

    los_mismatches = (
        resolved_dates["verified_los"]
        != resolved_dates["recorded_los"]
    ).sum()

    month_mismatches = (
        resolved_dates["resolved_admission"]
        .dt.to_period("M")
        != resolved_dates["recorded_month"]
    ).sum()

    print("Chronology errors:", chronology_errors)
    print("LOS mismatches:", los_mismatches)
    print("Admission month mismatches:", month_mismatches)

    assert chronology_errors == 0
    assert los_mismatches == 0
    assert month_mismatches == 0

    print("\nAll resolved date pairs passed consistency checks.")

    # Notebook cell 20
    # Identify records that failed primary date resolution

    unresolved_mask = (
        date_resolution["date_status"] != "resolved"
    )

    unresolved_dates = date_resolution.loc[
        unresolved_mask
    ].copy()

    print("Unresolved records:", len(unresolved_dates))

    print("\nUnresolved record categories:")

    display(
        unresolved_dates["date_status"]
        .value_counts()
        .to_frame("records")
    )

    # Notebook cell 22
    # Identify records where neither discharge format
    # produces a valid calendar date

    invalid_discharge_format = (
        unresolved_dates["discharge_dmy"].isna()
        & unresolved_dates["discharge_mdy"].isna()
    )

    print(
        "Discharge dates invalid in both formats:",
        invalid_discharge_format.sum()
    )

    print(
        "At least one parseable discharge date:",
        (~invalid_discharge_format).sum()
    )

    # Notebook cell 23
    # Check whether either discharge interpretation
    # occurs on or after the admission date

    chronological_dmy = (
        unresolved_dates["discharge_dmy"].notna()
        & unresolved_dates["resolved_admission"].notna()
        & (unresolved_dates["calculated_los_dmy"] >= 1)
    )

    chronological_mdy = (
        unresolved_dates["discharge_mdy"].notna()
        & unresolved_dates["resolved_admission"].notna()
        & (unresolved_dates["calculated_los_mdy"] >= 1)
    )

    has_valid_chronology = (
        chronological_dmy | chronological_mdy
    )

    print(
        "At least one chronologically valid date:",
        has_valid_chronology.sum()
    )

    print(
        "No chronologically valid date:",
        (~has_valid_chronology).sum()
    )

    # Notebook cell 25
    # Calculate exclusive LOS values

    unresolved_dates["exclusive_los_dmy"] = (
        unresolved_dates["calculated_los_dmy"] - 1
    )

    unresolved_dates["exclusive_los_mdy"] = (
        unresolved_dates["calculated_los_mdy"] - 1
    )

    exclusive_match_dmy = (
        chronological_dmy
        & (
            unresolved_dates["exclusive_los_dmy"]
            == unresolved_dates["recorded_los"]
        )
    )

    exclusive_match_mdy = (
        chronological_mdy
        & (
            unresolved_dates["exclusive_los_mdy"]
            == unresolved_dates["recorded_los"]
        )
    )

    exclusive_match = (
        exclusive_match_dmy | exclusive_match_mdy
    )

    exclusive_summary = pd.Series({
        "Only DMY matches": (
            exclusive_match_dmy & ~exclusive_match_mdy
        ).sum(),

        "Only MDY matches": (
            exclusive_match_mdy & ~exclusive_match_dmy
        ).sum(),

        "Both formats match": (
            exclusive_match_dmy & exclusive_match_mdy
        ).sum(),

        "Neither format matches": (
            ~exclusive_match
        ).sum()
    })

    display(
        exclusive_summary.to_frame("records")
    )

    print(
        "Potentially recoverable using exclusive LOS:",
        exclusive_match.sum()
    )

    # Notebook cell 26
    # Measure differences between calculated
    # and recorded LOS

    unresolved_dates["los_difference_dmy"] = (
        unresolved_dates["calculated_los_dmy"]
        - unresolved_dates["recorded_los"]
    )

    unresolved_dates["los_difference_mdy"] = (
        unresolved_dates["calculated_los_mdy"]
        - unresolved_dates["recorded_los"]
    )

    # Consider only chronologically valid candidates

    absolute_difference_dmy = (
        unresolved_dates["los_difference_dmy"]
        .abs()
        .where(chronological_dmy)
    )

    absolute_difference_mdy = (
        unresolved_dates["los_difference_mdy"]
        .abs()
        .where(chronological_mdy)
    )

    unresolved_dates["minimum_los_difference"] = (
        pd.concat(
            [
                absolute_difference_dmy,
                absolute_difference_mdy
            ],
            axis=1
        ).min(axis=1)
    )

    print("Minimum absolute LOS difference distribution:")

    display(
        unresolved_dates["minimum_los_difference"]
        .value_counts(dropna=False)
        .sort_index()
        .to_frame("records")
    )

    # Notebook cell 27
    # Create mutually exclusive investigation categories

    unresolved_dates["investigation_category"] = (
        "other_los_mismatch"
    )

    unresolved_dates.loc[
        exclusive_match,
        "investigation_category"
    ] = "exclusive_los_match"

    unresolved_dates.loc[
        ~has_valid_chronology,
        "investigation_category"
    ] = "chronology_or_admission_error"

    unresolved_dates.loc[
        invalid_discharge_format,
        "investigation_category"
    ] = "invalid_discharge_format"

    investigation_summary = (
        unresolved_dates["investigation_category"]
        .value_counts()
        .to_frame("records")
    )

    investigation_summary["percentage"] = (
        investigation_summary["records"]
        / len(unresolved_dates) * 100
    ).round(2)


    display(investigation_summary)

    assert (
        investigation_summary["records"].sum()
        == len(unresolved_dates)
    )


    # Notebook cell 29
    # Export aggregate investigation findings

    investigation_report = (
        investigation_summary
        .reset_index()
    )

    output_path = (
        REPORT_DIR
        / "hdhi_unresolved_date_analysis.csv"
    )

    investigation_report.to_csv(
        output_path,
        index=False
    )

    print("Report saved:", output_path)

    # Notebook cell 31
    # Preserve the primary date resolution results

    date_resolution["final_admission"] = (
        date_resolution["resolved_admission"].copy()
    )

    date_resolution["final_discharge"] = (
        date_resolution["resolved_discharge"].copy()
    )

    date_resolution["final_date_status"] = (
        date_resolution["date_status"].copy()
    )

    date_resolution.loc[
        resolved_mask,
        "final_date_status"
    ] = "inclusive_resolved"

    print("Primary date resolution results preserved.")

    # Notebook cell 32
    # Identify uniquely valid exclusive LOS dates

    exclusive_dmy_only = (
        exclusive_match_dmy
        & ~exclusive_match_mdy
    )

    exclusive_mdy_only = (
        exclusive_match_mdy
        & ~exclusive_match_dmy
    )

    exclusive_both_same = (
        exclusive_match_dmy
        & exclusive_match_mdy
        & (
            unresolved_dates["discharge_dmy"]
            == unresolved_dates["discharge_mdy"]
        )
    )

    exclusive_candidates = pd.Series(
        pd.NaT,
        index=unresolved_dates.index,
        dtype="datetime64[ns]"
    )

    exclusive_candidates.loc[exclusive_dmy_only] = (
        unresolved_dates.loc[
            exclusive_dmy_only,
            "discharge_dmy"
        ]
    )

    exclusive_candidates.loc[exclusive_mdy_only] = (
        unresolved_dates.loc[
            exclusive_mdy_only,
            "discharge_mdy"
        ]
    )

    exclusive_candidates.loc[exclusive_both_same] = (
        unresolved_dates.loc[
            exclusive_both_same,
            "discharge_dmy"
        ]
    )

    print(
        "Unique exclusive LOS candidates:",
        exclusive_candidates.notna().sum()
    )

    # Notebook cell 33
    recoverable_index = (
        exclusive_candidates.dropna().index
    )

    date_resolution.loc[
        recoverable_index,
        "final_discharge"
    ] = exclusive_candidates.loc[recoverable_index]

    date_resolution.loc[
        recoverable_index,
        "final_date_status"
    ] = "exclusive_candidate"

    final_date_summary = (
        date_resolution["final_date_status"]
        .value_counts()
        .to_frame("records")
    )

    final_date_summary["percentage"] = (
        final_date_summary["records"]
        / len(df) * 100
    ).round(2)

    display(final_date_summary)

    # Notebook cell 34
    # Calculate LOS from the selected dates

    date_resolution["calendar_los_days"] = (
        date_resolution["final_discharge"]
        - date_resolution["final_admission"]
    ).dt.days + 1

    strict_mask = (
        date_resolution["final_date_status"]
        == "inclusive_resolved"
    )

    exclusive_mask = (
        date_resolution["final_date_status"]
        == "exclusive_candidate"
    )

    strict_errors = (
        date_resolution.loc[
            strict_mask, "calendar_los_days"
        ]
        != date_resolution.loc[
            strict_mask, "recorded_los"
        ]
    ).sum()

    exclusive_errors = (
        date_resolution.loc[
            exclusive_mask, "calendar_los_days"
        ] - 1
        != date_resolution.loc[
            exclusive_mask, "recorded_los"
        ]
    ).sum()

    print("Strict LOS validation errors:", strict_errors)

    print(
        "Exclusive LOS validation errors:",
        exclusive_errors
    )

    assert strict_errors == 0
    assert exclusive_errors == 0

    # Notebook cell 35
    # Preserve the original recorded LOS

    df["recorded_los_days"] = (
        date_resolution["recorded_los"]
    )

    # Attach resolved calendar dates

    df["admission_date"] = (
        date_resolution["final_admission"]
    )

    df["discharge_date"] = (
        date_resolution["final_discharge"]
    )

    df["calendar_los_days"] = (
        date_resolution["calendar_los_days"]
    )

    df["date_resolution_status"] = (
        date_resolution["final_date_status"]
    )

    print("Date resolution results attached.")

    print("Dataset shape:", df.shape)

    print("\nDate resolution status:")

    display(
        df["date_resolution_status"]
        .value_counts()
        .to_frame("records")
    )

    # Notebook cell 36
    strict_df = df.loc[
        df["date_resolution_status"]
        == "inclusive_resolved"
    ].copy()

    extended_df = df.loc[
        df["date_resolution_status"].isin([
            "inclusive_resolved",
            "exclusive_candidate"
        ])
    ].copy()

    unresolved_df = df.loc[
        ~df["date_resolution_status"].isin([
            "inclusive_resolved",
            "exclusive_candidate"
        ])
    ].copy()

    print("Original records:", len(df))

    print("Strict dataset:", len(strict_df))

    print("Extended dataset:", len(extended_df))

    print("Unresolved dataset:", len(unresolved_df))

    assert (
        len(extended_df) + len(unresolved_df)
        == len(df)
    )

    assert strict_df.index.isin(
        extended_df.index
    ).all()

    # Notebook cell 38
    # Reproduce the original Day 1 duplicate audit

    raw_comparison = admissions.copy()

    raw_comparison.columns = (
        raw_comparison.columns
        .str.strip()
        .str.lower()
        .str.replace(r"[^a-z0-9]+", "_", regex=True)
        .str.strip("_")
    )

    comparison_columns = [
        column
        for column in raw_comparison.columns
        if column != "sno"
    ]

    original_duplicate_mask = (
        raw_comparison.duplicated(
            subset=comparison_columns,
            keep="first"
        )
    )

    all_duplicate_members = (
        raw_comparison.duplicated(
            subset=comparison_columns,
            keep=False
        )
    )

    print(
        "Original redundant rows excluding SNO:",
        original_duplicate_mask.sum()
    )

    print(
        "Total rows belonging to duplicate groups:",
        all_duplicate_members.sum()
    )

    # Notebook cell 39
    duplicate_distribution = (
        df.loc[original_duplicate_mask]
        ["date_resolution_status"]
        .value_counts()
        .to_frame("redundant_records")
    )

    display(duplicate_distribution)

    print(
        "Total redundant records:",
        duplicate_distribution["redundant_records"].sum()
    )

    # Notebook cell 40
    # Investigate records sharing an admission identity

    admission_identity = [
        "patient_id",
        "admission_date",
        "discharge_date"
    ]

    identity_duplicate_mask = (
        extended_df.duplicated(
            subset=admission_identity,
            keep=False
        )
    )

    identity_duplicate_records = (
        extended_df.loc[identity_duplicate_mask]
    )

    identity_group_sizes = (
        identity_duplicate_records
        .groupby(admission_identity)
        .size()
    )

    print(
        "Records sharing admission identity:",
        len(identity_duplicate_records)
    )

    print(
        "Repeated admission identity groups:",
        len(identity_group_sizes)
    )

    print("\nGroup size distribution:")

    display(
        identity_group_sizes
        .value_counts()
        .sort_index()
        .to_frame("groups")
    )

    # Notebook cell 41
    # Identify admission identity groups
    # containing different clinical information

    clinical_comparison_columns = [
        column
        for column in raw_comparison.columns
        if column not in [
            "sno",
            "mrd_no",
            "d_o_a",
            "d_o_d"
        ]
    ]

    identity_review = extended_df[
        admission_identity
    ].join(
        raw_comparison[clinical_comparison_columns]
    )

    variation_summary = (
        identity_review
        .groupby(admission_identity)[
            clinical_comparison_columns
        ]
        .nunique(dropna=False)
    )

    conflicting_groups = (
        variation_summary.gt(1).any(axis=1)
    )

    print(
        "Admission identity groups with "
        "conflicting information:",
        conflicting_groups.sum()
    )

    print("\nMost frequently conflicting features:")

    display(
        variation_summary.gt(1)
        .sum()
        .sort_values(ascending=False)
        .head(15)
        .to_frame("conflicting_groups")
    )

    # Notebook cell 43
    # Preserve redundant records for traceability

    removed_duplicate_df = df.loc[
        original_duplicate_mask
    ].copy()

    # Remove redundant copies from the strict dataset

    strict_deduplicated = strict_df.loc[
        ~original_duplicate_mask.reindex(strict_df.index)
    ].copy()

    # Remove redundant copies from the extended dataset

    extended_deduplicated = extended_df.loc[
        ~original_duplicate_mask.reindex(extended_df.index)
    ].copy()

    print("Removed redundant records:",
          len(removed_duplicate_df))

    print("\nStrict dataset:")
    print("Before:", len(strict_df))
    print("After:", len(strict_deduplicated))

    print("\nExtended dataset:")
    print("Before:", len(extended_df))
    print("After:", len(extended_deduplicated))

    # Notebook cell 44
    assert (
        len(strict_df) - len(strict_deduplicated)
        == 882
    )

    assert (
        len(extended_df) - len(extended_deduplicated)
        == 882
    )

    assert (
        len(extended_deduplicated)
        + len(removed_duplicate_df)
        + len(unresolved_df)
        == len(df)
    )

    assert strict_deduplicated.index.isin(
        extended_deduplicated.index
    ).all()

    print("Duplicate removal validation passed.")

    print("All original records accounted for.")

    # Notebook cell 45
    # Identify remaining repeated admission identities

    for dataset in [
        strict_deduplicated,
        extended_deduplicated
    ]:

        dataset["repeated_admission_identity"] = (
            dataset.duplicated(
                subset=admission_identity,
                keep=False
            )
        )

    print("Strict dataset:")

    print(
        strict_deduplicated[
            "repeated_admission_identity"
        ].value_counts()
    )

    print("\nExtended dataset:")

    print(
        extended_deduplicated[
            "repeated_admission_identity"
        ].value_counts()
    )

    # Notebook cell 46
    # Extract identities with conflicting information

    conflicting_identity_index = (
        variation_summary.index[conflicting_groups]
    )

    for dataset in [
        strict_deduplicated,
        extended_deduplicated
    ]:

        dataset_identity_index = (
            pd.MultiIndex.from_frame(
                dataset[admission_identity]
            )
        )

        dataset["conflicting_admission_identity"] = (
            dataset_identity_index.isin(
                conflicting_identity_index
            )
        )

    print("Strict conflicting records:")

    print(
        strict_deduplicated[
            "conflicting_admission_identity"
        ].sum()
    )

    print("\nExtended conflicting records:")

    print(
        extended_deduplicated[
            "conflicting_admission_identity"
        ].sum()
    )

    # Notebook cell 47
    duplicate_handling_report = pd.DataFrame([
        {
            "dataset": "strict",
            "before_deduplication": len(strict_df),
            "after_deduplication": len(strict_deduplicated),
            "removed_records": (
                len(strict_df) - len(strict_deduplicated)
            ),
            "remaining_repeated_identity_records": (
                strict_deduplicated[
                    "repeated_admission_identity"
                ].sum()
            ),
            "conflicting_identity_records": (
                strict_deduplicated[
                    "conflicting_admission_identity"
                ].sum()
            )
        },
        {
            "dataset": "extended",
            "before_deduplication": len(extended_df),
            "after_deduplication": len(extended_deduplicated),
            "removed_records": (
                len(extended_df) - len(extended_deduplicated)
            ),
            "remaining_repeated_identity_records": (
                extended_deduplicated[
                    "repeated_admission_identity"
                ].sum()
            ),
            "conflicting_identity_records": (
                extended_deduplicated[
                    "conflicting_admission_identity"
                ].sum()
            )
        }
    ])

    display(duplicate_handling_report)

    duplicate_handling_report.to_csv(
        REPORT_DIR / "hdhi_duplicate_handling_report.csv",
        index=False
    )

    print("Duplicate handling report saved.")

    # Notebook cell 49
    medical_numeric_columns = [
        "hb",
        "tlc",
        "platelets",
        "glucose",
        "urea",
        "creatinine",
        "bnp",
        "ef"
    ]

    missing_columns = [
        column
        for column in medical_numeric_columns
        if column not in strict_deduplicated.columns
    ]

    assert not missing_columns, (
        f"Missing expected columns: {missing_columns}"
    )

    print("Medical numerical features:")

    for column in medical_numeric_columns:
        print(column)

    # Notebook cell 50
    def clean_medical_numeric_features(dataset):

        cleaned = dataset.copy()

        conversion_report = []

        for column in medical_numeric_columns:

            original_values = cleaned[column].copy()

            normalized_values = (
                original_values
                .astype("string")
                .str.strip()
            )

            converted_values = pd.to_numeric(
                normalized_values,
                errors="coerce"
            )

            invalid_numeric_count = (
                original_values.notna()
                & converted_values.isna()
            ).sum()

            conversion_report.append({
                "feature": column,
                "original_missing": (
                    original_values.isna().sum()
                ),
                "additional_invalid_values": (
                    invalid_numeric_count
                ),
                "final_missing": (
                    converted_values.isna().sum()
                ),
                "missing_percentage": round(
                    converted_values.isna().mean() * 100,
                    2
                )
            })

            cleaned[column] = converted_values

        return (
            cleaned,
            pd.DataFrame(conversion_report)
        )

    # Notebook cell 51
    strict_cleaned, strict_numeric_report = (
        clean_medical_numeric_features(
            strict_deduplicated
        )
    )

    extended_cleaned, extended_numeric_report = (
        clean_medical_numeric_features(
            extended_deduplicated
        )
    )

    print("Strict dataset shape:",
          strict_cleaned.shape)

    print("Extended dataset shape:",
          extended_cleaned.shape)

    print("\nStrict medical cleaning report:")

    display(strict_numeric_report)

    # Notebook cell 52
    from pandas.api.types import is_numeric_dtype

    for column in medical_numeric_columns:

        assert is_numeric_dtype(
            strict_cleaned[column]
        ), f"{column} is not numeric"

        assert is_numeric_dtype(
            extended_cleaned[column]
        ), f"{column} is not numeric"

    print("All medical measurement columns are numeric.")

    display(
        strict_cleaned[
            medical_numeric_columns
        ].dtypes.to_frame("data_type")
    )

    # Notebook cell 55
    strict_numeric_report.to_csv(
        REPORT_DIR / "hdhi_strict_medical_cleaning.csv",
        index=False
    )

    extended_numeric_report.to_csv(
        REPORT_DIR / "hdhi_extended_medical_cleaning.csv",
        index=False
    )

    print("Medical cleaning reports saved.")

    # Notebook cell 57
    clinical_df = strict_cleaned.loc[
        ~strict_cleaned["repeated_admission_identity"]
    ].copy()

    clinical_review_df = strict_cleaned.loc[
        strict_cleaned["repeated_admission_identity"]
    ].copy()

    print("Strict cleaned records:", len(strict_cleaned))

    print("Clinical modeling records:", len(clinical_df))

    print("Records retained for clinical review:",
          len(clinical_review_df))

    print(
        "Clinical dataset retention:",
        round(
            len(clinical_df) / len(strict_cleaned) * 100,
            2
        ),
        "%"
    )

    assert (
        len(clinical_df) + len(clinical_review_df)
        == len(strict_cleaned)
    )

    assert not clinical_df.duplicated(
        subset=admission_identity
    ).any()

    # Notebook cell 58
    flow_columns = [
        "patient_id",
        "admission_date",
        "discharge_date",
        "calendar_los_days"
    ]

    patient_flow_df = (
        strict_cleaned[flow_columns]
        .drop_duplicates(
            subset=admission_identity,
            keep="first"
        )
        .sort_values(
            ["admission_date", "discharge_date"]
        )
        .reset_index(drop=True)
    )

    print("Strict cleaned records:", len(strict_cleaned))

    print("Provisional distinct hospital stays:",
          len(patient_flow_df))

    print(
        "Additional repeated identities consolidated:",
        len(strict_cleaned) - len(patient_flow_df)
    )

    assert not patient_flow_df.duplicated(
        subset=admission_identity
    ).any()

    assert patient_flow_df[
        flow_columns
    ].notna().all().all()

    # Notebook cell 59
    extended_flow_df = (
        extended_cleaned[flow_columns]
        .drop_duplicates(
            subset=admission_identity,
            keep="first"
        )
        .sort_values(
            ["admission_date", "discharge_date"]
        )
        .reset_index(drop=True)
    )

    print("Strict patient-flow records:",
          len(patient_flow_df))

    print("Extended patient-flow records:",
          len(extended_flow_df))

    print(
        "Additional alternative LOS stays:",
        len(extended_flow_df) - len(patient_flow_df)
    )

    assert not extended_flow_df.duplicated(
        subset=admission_identity
    ).any()


    # Notebook cell 60
    overlap_check = patient_flow_df.sort_values([
        "patient_id",
        "admission_date",
        "discharge_date"
    ]).copy()

    overlap_check["previous_max_discharge"] = (
        overlap_check.groupby("patient_id")[
            "discharge_date"
        ].transform(
            lambda dates: dates.cummax().shift(1)
        )
    )

    overlap_check["overlapping_stay"] = (
        overlap_check["admission_date"]
        < overlap_check["previous_max_discharge"]
    )

    overlap_check["same_day_transition"] = (
        overlap_check["admission_date"]
        == overlap_check["previous_max_discharge"]
    )

    print(
        "Overlapping hospital stays:",
        overlap_check["overlapping_stay"].sum()
    )

    print(
        "Same-day admission-discharge transitions:",
        overlap_check["same_day_transition"].sum()
    )

    print(
        "Patient identifiers with overlapping stays:",
        overlap_check.loc[
            overlap_check["overlapping_stay"],
            "patient_id"
        ].nunique()
    )

    # Notebook cell 62
    def validate_hospital_dataset(dataset, name):

        calculated_los = (
            dataset["discharge_date"]
            - dataset["admission_date"]
        ).dt.days + 1

        return {
            "dataset": name,
            "records": len(dataset),
            "columns": dataset.shape[1],

            "missing_patient_ids": (
                dataset["patient_id"].isna().sum()
            ),

            "missing_admission_dates": (
                dataset["admission_date"].isna().sum()
            ),

            "missing_discharge_dates": (
                dataset["discharge_date"].isna().sum()
            ),

            "chronology_errors": (
                dataset["discharge_date"]
                < dataset["admission_date"]
            ).sum(),

            "invalid_calendar_los": (
                dataset["calendar_los_days"].isna()
                | (dataset["calendar_los_days"] <= 0)
            ).sum(),

            "calendar_los_mismatches": (
                calculated_los
                != dataset["calendar_los_days"]
            ).sum(),

            "redundant_admission_identities": (
                dataset.duplicated(
                    subset=admission_identity
                ).sum()
            )
        }

    # Notebook cell 63
    final_validation_report = pd.DataFrame([

        validate_hospital_dataset(
            strict_cleaned,
            "strict_master"
        ),

        validate_hospital_dataset(
            extended_cleaned,
            "extended_master"
        ),

        validate_hospital_dataset(
            clinical_df,
            "clinical_modeling"
        ),

        validate_hospital_dataset(
            patient_flow_df,
            "patient_flow"
        ),

        validate_hospital_dataset(
            extended_flow_df,
            "extended_patient_flow"
        )

    ])

    display(final_validation_report.T)

    # Notebook cell 64
    critical_validation_columns = [
        "missing_patient_ids",
        "missing_admission_dates",
        "missing_discharge_dates",
        "chronology_errors",
        "invalid_calendar_los",
        "calendar_los_mismatches"
    ]

    assert (
        final_validation_report[
            critical_validation_columns
        ] == 0
    ).all().all()

    unique_identity_datasets = [
        "clinical_modeling",
        "patient_flow",
        "extended_patient_flow"
    ]

    identity_validation = (
        final_validation_report.loc[
            final_validation_report["dataset"].isin(
                unique_identity_datasets
            ),
            "redundant_admission_identities"
        ]
    )

    assert (identity_validation == 0).all()

    print("All critical validation checks passed.")

    print("Task-specific admission identities are unique.")

    # Notebook cell 65
    final_validation_report.to_csv(
        REPORT_DIR / "hdhi_final_validation_report.csv",
        index=False
    )

    print("Final validation report saved.")

    # Notebook cell 66
    dataset_summary = pd.DataFrame([

        ["Original raw dataset", len(admissions)],

        ["Strict cleaned master", len(strict_cleaned)],

        ["Extended cleaned master", len(extended_cleaned)],

        ["Clinical modeling dataset", len(clinical_df)],

        ["Clinical review records", len(clinical_review_df)],

        ["Patient-flow dataset", len(patient_flow_df)],

        ["Extended patient-flow dataset",
         len(extended_flow_df)],

        ["Removed redundant records",
         len(removed_duplicate_df)],

        ["Unresolved date records",
         len(unresolved_df)]

    ], columns=["dataset", "records"])

    dataset_summary["percentage_of_raw"] = (
        dataset_summary["records"]
        / len(admissions) * 100
    ).round(2)

    display(dataset_summary)

    dataset_summary.to_csv(
        REPORT_DIR / "hdhi_final_dataset_summary.csv",
        index=False
    )

    # Notebook cell 68
    overlap_summary = pd.DataFrame([
        {
            "metric": "total_patient_flow_records",
            "value": len(patient_flow_df)
        },
        {
            "metric": "overlapping_stays",
            "value": overlap_check[
                "overlapping_stay"
            ].sum()
        },
        {
            "metric": "same_day_transitions",
            "value": overlap_check[
                "same_day_transition"
            ].sum()
        },
        {
            "metric": "affected_patient_identifiers",
            "value": overlap_check.loc[
                overlap_check["overlapping_stay"],
                "patient_id"
            ].nunique()
        }
    ])

    display(overlap_summary)

    overlap_summary.to_csv(
        REPORT_DIR / "hdhi_overlap_analysis.csv",
        index=False
    )

    print("Overlap analysis report saved.")

    # Notebook cell 69
    export_datasets = {
        "hdhi_strict_cleaned.csv":
            strict_cleaned,

        "hdhi_extended_cleaned.csv":
            extended_cleaned,

        "hdhi_clinical_modeling.csv":
            clinical_df,

        "hdhi_patient_flow.csv":
            patient_flow_df,

        "hdhi_extended_patient_flow.csv":
            extended_flow_df,

        "hdhi_clinical_review.csv":
            clinical_review_df,

        "hdhi_removed_duplicates.csv":
            removed_duplicate_df,

        "hdhi_unresolved_dates.csv":
            unresolved_df
    }

    print("Total datasets prepared for export:",
          len(export_datasets))

    for filename, dataset in export_datasets.items():

        print(
            f"{filename}: "
            f"{len(dataset):,} records"
        )

    # Notebook cell 70
    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    for filename, dataset in export_datasets.items():

        output_path = PROCESSED_DIR / filename

        dataset.to_csv(
            output_path,
            index=False,
            date_format="%Y-%m-%d"
        )

        print(
            f"Saved: {filename} | "
            f"Shape: {dataset.shape}"
        )

    print("\nAll datasets exported successfully.")

    # Notebook cell 71
    export_verification = []

    for filename, original_dataset in export_datasets.items():

        file_path = PROCESSED_DIR / filename

        assert file_path.exists(), (
            f"Missing exported file: {filename}"
        )

        reloaded_dataset = pd.read_csv(file_path)

        assert reloaded_dataset.shape == (
            original_dataset.shape
        ), f"Shape mismatch: {filename}"

        assert list(reloaded_dataset.columns) == (
            list(original_dataset.columns)
        ), f"Column mismatch: {filename}"

        export_verification.append({
            "filename": filename,
            "records": len(reloaded_dataset),
            "columns": reloaded_dataset.shape[1],
            "file_size_kb": round(
                file_path.stat().st_size / 1024,
                2
            ),
            "status": "verified"
        })

    export_verification_report = pd.DataFrame(
        export_verification
    )

    display(export_verification_report)

    print("All exported files passed structural verification.")

    # Notebook cell 72
    reloaded_flow = pd.read_csv(
        PROCESSED_DIR / "hdhi_patient_flow.csv",
        parse_dates=[
            "admission_date",
            "discharge_date"
        ]
    )

    reloaded_calendar_los = (
        reloaded_flow["discharge_date"]
        - reloaded_flow["admission_date"]
    ).dt.days + 1

    assert len(reloaded_flow) == len(patient_flow_df)

    assert reloaded_flow.notna().all().all()

    assert (
        reloaded_calendar_los
        == reloaded_flow["calendar_los_days"]
    ).all()

    assert not reloaded_flow.duplicated(
        subset=admission_identity
    ).any()

    pd.testing.assert_frame_equal(
        reloaded_flow.reset_index(drop=True),
        patient_flow_df.reset_index(drop=True),
        check_dtype=False
    )

    print("Patient-flow CSV round-trip validation passed.")

    print(
        "Earliest admission:",
        reloaded_flow["admission_date"].min()
    )

    print(
        "Latest admission:",
        reloaded_flow["admission_date"].max()
    )

    print(
        "Latest discharge:",
        reloaded_flow["discharge_date"].max()
    )

    print(
        "Total provisional hospital stays:",
        len(reloaded_flow)
    )

    # Notebook cell 73
    export_verification_report.to_csv(
        REPORT_DIR / "hdhi_export_verification.csv",
        index=False
    )

    print("Export verification report saved.")

    # Notebook cell 74
    day2_summary = pd.DataFrame([
        ["original_records", len(admissions)],

        ["strict_date_resolved", len(strict_df)],

        ["extended_date_resolved", len(extended_df)],

        ["strict_date_resolution_percentage",
         round(len(strict_df) / len(admissions) * 100, 2)],

        ["extended_date_resolution_percentage",
         round(len(extended_df) / len(admissions) * 100, 2)],

        ["exact_redundant_records_removed",
         len(removed_duplicate_df)],

        ["strict_cleaned_records",
         len(strict_cleaned)],

        ["extended_cleaned_records",
         len(extended_cleaned)],

        ["clinical_modeling_records",
         len(clinical_df)],

        ["clinical_review_records",
         len(clinical_review_df)],

        ["patient_flow_records",
         len(patient_flow_df)],

        ["extended_patient_flow_records",
         len(extended_flow_df)],

        ["unresolved_date_records",
         len(unresolved_df)],

        ["overlapping_stays",
         overlap_check["overlapping_stay"].sum()],

        ["same_day_transitions",
         overlap_check["same_day_transition"].sum()],

        ["medical_features_cleaned",
         len(medical_numeric_columns)],

        ["exported_datasets",
         len(export_datasets)]

    ], columns=["metric", "value"])

    display(day2_summary)

    day2_summary.to_csv(
        REPORT_DIR / "day2_summary.csv",
        index=False
    )

    print("Day 2 summary report saved.")

    return day2_summary

def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=root / "data/raw/hdhi")
    parser.add_argument("--processed-dir", type=Path, default=root / "data/processed/hdhi")
    parser.add_argument("--report-dir", type=Path, default=root / "reports/hdhi")
    args = parser.parse_args()
    run_cleaning(args.raw_dir, args.processed_dir, args.report_dir)

if __name__ == "__main__":
    main()
