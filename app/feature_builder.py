"""
CarePredict - Feature Builder & Validator
Validates inputs and derives point-in-time features adhering to the training schema.
"""

from datetime import date
import re
import pandas as pd
import numpy as np
from app.config import APPROVED_FEATURES


def _is_missing(val) -> bool:
    """Returns True for None, NaN, NaT, or empty/whitespace-only strings."""
    if val is None:
        return True
    if isinstance(val, str):
        return val.strip() == ""
    try:
        res = pd.isna(val)
        return bool(res) if isinstance(res, (bool, np.bool_)) else False
    except (TypeError, ValueError):
        return False


def _parse_bool(val, field_name: str, default: bool = False) -> bool:
    """Strictly parses boolean flags from CSV cells; NaN defaults cleanly without becoming True."""
    if _is_missing(val):
        return default
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        if int(val) in (0, 1):
            return bool(int(val))
        raise ValueError(f"Invalid boolean value for '{field_name}': {val!r}. Expected 0/1 or true/false.")
    if isinstance(val, (float, np.floating)):
        if np.isfinite(val) and float(val) in (0.0, 1.0):
            return bool(int(val))
        raise ValueError(f"Invalid boolean value for '{field_name}': {val!r}. Expected 0/1 or true/false.")
    if isinstance(val, str):
        token = val.strip().lower()
        if token in ("1", "1.0", "true", "t", "yes", "y"):
            return True
        if token in ("0", "0.0", "false", "f", "no", "n"):
            return False
        raise ValueError(f"Invalid boolean token for '{field_name}': {val!r}. Expected 0/1 or true/false.")
    raise ValueError(f"Invalid boolean value for '{field_name}': {val!r}.")


def _parse_int(val, field_name: str, default: int | None = None) -> int:
    """Strictly parses integer fields while rejecting booleans, non-finite floats, and strings."""
    if _is_missing(val):
        if default is not None:
            return default
        raise ValueError(f"Missing required integer value for '{field_name}'.")
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"Invalid integer value for '{field_name}': boolean {val!r} is not allowed.")
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        if not np.isfinite(val) or not float(val).is_integer():
            raise ValueError(f"Invalid integer value for '{field_name}': {val!r} must be a finite integer.")
        return int(val)
    if isinstance(val, str):
        s = val.strip()
        if re.fullmatch(r"[+-]?\d+", s):
            return int(s)
        if re.fullmatch(r"[+-]?\d+\.0+", s):
            return int(s.split(".", 1)[0])
        raise ValueError(f"Invalid integer value for '{field_name}': {val!r}.")
    raise ValueError(f"Invalid integer value for '{field_name}': {val!r}.")


def _parse_float(val, field_name: str) -> float:
    """Strictly parses finite floating-point fields while rejecting booleans and non-numeric strings."""
    if _is_missing(val):
        raise ValueError(f"Missing required numeric value for '{field_name}'.")
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"Invalid numeric value for '{field_name}': boolean {val!r} is not allowed.")
    if isinstance(val, (int, float, np.number)):
        fval = float(val)
    elif isinstance(val, str):
        try:
            fval = float(val.strip())
        except ValueError as exc:
            raise ValueError(f"Invalid numeric value for '{field_name}': {val!r}.") from exc
    else:
        raise ValueError(f"Invalid numeric value for '{field_name}': {val!r}.")

    if not np.isfinite(fval):
        raise ValueError(f"Invalid numeric value for '{field_name}': {val!r} must be finite.")
    return fval


def _parse_gender(gender_val) -> int:
    """Validates gender strictly, accepting F/Female/1 (1) and M/Male/0 (0)."""
    if _is_missing(gender_val):
        raise ValueError("Missing gender value. Expected 'F'/'Female'/'1' or 'M'/'Male'/'0'.")
    if isinstance(gender_val, (bool, np.bool_)):
        raise ValueError(f"Invalid gender value: boolean {gender_val!r} is not allowed.")
    if isinstance(gender_val, (int, float, np.number)):
        if isinstance(gender_val, (float, np.floating)) and not np.isfinite(gender_val):
            raise ValueError(f"Invalid gender value: {gender_val!r}.")
        if float(gender_val) == 1.0:
            return 1
        if float(gender_val) == 0.0:
            return 0
        raise ValueError(f"Unrecognized gender value: {gender_val!r}. Expected 'F'/'Female'/'1' or 'M'/'Male'/'0'.")
    token = str(gender_val).strip().upper()
    if token in ("F", "FEMALE", "1", "1.0"):
        return 1
    if token in ("M", "MALE", "0", "0.0"):
        return 0
    raise ValueError(f"Unrecognized gender value: {gender_val!r}. Expected 'F'/'Female'/'1' or 'M'/'Male'/'0'.")


def derive_individual_features(
    age: int,
    gender_str: str,
    scholarship: bool,
    hypertension: bool,
    diabetes: bool,
    alcoholism: bool,
    handicap_level: int,
    scheduled_dt: date,
    appointment_dt: date,
    is_first_time: bool,
    prior_appts: int = 0,
    prior_missed: int = 0,
    days_since_last: int = -1
) -> dict:
    """
    Constructs and derives the exact 17 features required by the trained model.
    Enforces strict consistency rules matching the training pipeline:
      - Historical visits strictly prior to scheduling: historical_date < scheduled_date
      - Zero current-outcome leakage
      - First-time visitor conventions: prior_appts=0, prior_noshows=0, prior_rate=0.0, days_gap=-1, is_first=1
      - Returning visitor conventions: prior_appts>0, 0 <= prior_noshows <= prior_appts, days_gap >= 0, is_first=0
    """
    # 1. Validation checks
    if appointment_dt < scheduled_dt:
        raise ValueError(
            f"Appointment date ({appointment_dt}) cannot precede the scheduling date ({scheduled_dt})."
        )

    age_int = _parse_int(age, "age")
    if age_int < 0 or age_int > 115:
        raise ValueError(f"Age must be between 0 and 115 years (provided: {age_int}).")

    prior_appts_int = _parse_int(prior_appts, "prior_appointments")
    prior_missed_int = _parse_int(prior_missed, "prior_noshows")
    handicap_int = _parse_int(handicap_level, "handicap_level")

    if handicap_int < 0:
        raise ValueError(f"Handicap level cannot be negative (provided: {handicap_int}).")

    if prior_appts_int < 0:
        raise ValueError(f"Prior appointments count cannot be negative (provided: {prior_appts_int}).")

    if prior_missed_int < 0:
        raise ValueError(f"Prior no-shows count cannot be negative (provided: {prior_missed_int}).")

    if prior_missed_int > prior_appts_int:
        raise ValueError(
            f"Prior no-shows ({prior_missed_int}) cannot exceed total prior appointments ({prior_appts_int})."
        )

    # 2. Temporal derivations
    lead_days = (appointment_dt - scheduled_dt).days
    same_day_booking = 1 if lead_days == 0 else 0
    appointment_dow = appointment_dt.weekday()  # 0=Monday..6=Sunday
    scheduled_dow = scheduled_dt.weekday()
    appointment_month = appointment_dt.month

    # 3. Static demographics & comorbidities
    gender_bin = _parse_gender(gender_str)
    has_handicap = 1 if handicap_int > 0 else 0

    # 4. Patient history logic (Strict Point-in-Time Parity with Step 3)
    if is_first_time and prior_appts_int > 0:
        raise ValueError(
            f"First-time patient indicator is True, but prior appointments count is {prior_appts_int}. "
            "First-time patients must have 0 prior appointments."
        )

    if is_first_time or prior_appts_int == 0:
        p_appts = 0
        p_noshows = 0
        p_rate = 0.0
        days_last = -1  # Step 3 frozen convention for first-time visitors
        first_flag = 1
    else:
        p_appts = prior_appts_int
        p_noshows = prior_missed_int
        p_rate = round(float(p_noshows / p_appts), 4)
        days_last_int = _parse_int(days_since_last, "days_since_last_appointment")
        if days_last_int < 0:
            raise ValueError(
                f"Days since last appointment ({days_last_int}) must be non-negative for returning patients. "
                "The -1 convention is strictly reserved for first-time visitors with no prior visits."
            )
        days_last = days_last_int
        first_flag = 0

    feature_dict = {
        "age": int(age_int),
        "gender": int(gender_bin),
        "scholarship": int(bool(scholarship)),
        "hypertension": int(bool(hypertension)),
        "diabetes": int(bool(diabetes)),
        "alcoholism": int(bool(alcoholism)),
        "has_handicap": int(has_handicap),
        "lead_days": int(lead_days),
        "same_day_booking": int(same_day_booking),
        "appointment_dow": int(appointment_dow),
        "scheduled_dow": int(scheduled_dow),
        "appointment_month": int(appointment_month),
        "prior_appointments": int(p_appts),
        "prior_noshows": int(p_noshows),
        "prior_noshow_rate": float(p_rate),
        "days_since_last_appointment": int(days_last),
        "is_first_appointment": int(first_flag)
    }

    # Verify that all 17 approved features are present
    assert all(k in feature_dict for k in APPROVED_FEATURES), "Missing approved feature in derivation!"
    return feature_dict


def validate_and_prepare_batch_csv(df_upload: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """
    Validates a bulk uploaded CSV against expected schema.
    Returns:
      - valid_df: Ready for model prediction (with approved features).
      - invalid_df: Rejected records with error reasons.
      - warnings: General processing warnings.
    """
    df = df_upload.copy()
    warnings: list[str] = []

    # Check if raw appointment format or pre-engineered feature format
    raw_required = ['scheduled_day', 'appointment_day', 'age', 'gender']
    feat_required = APPROVED_FEATURES

    has_raw = all(c in df.columns for c in raw_required)
    has_features = all(c in df.columns for c in feat_required)

    if not has_raw and not has_features:
        missing = [c for c in raw_required if c not in df.columns]
        raise ValueError(f"Uploaded CSV is missing mandatory columns: {missing}. Please use the template.")

    rejected_records = []
    valid_records = []

    binary_flag_cols = [
        "gender",
        "scholarship",
        "hypertension",
        "diabetes",
        "alcoholism",
        "has_handicap",
        "same_day_booking",
        "is_first_appointment",
    ]

    if has_features:
        # Pre-engineered format: validate all 17 approved features and cross-field invariants
        for _, row in df.iterrows():
            row_errors = []
            row_dict = row.to_dict()
            parsed = {}

            try:
                age_val = _parse_int(row.get('age'), 'age')
                if age_val < 0 or age_val > 115:
                    row_errors.append(f"Invalid age ({age_val}); must be 0-115")
                parsed['age'] = age_val
            except ValueError as e:
                row_errors.append(str(e))

            for bcol in binary_flag_cols:
                try:
                    bval = _parse_int(row.get(bcol), bcol)
                    if bval not in (0, 1):
                        row_errors.append(f"Invalid binary flag '{bcol}' ({bval}); must be 0 or 1")
                    parsed[bcol] = bval
                except ValueError as e:
                    row_errors.append(str(e))

            try:
                lead_val = _parse_int(row.get('lead_days'), 'lead_days')
                if lead_val < 0:
                    row_errors.append(f"Invalid lead_days ({lead_val}); cannot be negative")
                parsed['lead_days'] = lead_val
            except ValueError as e:
                row_errors.append(str(e))

            for dow_col in ('appointment_dow', 'scheduled_dow'):
                try:
                    dval = _parse_int(row.get(dow_col), dow_col)
                    if dval < 0 or dval > 6:
                        row_errors.append(f"Invalid {dow_col} ({dval}); must be 0-6")
                    parsed[dow_col] = dval
                except ValueError as e:
                    row_errors.append(str(e))

            try:
                month_val = _parse_int(row.get('appointment_month'), 'appointment_month')
                if month_val < 1 or month_val > 12:
                    row_errors.append(f"Invalid appointment_month ({month_val}); must be 1-12")
                parsed['appointment_month'] = month_val
            except ValueError as e:
                row_errors.append(str(e))

            try:
                p_appts = _parse_int(row.get('prior_appointments'), 'prior_appointments')
                if p_appts < 0:
                    row_errors.append(f"prior_appointments cannot be negative ({p_appts})")
                parsed['prior_appointments'] = p_appts
            except ValueError as e:
                row_errors.append(str(e))

            try:
                p_noshows = _parse_int(row.get('prior_noshows'), 'prior_noshows')
                if p_noshows < 0:
                    row_errors.append(f"prior_noshows cannot be negative ({p_noshows})")
                parsed['prior_noshows'] = p_noshows
            except ValueError as e:
                row_errors.append(str(e))

            try:
                p_rate = _parse_float(row.get('prior_noshow_rate'), 'prior_noshow_rate')
                if p_rate < 0.0 or p_rate > 1.0:
                    row_errors.append(f"Invalid prior_noshow_rate ({p_rate}); must be in [0.0, 1.0]")
                parsed['prior_noshow_rate'] = p_rate
            except ValueError as e:
                row_errors.append(str(e))

            try:
                days_last = _parse_int(row.get('days_since_last_appointment'), 'days_since_last_appointment')
                if days_last < -1:
                    row_errors.append(f"Invalid days_since_last_appointment ({days_last}); must be >= -1")
                parsed['days_since_last_appointment'] = days_last
            except ValueError as e:
                row_errors.append(str(e))

            # Cross-field consistency checks when component fields parsed cleanly
            if 'lead_days' in parsed and 'same_day_booking' in parsed:
                expected_same_day = 1 if parsed['lead_days'] == 0 else 0
                if parsed['same_day_booking'] != expected_same_day:
                    row_errors.append(
                        f"same_day_booking ({parsed['same_day_booking']}) is inconsistent with lead_days ({parsed['lead_days']})"
                    )

            if 'prior_appointments' in parsed and 'prior_noshows' in parsed:
                if parsed['prior_noshows'] > parsed['prior_appointments']:
                    row_errors.append(
                        f"prior_noshows ({parsed['prior_noshows']}) > prior_appointments ({parsed['prior_appointments']})"
                    )

            if 'is_first_appointment' in parsed:
                if parsed['is_first_appointment'] == 1:
                    if parsed.get('prior_appointments', 0) != 0:
                        row_errors.append(
                            f"is_first_appointment=1 requires prior_appointments=0 (got {parsed.get('prior_appointments')})"
                        )
                    if parsed.get('prior_noshows', 0) != 0:
                        row_errors.append(
                            f"is_first_appointment=1 requires prior_noshows=0 (got {parsed.get('prior_noshows')})"
                        )
                    if parsed.get('prior_noshow_rate', 0.0) != 0.0:
                        row_errors.append(
                            f"is_first_appointment=1 requires prior_noshow_rate=0.0 (got {parsed.get('prior_noshow_rate')})"
                        )
                    if parsed.get('days_since_last_appointment', -1) != -1:
                        row_errors.append(
                            f"is_first_appointment=1 requires days_since_last_appointment=-1 (got {parsed.get('days_since_last_appointment')})"
                        )
                elif parsed['is_first_appointment'] == 0:
                    if 'prior_appointments' in parsed and parsed['prior_appointments'] <= 0:
                        row_errors.append(
                            f"is_first_appointment=0 requires prior_appointments > 0 (got {parsed['prior_appointments']})"
                        )
                    if 'days_since_last_appointment' in parsed and parsed['days_since_last_appointment'] < 0:
                        row_errors.append(
                            f"is_first_appointment=0 requires days_since_last_appointment >= 0 (got {parsed['days_since_last_appointment']})"
                        )

            if row_errors:
                row_dict['_rejection_reason'] = "; ".join(row_errors)
                rejected_records.append(row_dict)
            else:
                row_dict.update(parsed)
                valid_records.append(row_dict)

    else:
        # Raw format: derive features safely
        df['scheduled_day'] = pd.to_datetime(df['scheduled_day'], errors='coerce')
        df['appointment_day'] = pd.to_datetime(df['appointment_day'], errors='coerce')
        defaulted_days_count = 0

        for _, row in df.iterrows():
            row_errors = []
            row_dict = row.to_dict()

            if pd.isnull(row['scheduled_day']) or pd.isnull(row['appointment_day']):
                row_errors.append("Invalid or unparseable date format")
            elif row['appointment_day'].date() < row['scheduled_day'].date():
                row_errors.append(
                    f"appointment_day ({row['appointment_day'].date()}) is prior to scheduled_day ({row['scheduled_day'].date()})"
                )

            age_val = None
            try:
                age_val = _parse_int(row.get('age'), 'age')
                if age_val < 0 or age_val > 115:
                    row_errors.append(f"Invalid age ({age_val}); must be 0-115")
            except ValueError as e:
                row_errors.append(str(e))

            if row_errors:
                row_dict['_rejection_reason'] = "; ".join(row_errors)
                rejected_records.append(row_dict)
                continue

            try:
                scholarship = _parse_bool(row.get('scholarship'), 'scholarship', default=False)
                hypertension = _parse_bool(row.get('hypertension'), 'hypertension', default=False)
                diabetes = _parse_bool(row.get('diabetes'), 'diabetes', default=False)
                alcoholism = _parse_bool(row.get('alcoholism'), 'alcoholism', default=False)

                if 'handicap' in df.columns and not _is_missing(row.get('handicap')):
                    handicap_level = _parse_int(row.get('handicap'), 'handicap')
                elif 'has_handicap' in df.columns and not _is_missing(row.get('has_handicap')):
                    handicap_level = _parse_int(row.get('has_handicap'), 'has_handicap')
                else:
                    handicap_level = 0

                prior_appts = _parse_int(row.get('prior_appointments'), 'prior_appointments', default=0)
                prior_noshows = _parse_int(row.get('prior_noshows'), 'prior_noshows', default=0)
                is_first = (prior_appts == 0)

                raw_days_last = row.get('days_since_last_appointment')
                if _is_missing(raw_days_last):
                    if is_first:
                        days_since_last = -1
                    else:
                        days_since_last = 30
                        defaulted_days_count += 1
                else:
                    days_since_last = _parse_int(raw_days_last, 'days_since_last_appointment')

                feat_dict = derive_individual_features(
                    age=age_val,
                    gender_str=row.get('gender'),
                    scholarship=scholarship,
                    hypertension=hypertension,
                    diabetes=diabetes,
                    alcoholism=alcoholism,
                    handicap_level=handicap_level,
                    scheduled_dt=row['scheduled_day'].date(),
                    appointment_dt=row['appointment_day'].date(),
                    is_first_time=is_first,
                    prior_appts=prior_appts,
                    prior_missed=prior_noshows,
                    days_since_last=days_since_last
                )
                # Preserve identifier columns if present
                for id_col in ['appointment_id', 'patient_id', 'patient_name', 'appointment_time']:
                    if id_col in row and not pd.isnull(row[id_col]):
                        feat_dict[id_col] = row[id_col]

                valid_records.append(feat_dict)

            except Exception as e:
                row_dict['_rejection_reason'] = str(e)
                rejected_records.append(row_dict)

        if defaulted_days_count > 0:
            warnings.append(
                f"{defaulted_days_count} returning patient record(s) had missing 'days_since_last_appointment' "
                "and were defaulted to 30 days."
            )

    valid_df = pd.DataFrame(valid_records)
    invalid_df = pd.DataFrame(rejected_records)

    return valid_df, invalid_df, warnings

def generate_csv_template() -> pd.DataFrame:
    """Generates a sample DataFrame for downloadable template."""
    return pd.DataFrame([
        {
            "appointment_id": 1001,
            "patient_id": 5001,
            "scheduled_day": "2026-11-01",
            "appointment_day": "2026-11-15",
            "age": 34,
            "gender": "F",
            "scholarship": 0,
            "hypertension": 0,
            "diabetes": 0,
            "alcoholism": 0,
            "handicap": 0,
            "prior_appointments": 2,
            "prior_noshows": 0,
            "days_since_last_appointment": 45
        },
        {
            "appointment_id": 1002,
            "patient_id": 5002,
            "scheduled_day": "2026-11-10",
            "appointment_day": "2026-11-10",
            "age": 68,
            "gender": "M",
            "scholarship": 0,
            "hypertension": 1,
            "diabetes": 1,
            "alcoholism": 0,
            "handicap": 1,
            "prior_appointments": 8,
            "prior_noshows": 1,
            "days_since_last_appointment": 21
        },
        {
            "appointment_id": 1003,
            "patient_id": 5003,
            "scheduled_day": "2026-10-15",
            "appointment_day": "2026-11-12",
            "age": 19,
            "gender": "M",
            "scholarship": 1,
            "hypertension": 0,
            "diabetes": 0,
            "alcoholism": 0,
            "handicap": 0,
            "prior_appointments": 0,
            "prior_noshows": 0,
            "days_since_last_appointment": -1
        }
    ])

