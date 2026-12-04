"""
Regression Test Suite: CarePredict Audit Fixes
Covers every bug fixed across Streamlit pages, feature_builder, model_service,
shap_service, financial_engine, data_loader, analytics, style.css, and leakage audit.
"""

from datetime import date, timedelta
import importlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app.config import APPROVED_FEATURES, CSS_PATH, LEAKAGE_AUDIT_PATH
from app.analytics import (
    get_age_bracket,
    get_lead_time_bracket,
    plot_age_distribution_risk,
    plot_comorbidity_comparison,
    plot_lead_time_risk,
    plot_weekday_risk,
)
from app.data_loader import _require_artifact, load_all_engineered_features
from app.feature_builder import derive_individual_features, validate_and_prepare_batch_csv
from app.financial_engine import (
    apply_capacity_constraint,
    evaluate_historical_cost,
    evaluate_prospective_cost,
    generate_threshold_cost_curve,
)
from app.model_service import get_risk_tier, predict_batch, predict_single
from app.shap_service import (
    create_global_importance_chart,
    create_local_waterfall_chart,
    explain_single_prediction_probability,
)


APP_ENTRYPOINT = str(Path(__file__).resolve().parent.parent / "app" / "app.py")


# ---------------------------------------------------------------------------
# 1. Prediction Page (AppTest): NameError, NumPy 2.x scalar, st.form, 1-row CSV
# ---------------------------------------------------------------------------
def test_prediction_mode_a_submit_and_raw_margin_expander():
    at = AppTest.from_file(APP_ENTRYPOINT, default_timeout=45)
    at.run()
    at.sidebar.radio[0].set_value("No-Show Prediction & Explainability").run()
    assert len(at.exception) == 0

    # Verify aligned UI bounds
    age_input = next(w for w in at.number_input if w.key == "ind_age")
    days_input = next(w for w in at.number_input if w.key == "ind_days_since_last")
    assert age_input.max == 115
    assert days_input.min == 0

    # Submit individual prediction (also executes raw-margin expander block)
    submit_btn = next(b for b in at.button if b.key == "ind_submit_btn")
    submit_btn.click().run()
    assert len(at.exception) == 0, f"Exceptions on Mode A submit: {[e.value for e in at.exception]}"

    markdown_text = "\n".join(m.value for m in at.markdown)
    assert "Raw Output Margin" in markdown_text


def test_prediction_mode_a_reactive_controls_without_form():
    at = AppTest.from_file(APP_ENTRYPOINT, default_timeout=45)
    at.run()
    at.sidebar.radio[0].set_value("No-Show Prediction & Explainability").run()

    # Returning patient widgets are visible initially
    assert any(w.key == "ind_prior_appts" for w in at.number_input)
    assert any(w.key == "ind_prior_noshows" for w in at.number_input)

    # Toggling first-time patient hides returning-patient inputs immediately
    first_cb = next(c for c in at.checkbox if c.key == "ind_is_first_patient")
    first_cb.check().run()
    assert len(at.exception) == 0
    assert not any(w.key == "ind_prior_appts" for w in at.number_input)

    # Toggling back & clamping prior_noshows when prior_appts drops below it
    first_cb = next(c for c in at.checkbox if c.key == "ind_is_first_patient")
    first_cb.uncheck().run()
    appts_w = next(w for w in at.number_input if w.key == "ind_prior_appts")
    appts_w.set_value(5).run()
    noshows_w = next(w for w in at.number_input if w.key == "ind_prior_noshows")
    assert noshows_w.max == 5
    noshows_w.set_value(4).run()

    appts_w = next(w for w in at.number_input if w.key == "ind_prior_appts")
    appts_w.set_value(2).run()
    assert len(at.exception) == 0
    noshows_w = next(w for w in at.number_input if w.key == "ind_prior_noshows")
    assert noshows_w.value == 2


def test_prediction_mode_b_single_row_csv_and_warnings():
    at = AppTest.from_file(APP_ENTRYPOINT, default_timeout=45)
    at.run()
    at.sidebar.radio[0].set_value("No-Show Prediction & Explainability").run()
    at.radio[0].set_value("Bulk Batch Prediction (CSV Upload)").run()
    assert len(at.exception) == 0

    csv_bytes = (
        "appointment_id,patient_id,scheduled_day,appointment_day,age,gender,prior_appointments,prior_noshows\n"
        "9001,5001,2026-11-01,2026-11-15,34,F,3,1\n"
    ).encode("utf-8")

    at.file_uploader[0].upload("single_row.csv", csv_bytes, "text/csv").run()
    assert len(at.exception) == 0, f"1-row CSV crashed Mode B: {[e.value for e in at.exception]}"

    # Surfaces warning about defaulted days_since_last_appointment
    info_msgs = "\n".join(i.value for i in at.info)
    assert "days_since_last_appointment" in info_msgs

    # Selectbox works with 1 row and SHAP button generates explanation cleanly
    row_sel = next(s for s in at.selectbox if s.key == "batch_explain_row_idx")
    assert len(row_sel.options) == 1
    explain_btn = next(b for b in at.button if "Generate SHAP Explanation" in b.label)
    explain_btn.click().run()
    assert len(at.exception) == 0


# ---------------------------------------------------------------------------
# 2. Feature Builder: NaN / String bools / Invalid gender / Pre-engineered checks
# ---------------------------------------------------------------------------
def test_raw_batch_csv_parses_nan_and_string_booleans_and_rejects_bad_tokens():
    df_raw = pd.DataFrame([
        {
            "appointment_id": 1,
            "scheduled_day": "2026-11-01",
            "appointment_day": "2026-11-10",
            "age": 35,
            "gender": "F",
            "scholarship": np.nan,
            "hypertension": np.nan,
            "diabetes": "false",
            "alcoholism": "no",
            "handicap": np.nan,
            "prior_appointments": np.nan,
            "prior_noshows": np.nan,
        },
        {
            "appointment_id": 2,
            "scheduled_day": "2026-11-01",
            "appointment_day": "2026-11-10",
            "age": 40,
            "gender": "Male",
            "scholarship": "0",
            "hypertension": "1",
            "diabetes": "true",
            "alcoholism": "yes",
            "handicap": 1,
            "prior_appointments": 2,
            "prior_noshows": 1,
            # Missing days_since_last_appointment -> defaults to 30 + warning
        },
        {
            "appointment_id": 3,
            "scheduled_day": "2026-11-01",
            "appointment_day": "2026-11-10",
            "age": "abc",  # Should isolate cleanly without crashing
            "gender": "F",
        },
        {
            "appointment_id": 4,
            "scheduled_day": "2026-11-01",
            "appointment_day": "2026-11-10",
            "age": 29,
            "gender": "Unknown",  # Should NOT silently map to Male
        },
        {
            "appointment_id": 5,
            "scheduled_day": "2026-11-01",
            "appointment_day": "2026-11-10",
            "age": 29,
            "gender": "M",
            "scholarship": "maybe",  # Invalid boolean token
        },
    ])

    valid_df, invalid_df, warnings = validate_and_prepare_batch_csv(df_raw)
    assert len(valid_df) == 2
    assert len(invalid_df) == 3

    row1 = valid_df[valid_df["appointment_id"] == 1].iloc[0]
    assert row1["scholarship"] == 0
    assert row1["hypertension"] == 0
    assert row1["diabetes"] == 0
    assert row1["alcoholism"] == 0
    assert row1["has_handicap"] == 0
    assert row1["is_first_appointment"] == 1

    row2 = valid_df[valid_df["appointment_id"] == 2].iloc[0]
    assert row2["scholarship"] == 0
    assert row2["hypertension"] == 1
    assert row2["diabetes"] == 1
    assert row2["alcoholism"] == 1
    assert row2["days_since_last_appointment"] == 30
    assert any("days_since_last_appointment" in w for w in warnings)


def test_derive_individual_features_rejects_unrecognized_or_missing_gender():
    today = date(2026, 11, 15)
    for bad_gender in ("X", "", None, np.nan, True):
        with pytest.raises(ValueError, match="gender"):
            derive_individual_features(
                age=30,
                gender_str=bad_gender,
                scholarship=False,
                hypertension=False,
                diabetes=False,
                alcoholism=False,
                handicap_level=0,
                scheduled_dt=today,
                appointment_dt=today + timedelta(days=5),
                is_first_time=True,
            )


def test_pre_engineered_batch_csv_validates_all_17_features_and_cross_fields():
    base_row = {
        "age": 45,
        "gender": 1,
        "scholarship": 0,
        "hypertension": 1,
        "diabetes": 0,
        "alcoholism": 0,
        "has_handicap": 0,
        "lead_days": 10,
        "same_day_booking": 0,
        "appointment_dow": 2,
        "scheduled_dow": 0,
        "appointment_month": 5,
        "prior_appointments": 2,
        "prior_noshows": 1,
        "prior_noshow_rate": 0.5,
        "days_since_last_appointment": 20,
        "is_first_appointment": 0,
    }

    bad_variants = [
        {**base_row, "prior_noshow_rate": 1.2},                 # Out of [0, 1]
        {**base_row, "appointment_dow": 7},                     # Out of 0..6
        {**base_row, "scheduled_dow": -1},                      # Out of 0..6
        {**base_row, "appointment_month": 13},                  # Out of 1..12
        {**base_row, "scholarship": 2},                         # Invalid binary flag
        {**base_row, "same_day_booking": 1},                    # Contradicts lead_days=10
        {**base_row, "is_first_appointment": 1},                # Contradicts prior_appointments=2
        {**base_row, "prior_appointments": 0, "prior_noshows": 0, "prior_noshow_rate": 0.0, "days_since_last_appointment": -1},  # Contradicts is_first=0
        {**base_row, "age": np.nan},                            # Null approved feature
    ]

    df_eng = pd.DataFrame([base_row] + bad_variants)
    valid_df, invalid_df, _ = validate_and_prepare_batch_csv(df_eng)
    assert len(valid_df) == 1
    assert len(invalid_df) == len(bad_variants)


# ---------------------------------------------------------------------------
# 3. Model Service & Analytics: Bool/Inf Rejection, Empty DataFrame, Chart Labels
# ---------------------------------------------------------------------------
def test_bool_and_inf_rejected_across_risk_tier_and_brackets():
    for bad_prob in (True, False, np.bool_(True)):
        with pytest.raises(ValueError):
            get_risk_tier(bad_prob)

    for bad_age in (True, False, np.bool_(False), float("inf"), float("-inf"), "30"):
        with pytest.raises(ValueError):
            get_age_bracket(bad_age)

    for bad_lead in (True, False, np.bool_(True), float("inf"), float("-inf"), "5"):
        with pytest.raises(ValueError):
            get_lead_time_bracket(bad_lead)


def test_model_service_threshold_bounds_and_empty_batch():
    today = date(2026, 11, 15)
    feat = derive_individual_features(
        age=30, gender_str="F", scholarship=False, hypertension=False,
        diabetes=False, alcoholism=False, handicap_level=0,
        scheduled_dt=today, appointment_dt=today + timedelta(days=5),
        is_first_time=True,
    )
    for bad_thresh in (-0.1, 1.1, True, float("nan")):
        with pytest.raises(ValueError):
            predict_single(feat, threshold=bad_thresh)

    empty_df = pd.DataFrame(columns=APPROVED_FEATURES)
    empty_out = predict_batch(empty_df, threshold=0.15)
    assert empty_out.empty
    for col in (
        "predicted_noshow_prob",
        "predicted_attend_prob",
        "flagged_for_intervention",
        "risk_tier",
        "recommended_action",
        "threshold_evaluated",
    ):
        assert col in empty_out.columns


def test_analytics_charts_no_nan_labels_dynamic_range_and_sunday_annotation():
    df_sub = pd.DataFrame([
        {
            "appointment_day": pd.Timestamp("2016-05-02"),  # Monday
            "lead_days": 0,
            "age": 70,
            "no_show": 1,
            "hypertension": 1,
            "diabetes": 0,
            "alcoholism": 0,
            "scholarship": 0,
        }
    ])

    for fig in (
        plot_lead_time_risk(df_sub),
        plot_age_distribution_risk(df_sub),
        plot_weekday_risk(df_sub),
    ):
        trace = fig.data[0]
        texts = list(trace.text)
        assert all("nan" not in str(t).lower() for t in texts)
        assert "N/A" in texts
        assert trace.cliponaxis is False
        assert fig.layout.yaxis.range[1] >= 100.0

    fig_dow = plot_weekday_risk(df_sub)
    assert any("Sunday" in ann.text for ann in fig_dow.layout.annotations)

    fig_comorb = plot_comorbidity_comparison(df_sub)
    for tr in fig_comorb.data:
        assert not np.isnan(tr.y).any()


# ---------------------------------------------------------------------------
# 4. Overview & Analytics Pages (AppTest): Empty Gender, Regex, Tab 3, Neighbourhood
# ---------------------------------------------------------------------------
def test_overview_empty_gender_filter_and_baseline_details():
    at = AppTest.from_file(APP_ENTRYPOINT, default_timeout=45)
    at.run()
    assert len(at.exception) == 0

    markdown_all = "\n".join(m.value for m in at.markdown)
    assert "0 scheduled appointments" in markdown_all
    assert "20.19%" in markdown_all
    assert "79.81%" in markdown_all

    # Deselect both genders -> must render empty-filter warning, not full dataset
    at.multiselect[0].set_value([]).run()
    assert len(at.exception) == 0
    assert any("No appointments match" in w.value for w in at.warning)


def test_analytics_regex_search_neighbourhood_and_dynamic_tab3():
    at = AppTest.from_file(APP_ENTRYPOINT, default_timeout=45)
    at.run()
    at.sidebar.radio[0].set_value("Appointment Analytics").run()
    assert len(at.exception) == 0

    # Regex special characters must not raise re.error
    at.text_input[0].set_value("[(*?+").run()
    assert len(at.exception) == 0

    # Verify neighbourhood column is exposed and searchable
    at.text_input[0].set_value("JARDIM CAMBURI").run()
    assert len(at.exception) == 0
    explorer_df = at.dataframe[-1].value
    assert "neighbourhood" in explorer_df.columns
    assert len(explorer_df) > 0

    # Verify Tab 3 uses real engineered cohorts (not fabricated 56.2%)
    all_df_text = "\n".join(d.value.to_string() for d in at.dataframe)
    assert "56.2%" not in all_df_text
    assert "25.49%" in all_df_text


# ---------------------------------------------------------------------------
# 5. Optimization Page & Financial Engine: Callback, Zero Cap, CSV Export, Exact Marker
# ---------------------------------------------------------------------------
def test_optimization_restore_defaults_zero_capacity_and_dynamic_callout():
    at = AppTest.from_file(APP_ENTRYPOINT, default_timeout=45)
    at.run()
    at.sidebar.radio[0].set_value("Capacity & Financial Optimization").run()
    assert len(at.exception) == 0

    cap_w = next(w for w in at.number_input if w.key == "daily_cap")
    assert cap_w.min == 0

    # Modify assumptions away from defaults
    next(w for w in at.number_input if w.key == "cost_intervene").set_value(25.0).run()
    next(w for w in at.slider if w.key == "sel_threshold").set_value(0.35).run()
    next(w for w in at.number_input if w.key == "daily_cap").set_value(0).run()
    assert len(at.exception) == 0

    markdown_mod = "\n".join(m.value for m in at.markdown)
    assert "Selected threshold: <b>0.35</b>" in markdown_mod

    # Click restore defaults button
    restore_btn = next(b for b in at.button if b.key == "restore_defaults_btn")
    restore_btn.click().run()
    assert len(at.exception) == 0

    assert next(w for w in at.number_input if w.key == "cost_intervene").value == 10.0
    assert next(w for w in at.number_input if w.key == "cost_unfilled").value == 200.0
    assert next(w for w in at.slider if w.key == "outreach_eff").value == 30
    assert abs(next(w for w in at.slider if w.key == "sel_threshold").value - 0.15) < 1e-6
    assert next(w for w in at.number_input if w.key == "daily_cap").value == 500


def test_financial_engine_bounds_exact_marker_and_capacity_queue_filtering():
    y_true = [1, 0, 1, 0]
    y_prob = [0.80, 0.25, 0.155, 0.05]

    with pytest.raises(ValueError):
        evaluate_historical_cost(y_true, [0.5, 0.5])  # Mismatched length
    with pytest.raises(ValueError):
        evaluate_historical_cost(y_true, y_prob, threshold=1.5)
    with pytest.raises(ValueError):
        evaluate_prospective_cost(y_prob, effectiveness=-0.1)
    with pytest.raises(ValueError):
        evaluate_historical_cost(y_true, y_prob, c_intervene=-1.0)

    # Exact marker value on off-grid threshold 0.155
    _, fig, _ = generate_threshold_cost_curve(y_true, y_prob, selected_threshold=0.155)
    expected_cost = evaluate_historical_cost(y_true, y_prob, threshold=0.155)["total_cost"]
    selected_trace = [tr for tr in fig.data if "User Selected" in (tr.name or "")][0]
    assert selected_trace.x[0] == 0.155
    assert abs(selected_trace.y[0] - expected_cost) < 1e-6

    # Capacity > total flagged must never export unflagged patients
    df_preds = pd.DataFrame({
        "appointment_id": [1, 2, 3],
        "predicted_noshow_prob": [0.80, 0.50, 0.05],
        "flagged_for_intervention": [True, True, False],
    })
    with pytest.raises(ValueError):
        apply_capacity_constraint(df_preds, daily_capacity=True)

    prioritized, stats = apply_capacity_constraint(df_preds, daily_capacity=10)
    exported = prioritized[prioritized["flagged_for_intervention"] & prioritized["within_capacity"]]
    assert exported["appointment_id"].tolist() == [1, 2]
    assert stats["unreached_shortfall"] == 0


# ---------------------------------------------------------------------------
# 6. SHAP Charts, Data Loader, Style CSS, and Leakage Audit Parity
# ---------------------------------------------------------------------------
def test_shap_charts_cliponaxis_and_padding():
    today = date(2026, 11, 15)
    feat = derive_individual_features(
        age=52, gender_str="F", scholarship=False, hypertension=True,
        diabetes=True, alcoholism=False, handicap_level=0,
        scheduled_dt=today, appointment_dt=today + timedelta(days=22),
        is_first_time=False, prior_appts=4, prior_missed=2, days_since_last=45,
    )
    pred = predict_single(feat)
    exp = explain_single_prediction_probability(feat, pred["prob_noshow"])
    fig_local = create_local_waterfall_chart(exp)
    assert fig_local.data[0].cliponaxis is False
    assert fig_local.layout.xaxis.range is not None

    df_imp = pd.DataFrame({
        "original_feature": ["lead_days", "age"],
        "mean_abs_shap_pct": [10.8, 3.3],
    })
    fig_glob = create_global_importance_chart(df_imp)
    assert fig_glob.data[0].cliponaxis is False
    assert fig_glob.layout.xaxis.range[1] > 10.8


def test_style_css_and_data_loader_and_leakage_audit_schema(tmp_path):
    css_text = CSS_PATH.read_text(encoding="utf-8")
    assert ".badge-unknown" in css_text

    df_all = load_all_engineered_features()
    assert len(df_all) == 110521

    with pytest.raises(FileNotFoundError, match="engineer_features.py"):
        _require_artifact(tmp_path / "missing_file.csv", "steps/03_feature_engineering/engineer_features.py")

    audit_mod = importlib.import_module("steps.03_feature_engineering.audit_leakage_and_history")
    out_path = tmp_path / "leakage_audit_report.json"
    computed = audit_mod.run_leakage_audit(output_json_path=str(out_path))
    committed = json.loads(LEAKAGE_AUDIT_PATH.read_text(encoding="utf-8"))
    assert computed == committed
