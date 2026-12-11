"""
AI-Powered IoT Intrusion Detection and Cyber Threat Analytics Dashboard
========================================================================
Interactive multi-model Streamlit application for RT-IoT2022 network threat classification.
Loads and compares 5 pre-trained models: Decision Tree, KNN, Logistic Regression, SVM, Naive Bayes.
Uses pre-fitted ColumnTransformer (82 input features -> 92 processed features -> 12 attack classes).
"""

import os
import sys

# Auto-launch with Streamlit if executed directly via `python app.py` or IDE Run button
try:
    from streamlit.runtime import exists
    if not exists():
        import streamlit.web.cli as stcli
        sys.argv = ["streamlit", "run", os.path.abspath(__file__)]
        sys.exit(stcli.main())
except ImportError:
    pass

import math
import warnings
import numpy as np
import pandas as pd
import streamlit as st

# Ensure base directory is in sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from utils.model_loader import (
    MODEL_REGISTRY,
    DEFAULT_MODELS_DIR,
    load_feature_metadata,
    load_preprocessor_artifact,
    load_classifier_model,
)
from utils.preprocessing import (
    THREAT_LEVEL_MAPPING,
    THREAT_COLORS,
    READABLE_ATTACK_NAMES,
    PROTO_OPTIONS,
    SERVICE_OPTIONS,
    ATTACK_PROFILES,
    validate_input_data,
    preprocess_data,
    predict_with_model,
    predict_single_flow,
    calculate_evaluation_metrics,
)
from utils.analytics import (
    VALIDATION_BENCHMARK_DATA,
    plot_threat_distribution,
    plot_threat_level_donut,
    plot_model_comparison_bar,
    plot_confusion_matrix_heatmap,
    plot_feature_importance_top20,
    plot_score_distribution,
)
from utils.ui_components import (
    inject_custom_css,
    render_header,
    render_kpi_card,
    render_threat_badge,
)

# -----------------------------------------------------------------------------
# 1. STREAMLIT INITIALIZATION & THEMING
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="CyberGuard AI — IoT Threat Analytics",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()

# Session State Variables
if "uploaded_df" not in st.session_state:
    st.session_state.uploaded_df = None
if "uploaded_filename" not in st.session_state:
    st.session_state.uploaded_filename = None
if "results_summary" not in st.session_state:
    st.session_state.results_summary = None
if "download_df" not in st.session_state:
    st.session_state.download_df = None
if "eval_metrics" not in st.session_state:
    st.session_state.eval_metrics = None
if "active_model_name" not in st.session_state:
    st.session_state.active_model_name = "Decision Tree"
if "single_flow_result" not in st.session_state:
    st.session_state.single_flow_result = None

# -----------------------------------------------------------------------------
# 2. LOAD METADATA & PREPROCESSOR (CACHED)
# -----------------------------------------------------------------------------
feature_info, class_names, meta_status = load_feature_metadata()
preprocessor, prep_status = load_preprocessor_artifact()

# -----------------------------------------------------------------------------
# 3. SIDEBAR NAVIGATION & REAL-TIME MODEL SELECTOR
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div style="display: flex; align-items: center; gap: 10px; padding: 10px 0 16px 0; border-bottom: 1px solid #1E2D4A;">
            <span style="font-size: 2.2rem;">🛡️</span>
            <div>
                <div style="font-size: 1.25rem; font-weight: 800; color: #F8FAFC; letter-spacing: -0.02em;">
                    CyberGuard AI
                </div>
                <div style="font-size: 0.72rem; color: #38BDF8; font-family: 'JetBrains Mono', monospace;">
                    IoT THREAT MONITORING v3.0
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    # MODEL SELECTION (Dropdown) - Default: Decision Tree
    st.markdown("#### ⚙️ MODEL SELECTION")
    selected_model_name = st.selectbox(
        "Select Detection Model",
        options=["Decision Tree", "KNN", "Logistic Regression", "SVM", "Naive Bayes"],
        index=0,
        help="Select any of the 5 trained models. The dashboard will dynamically load that model and run live predictions.",
    )

    # INPUT MODE (Radio)
    st.markdown("#### 📥 INPUT MODE")
    input_mode = st.radio(
        "Choose Input Format",
        options=["Upload CSV", "Single Flow Detection"],
        index=0,
        help="Switch between batch CSV analysis and single network flow inspection.",
    )

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    # NAVIGATION
    st.markdown("#### 🧭 NAVIGATION")
    nav_page = st.radio(
        "Go to page",
        options=[
            "Overview",
            "Threat Detection",
            "Model Analysis",
            "Batch Analysis",
            "Feature Insights",
            "About",
        ],
        index=0,
    )

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

    # Loaded Model Telemetry Card
    st.markdown(
        """
        <div class="soc-card" style="padding: 14px 16px; margin-bottom: 8px;">
            <div style="font-size: 0.72rem; font-weight: 700; color: #94A3B8; text-transform: uppercase; margin-bottom: 8px;">
                ACTIVE PIPELINE TELEMETRY
            </div>
        """,
        unsafe_allow_html=True,
    )

    model_obj, model_meta = load_classifier_model(selected_model_name)

    if model_meta.get("success", False) and meta_status.get("success", False):
        st.markdown(
            f"""
            <div style="display: flex; flex-direction: column; gap: 6px; font-size: 0.76rem; font-family: 'JetBrains Mono', monospace;">
                <div style="display: flex; justify-content: space-between;">
                    <span style="color: #64748B;">SELECTED:</span>
                    <span style="color: #38BDF8; font-weight: 600;">{selected_model_name}</span>
                </div>
                <div style="display: flex; justify-content: space-between;">
                    <span style="color: #64748B;">INPUT DIM:</span>
                    <span style="color: #F8FAFC;">82 Features (80N + 2C)</span>
                </div>
                <div style="display: flex; justify-content: space-between;">
                    <span style="color: #64748B;">ENCODED DIM:</span>
                    <span style="color: #10B981; font-weight: 600;">92 Processed</span>
                </div>
                <div style="display: flex; justify-content: space-between;">
                    <span style="color: #64748B;">CLASSES:</span>
                    <span style="color: #F8FAFC;">12 Threat Types</span>
                </div>
                <div style="display: flex; justify-content: space-between;">
                    <span style="color: #64748B;">SCORE TYPE:</span>
                    <span style="color: #FBBF24;">{model_meta.get('score_type', 'Probability')}</span>
                </div>
                <div style="display: flex; justify-content: space-between;">
                    <span style="color: #64748B;">VAL ACCURACY:</span>
                    <span style="color: #10B981;">{model_meta.get('val_accuracy', 0)*100:.2f}%</span>
                </div>
                <div style="display: flex; justify-content: space-between;">
                    <span style="color: #64748B;">RETRAINING:</span>
                    <span style="color: #EF4444; font-weight: 600;">DISABLED (LOCKED)</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.error("Failed to load model artifacts. Verify dashboard_models directory.")

    st.markdown("</div>", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# GLOBAL HEADER
# -----------------------------------------------------------------------------
render_header(selected_model_name, model_meta)

if not meta_status.get("success", False) or not prep_status.get("success", False) or not model_meta.get("success", False):
    st.error(
        f"🚨 **Deployment Artifacts Error:**\n\n"
        f"Directory: `{DEFAULT_MODELS_DIR}`\n\n"
        f"Feature Info: {meta_status.get('error') or 'OK'}\n\n"
        f"Preprocessor: {prep_status.get('error') or 'OK'}\n\n"
        f"Model: {model_meta.get('error') or 'OK'}"
    )
    st.stop()

# -----------------------------------------------------------------------------
# DYNAMIC MODEL SWITCHING DETECTION & EXECUTION
# -----------------------------------------------------------------------------
# If the user switches models and a dataset is already in session_state,
# re-run the prediction pipeline immediately with the newly selected model!
if st.session_state.uploaded_df is not None:
    if st.session_state.active_model_name != selected_model_name:
        with st.spinner(f"Switching engine to {selected_model_name} and re-evaluating telemetry..."):
            X_proc, y_true, _ = preprocess_data(st.session_state.uploaded_df, feature_info, preprocessor)
            res_summary, down_df = predict_with_model(
                model_obj, X_proc, st.session_state.uploaded_df, model_meta
            )
            st.session_state.results_summary = res_summary
            st.session_state.download_df = down_df
            st.session_state.active_model_name = selected_model_name

            # Recalculate metrics if Attack_type exists
            if y_true is not None:
                st.session_state.eval_metrics = calculate_evaluation_metrics(
                    y_true, res_summary["Predicted Attack"], class_names
                )
            else:
                st.session_state.eval_metrics = None


# =============================================================================
# PAGE 1: OVERVIEW
# =============================================================================
if nav_page == "Overview":
    st.markdown("### 📊 Cyber Threat Situational Overview")
    st.markdown(
        f"High-level telemetry and intrusion threat breakdown powered by the **{selected_model_name}** engine."
    )

    has_data = st.session_state.results_summary is not None
    results = st.session_state.results_summary

    col1, col2, col3, col4, col5, col6 = st.columns(6)

    if has_data:
        total_flows = len(results)
        threat_count = int(results["Threat Level"].isin(["Critical", "High", "Medium"]).sum())
        threat_pct = (threat_count / total_flows) * 100
        safe_count = total_flows - threat_count
        score_type_label = model_meta.get("score_type", "Probability")

        with col1:
            render_kpi_card("Total Network Flows", f"{total_flows:,}", "Active batch records", "#38BDF8")
        with col2:
            render_kpi_card("Detected Threats", f"{threat_count:,}", "Attacks classified", "#EF4444")
        with col3:
            render_kpi_card("Normal / Baseline Flows", f"{safe_count:,}", "Benign baseline", "#10B981")
        with col4:
            render_kpi_card("Threat Ratio", f"{threat_pct:.1f}%", "Of total traffic", "#F97316")
        with col5:
            render_kpi_card("Selected Model", selected_model_name, f"Scoring: {score_type_label}", "#8B5CF6")
        with col6:
            render_kpi_card("Attack Classes", f"{len(class_names)} Classes", "RT-IoT2022 taxonomy", "#06B6D4")
    else:
        # Initial Overview State (Before CSV is uploaded)
        with col1:
            render_kpi_card("Total Network Flows", "0 Flows", "Upload CSV to evaluate", "#38BDF8")
        with col2:
            render_kpi_card("Detected Threats", "—", "Awaiting ingestion", "#EF4444")
        with col3:
            render_kpi_card("Active Model", selected_model_name, f"Val Acc: {model_meta['val_accuracy']*100:.2f}%", "#10B981")
        with col4:
            render_kpi_card("Validation Macro F1", f"{model_meta['val_macro_f1']*100:.2f}%", "Unweighted benchmark", "#F97316")
        with col5:
            render_kpi_card("Input Schema", "82 Features", "80 Num + 2 Cat (proto, service)", "#8B5CF6")
        with col6:
            render_kpi_card("Attack Classes", f"{len(class_names)} Types", "Critical, High & Med", "#06B6D4")

        st.caption(
            "ℹ️ *Note: Above baseline KPI metrics display the active model's validation benchmarks. Upload a CSV in Threat Detection to see live telemetry.*"
        )

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

    # Operational Charts or Overview Snapshot
    if has_data:
        c_left, c_right = st.columns([3, 2])
        with c_left:
            st.plotly_chart(plot_threat_distribution(results, selected_model_name), use_container_width=True)
        with c_right:
            st.plotly_chart(plot_threat_level_donut(results), use_container_width=True)
    else:
        col_arch, col_quick = st.columns([3, 2])
        with col_arch:
            st.markdown(
                """
                <div class="soc-card">
                    <div style="font-size: 0.95rem; font-weight: 700; color: #F8FAFC; margin-bottom: 12px; display: flex; align-items: center; gap: 8px;">
                        <span>⚙️</span> Production Multi-Model Inference Architecture
                    </div>
                    <div style="font-size: 0.85rem; color: #CBD5E1; line-height: 1.6;">
                        The dashboard connects directly to the pre-trained, frozen machine-learning pipeline:
                    </div>
                    <div style="margin-top: 14px; padding: 12px; background: rgba(15, 23, 42, 0.7); border-radius: 8px; font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; color: #38BDF8;">
                        Raw Network Flow CSV / Input Form<br>
                        &nbsp;&nbsp;&nbsp;&nbsp;↓<br>
                        Schema Validation (Verifies 80 numeric + 2 categorical features)<br>
                        &nbsp;&nbsp;&nbsp;&nbsp;↓<br>
                        Extract Ground Truth (If Attack_type exists, isolate for evaluation)<br>
                        &nbsp;&nbsp;&nbsp;&nbsp;↓<br>
                        ColumnTransformer (StandardScaler for 80 num + OneHotEncoder for proto/service)<br>
                        &nbsp;&nbsp;&nbsp;&nbsp;↓<br>
                        Processed Feature Space (Exact 92 features)<br>
                        &nbsp;&nbsp;&nbsp;&nbsp;↓<br>
                        Selected Trained Model (.predict on X_processed)<br>
                        &nbsp;&nbsp;&nbsp;&nbsp;↓<br>
                        Threat Severity Mapping (Critical / High / Medium) & Telemetry
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col_quick:
            st.markdown(
                """
                <div class="soc-card">
                    <div style="font-size: 0.95rem; font-weight: 700; color: #F8FAFC; margin-bottom: 12px;">
                        ⚡ Quick Evaluation Presets
                    </div>
                    <div style="font-size: 0.82rem; color: #CBD5E1; line-height: 1.5; margin-bottom: 16px;">
                        Evaluate all 5 machine learning models immediately using pre-packaged RT-IoT2022 verification samples:
                    </div>
                """,
                unsafe_allow_html=True,
            )

            sample_labeled = os.path.join(BASE_DIR, "sample_data", "sample_iot_traffic_all_classes.csv")
            sample_unlabeled = os.path.join(BASE_DIR, "sample_data", "sample_iot_traffic_unlabeled.csv")

            if os.path.exists(sample_labeled):
                if st.button("🚀 Load Labeled Multi-Class Sample (120 Flows)"):
                    df_sample = pd.read_csv(sample_labeled)
                    st.session_state.uploaded_df = df_sample
                    st.session_state.uploaded_filename = "sample_iot_traffic_all_classes.csv"
                    X_proc, y_true, _ = preprocess_data(df_sample, feature_info, preprocessor)
                    res_summary, down_df = predict_with_model(model_obj, X_proc, df_sample, model_meta)
                    st.session_state.results_summary = res_summary
                    st.session_state.download_df = down_df
                    st.session_state.active_model_name = selected_model_name
                    st.session_state.eval_metrics = calculate_evaluation_metrics(
                        y_true, res_summary["Predicted Attack"], class_names
                    )
                    st.success("✓ Loaded labeled dataset with all 12 classes! View evaluation metrics in Threat Detection.")
                    st.rerun()

            if os.path.exists(sample_unlabeled):
                if st.button("🧪 Load Unlabeled Operational Traffic (120 Flows)"):
                    df_unlab = pd.read_csv(sample_unlabeled)
                    st.session_state.uploaded_df = df_unlab
                    st.session_state.uploaded_filename = "sample_iot_traffic_unlabeled.csv"
                    X_proc, _, _ = preprocess_data(df_unlab, feature_info, preprocessor)
                    res_summary, down_df = predict_with_model(model_obj, X_proc, df_unlab, model_meta)
                    st.session_state.results_summary = res_summary
                    st.session_state.download_df = down_df
                    st.session_state.active_model_name = selected_model_name
                    st.session_state.eval_metrics = None
                    st.success("✓ Loaded unlabeled dataset! Prediction pipeline executed.")
                    st.rerun()

            st.markdown("</div>", unsafe_allow_html=True)

    # Model Performance Preview Card on Overview
    st.markdown("#### 🎯 Active Model Benchmark Snapshot")
    c_m1, c_m2, c_m3, c_m4 = st.columns(4)
    with c_m1:
        render_kpi_card("Validation Accuracy", f"{model_meta['val_accuracy']*100:.2f}%", f"{selected_model_name} validation", "#10B981")
    with c_m2:
        render_kpi_card("Weighted F1-Score", f"{model_meta['val_weighted_f1']*100:.2f}%", "Support-adjusted", "#38BDF8")
    with c_m3:
        render_kpi_card("Macro F1-Score", f"{model_meta['val_macro_f1']*100:.2f}%", "Unweighted cross-class", "#F97316")
    with c_m4:
        best_str = "YES — Production Model" if model_meta.get("is_best", False) else "Comparative Baseline"
        render_kpi_card("Top Performer", best_str, "Benchmark ranking", "#8B5CF6")


# =============================================================================
# PAGE 2: THREAT DETECTION
# =============================================================================
elif nav_page == "Threat Detection":
    st.markdown("### 🔍 Threat Detection Engine")
    st.markdown(
        f"Active Model: **{selected_model_name}** ({model_meta['description']}). "
        f"Input Mode: **{input_mode}**."
    )

    # -------------------------------------------------------------------------
    # MODE A: UPLOAD CSV
    # -------------------------------------------------------------------------
    if input_mode == "Upload CSV":
        st.markdown("#### 1. Ingest Network Traffic Dataset")
        col_up1, col_up2 = st.columns([3, 1])

        with col_up1:
            uploaded_file = st.file_uploader(
                "Upload Network Flow CSV (82 Features + Optional Attack_type)",
                type=["csv"],
                key="threat_csv_uploader",
                help="CSV containing 80 numerical features and proto/service. Attack_type is optional for evaluation.",
            )
        with col_up2:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            sample_labeled = os.path.join(BASE_DIR, "sample_data", "sample_iot_traffic_all_classes.csv")
            if os.path.exists(sample_labeled):
                if st.button("🧪 Use Sample 12-Class Dataset"):
                    df_sample = pd.read_csv(sample_labeled)
                    st.session_state.uploaded_df = df_sample
                    st.session_state.uploaded_filename = "sample_iot_traffic_all_classes.csv"
                    X_proc, y_true, _ = preprocess_data(df_sample, feature_info, preprocessor)
                    res_summary, down_df = predict_with_model(model_obj, X_proc, df_sample, model_meta)
                    st.session_state.results_summary = res_summary
                    st.session_state.download_df = down_df
                    st.session_state.active_model_name = selected_model_name
                    st.session_state.eval_metrics = calculate_evaluation_metrics(
                        y_true, res_summary["Predicted Attack"], class_names
                    )
                    st.rerun()

        if uploaded_file is not None:
            try:
                raw_df = pd.read_csv(uploaded_file)
                st.session_state.uploaded_df = raw_df
                st.session_state.uploaded_filename = uploaded_file.name
            except Exception as e:
                st.error(f"Error reading CSV file: {str(e)}")

        # Validate and Process
        if st.session_state.uploaded_df is not None:
            current_df = st.session_state.uploaded_df
            val_res = validate_input_data(current_df, feature_info)

            st.markdown("---")
            st.markdown("#### 2. Schema Audit & Compatibility Check")

            v1, v2, v3, v4, v5 = st.columns(5)
            with v1:
                st.metric("Total Rows", f"{val_res['rows']:,}")
            with v2:
                st.metric("Total Columns", val_res["cols"])
            with v3:
                st.metric("Required Features", f"{len(val_res['present_columns'])} / 82")
            with v4:
                st.metric("Missing Columns", len(val_res["missing_columns"]))
            with v5:
                gt_text = "PRESENT (Evaluating)" if val_res["has_ground_truth"] else "ABSENT (Prediction Only)"
                st.metric("Ground Truth (Attack_type)", gt_text)

            if not val_res["is_valid"]:
                st.error(
                    f"✗ Dataset is incompatible: Missing **{len(val_res['missing_columns'])}** required features. "
                    "Prediction halted to prevent silent column mismatch."
                )
                with st.expander("🚨 View Missing Columns List", expanded=True):
                    st.write(val_res["missing_columns"])
            else:
                st.markdown(
                    """
                    <div style="background: rgba(16, 185, 129, 0.15); border: 1px solid #10B981; border-radius: 8px; padding: 12px 18px; color: #34D399; font-weight: 600; margin: 12px 0;">
                        ✓ Dataset validated: All 82 required features (80 numerical + proto + service) present.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if len(val_res["extra_columns"]) > 0:
                    with st.expander(f"ℹ️ {len(val_res['extra_columns'])} Non-required columns ignored safely"):
                        st.write(val_res["extra_columns"])

                # Run Prediction Button
                if st.button(f"🚀 Classify Network Flows with {selected_model_name}", key="btn_run_detection"):
                    with st.spinner(f"Executing ColumnTransformer and {selected_model_name} inference..."):
                        X_proc, y_true, _ = preprocess_data(current_df, feature_info, preprocessor)
                        res_summary, down_df = predict_with_model(
                            model_obj, X_proc, current_df, model_meta
                        )
                        st.session_state.results_summary = res_summary
                        st.session_state.download_df = down_df
                        st.session_state.active_model_name = selected_model_name

                        if y_true is not None:
                            st.session_state.eval_metrics = calculate_evaluation_metrics(
                                y_true, res_summary["Predicted Attack"], class_names
                            )
                        else:
                            st.session_state.eval_metrics = None

                    st.success(f"✓ Classification complete! Processed {len(res_summary):,} network flows.")
                    st.rerun()

        # Display Results & Ground Truth Evaluation
        if st.session_state.results_summary is not None:
            st.markdown("---")
            st.markdown(f"#### 3. Classification Results (`{st.session_state.uploaded_filename}` via {selected_model_name})")

            # Ground Truth Evaluation Section (Only if Attack_type exists)
            if st.session_state.eval_metrics is not None:
                em = st.session_state.eval_metrics
                st.markdown(
                    """
                    <div style="background: rgba(14, 165, 233, 0.12); border-left: 4px solid #38BDF8; padding: 12px 18px; border-radius: 6px; margin-bottom: 16px;">
                        <span style="font-weight: 700; color: #38BDF8;">Ground-Truth Evaluation Detected:</span>
                        <span style="color: #CBD5E1; margin-left: 8px;">
                            The uploaded CSV includes <code>Attack_type</code>. Displaying empirical classification metrics and confusion matrix.
                        </span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Metrics Row
                m1, m2, m3, m4, m5 = st.columns(5)
                with m1:
                    render_kpi_card("Batch Accuracy", f"{em['accuracy']*100:.2f}%", "Overall accuracy", "#10B981")
                with m2:
                    render_kpi_card("Weighted Precision", f"{em['weighted_precision']*100:.2f}%", "Support-adjusted", "#38BDF8")
                with m3:
                    render_kpi_card("Weighted Recall", f"{em['weighted_recall']*100:.2f}%", "Support-adjusted", "#3B82F6")
                with m4:
                    render_kpi_card("Weighted F1", f"{em['weighted_f1']*100:.2f}%", "Harmonic mean", "#8B5CF6")
                with m5:
                    render_kpi_card("Macro F1-Score", f"{em['macro_f1']*100:.2f}%", "Unweighted 12 classes", "#F97316")

                # Confusion Matrix & Classification Report Tabs
                tab_cm, tab_rep = st.tabs(["Confusion Matrix Heatmap", "Detailed Classification Report"])
                with tab_cm:
                    st.plotly_chart(
                        plot_confusion_matrix_heatmap(em["confusion_matrix"], class_names, selected_model_name),
                        use_container_width=True,
                    )
                with tab_rep:
                    st.dataframe(em["classification_report_df"], use_container_width=True, hide_index=True)

            else:
                st.markdown(
                    """
                    <div style="background: rgba(100, 116, 139, 0.15); border-left: 4px solid #94A3B8; padding: 12px 18px; border-radius: 6px; margin-bottom: 16px;">
                        <span style="font-weight: 700; color: #94A3B8;">Operational Mode (Unlabeled Data):</span>
                        <span style="color: #CBD5E1; margin-left: 8px;">
                            <code>Attack_type</code> is absent from input data. Model is performing real-time threat classification.
                        </span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # Quick Visual Overview
            c_dist1, c_dist2 = st.columns([3, 2])
            with c_dist1:
                st.plotly_chart(
                    plot_threat_distribution(st.session_state.results_summary, selected_model_name),
                    use_container_width=True,
                )
            with c_dist2:
                st.plotly_chart(
                    plot_threat_level_donut(st.session_state.results_summary),
                    use_container_width=True,
                )

    # -------------------------------------------------------------------------
    # MODE B: SINGLE FLOW DETECTION
    # -------------------------------------------------------------------------
    elif input_mode == "Single Flow Detection":
        st.markdown("#### Single Flow Inspection Form")
        st.markdown(
            "Input individual network-flow attributes to evaluate through the selected machine-learning model."
        )

        col_form, col_result = st.columns([1, 1])

        sample_single_path = os.path.join(BASE_DIR, "sample_data", "sample_single_flow.csv")
        sample_single_data = {}
        if os.path.exists(sample_single_path):
            sample_single_data = pd.read_csv(sample_single_path).iloc[0].to_dict()

        with col_form:
            st.markdown("##### 📝 Flow Parameters (80 Numerical + 2 Categorical)")

            if st.button("🧪 Pre-fill with Sample Flow Data"):
                st.session_state.prefill_data = sample_single_data
                st.success("✓ Pre-filled form with sample IoT flow attributes!")

            prefill = st.session_state.get("prefill_data", sample_single_data)

            # Form inputs
            with st.form("single_flow_form"):
                col_c1, col_c2 = st.columns(2)
                with col_c1:
                    proto_val = st.selectbox(
                        "Protocol (proto)",
                        options=PROTO_OPTIONS,
                        index=PROTO_OPTIONS.index(str(prefill.get("proto", "tcp")).lower())
                        if str(prefill.get("proto", "tcp")).lower() in PROTO_OPTIONS
                        else 0,
                    )
                with col_c2:
                    service_val = st.selectbox(
                        "Service (service)",
                        options=SERVICE_OPTIONS,
                        index=SERVICE_OPTIONS.index(str(prefill.get("service", "-")).lower())
                        if str(prefill.get("service", "-")).lower() in SERVICE_OPTIONS
                        else 0,
                    )

                # Tabs for numerical inputs
                tab_port, tab_pkts, tab_flags, tab_payload = st.tabs([
                    "Ports & Duration",
                    "Packets & Rates",
                    "TCP Flags & Windows",
                    "Payload & Timing",
                ])

                num_inputs = {}
                with tab_port:
                    cp1, cp2 = st.columns(2)
                    with cp1:
                        num_inputs["id.orig_p"] = st.number_input("Source Port (id.orig_p)", value=float(prefill.get("id.orig_p", 54321.0)))
                        num_inputs["id.resp_p"] = st.number_input("Destination Port (id.resp_p)", value=float(prefill.get("id.resp_p", 80.0)))
                    with cp2:
                        num_inputs["flow_duration"] = st.number_input("Flow Duration (sec)", value=float(prefill.get("flow_duration", 0.05)))
                        num_inputs["down_up_ratio"] = st.number_input("Down/Up Ratio", value=float(prefill.get("down_up_ratio", 0.0)))

                with tab_pkts:
                    cpk1, cpk2 = st.columns(2)
                    with cpk1:
                        num_inputs["fwd_pkts_tot"] = st.number_input("Fwd Packets Total", value=float(prefill.get("fwd_pkts_tot", 5.0)))
                        num_inputs["bwd_pkts_tot"] = st.number_input("Bwd Packets Total", value=float(prefill.get("bwd_pkts_tot", 0.0)))
                        num_inputs["fwd_data_pkts_tot"] = st.number_input("Fwd Data Packets", value=float(prefill.get("fwd_data_pkts_tot", 0.0)))
                    with cpk2:
                        num_inputs["fwd_pkts_per_sec"] = st.number_input("Fwd Packets / sec", value=float(prefill.get("fwd_pkts_per_sec", 100.0)))
                        num_inputs["bwd_pkts_per_sec"] = st.number_input("Bwd Packets / sec", value=float(prefill.get("bwd_pkts_per_sec", 0.0)))
                        num_inputs["flow_pkts_per_sec"] = st.number_input("Flow Packets / sec", value=float(prefill.get("flow_pkts_per_sec", 100.0)))

                with tab_flags:
                    cf1, cf2 = st.columns(2)
                    with cf1:
                        num_inputs["flow_SYN_flag_count"] = st.number_input("SYN Flags", value=float(prefill.get("flow_SYN_flag_count", 1.0)))
                        num_inputs["flow_FIN_flag_count"] = st.number_input("FIN Flags", value=float(prefill.get("flow_FIN_flag_count", 0.0)))
                        num_inputs["fwd_PSH_flag_count"] = st.number_input("PSH Flags", value=float(prefill.get("fwd_PSH_flag_count", 0.0)))
                        num_inputs["fwd_URG_flag_count"] = st.number_input("URG Flags", value=float(prefill.get("fwd_URG_flag_count", 0.0)))
                    with cf2:
                        num_inputs["fwd_init_window_size"] = st.number_input("Fwd Init Window Size", value=float(prefill.get("fwd_init_window_size", 1024.0)))
                        num_inputs["fwd_last_window_size"] = st.number_input("Fwd Last Window Size", value=float(prefill.get("fwd_last_window_size", 1024.0)))
                        num_inputs["fwd_header_size_tot"] = st.number_input("Fwd Header Size Total", value=float(prefill.get("fwd_header_size_tot", 160.0)))
                        num_inputs["fwd_header_size_min"] = st.number_input("Fwd Header Size Min", value=float(prefill.get("fwd_header_size_min", 32.0)))

                with tab_payload:
                    cpl1, cpl2 = st.columns(2)
                    with cpl1:
                        num_inputs["flow_pkts_payload.avg"] = st.number_input("Flow Payload Avg", value=float(prefill.get("flow_pkts_payload.avg", 0.0)))
                        num_inputs["flow_pkts_payload.max"] = st.number_input("Flow Payload Max", value=float(prefill.get("flow_pkts_payload.max", 0.0)))
                        num_inputs["flow_pkts_payload.min"] = st.number_input("Flow Payload Min", value=float(prefill.get("flow_pkts_payload.min", 0.0)))
                    with cpl2:
                        num_inputs["flow_iat.avg"] = st.number_input("Flow IAT Avg", value=float(prefill.get("flow_iat.avg", 0.001)))
                        num_inputs["flow_iat.min"] = st.number_input("Flow IAT Min", value=float(prefill.get("flow_iat.min", 0.0001)))
                        num_inputs["payload_bytes_per_second"] = st.number_input("Payload Bytes / sec", value=float(prefill.get("payload_bytes_per_second", 0.0)))

                # Populate remaining numerical features with defaults from prefill
                for feat in feature_info.get("numeric_features", []):
                    if feat not in num_inputs:
                        num_inputs[feat] = float(prefill.get(feat, 0.0))

                submit_btn = st.form_submit_button("⚡ DETECT THREAT")

            if submit_btn:
                flow_payload = num_inputs.copy()
                flow_payload["proto"] = proto_val
                flow_payload["service"] = service_val

                single_res = predict_single_flow(
                    flow_payload, feature_info, preprocessor, model_obj, model_meta
                )
                st.session_state.single_flow_result = single_res

        with col_result:
            st.markdown("##### 🛡️ Threat Assessment Verdict")
            if st.session_state.single_flow_result is not None:
                sr = st.session_state.single_flow_result
                threat_level = sr["threat_level"]
                pred_class = sr["prediction"]
                disp_name = sr["display_name"]
                score_display = sr["score_display"]
                profile = sr["profile"]

                alert_box_class = f"threat-alert-{threat_level.lower()}"
                badge_html = render_threat_badge(threat_level)

                st.markdown(
                    f"""
                    <div class="threat-alert-box {alert_box_class}">
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                            <span style="font-size: 0.8rem; font-weight: 700; color: #94A3B8; text-transform: uppercase;">
                                CLASSIFIER: {selected_model_name.upper()}
                            </span>
                            {badge_html}
                        </div>
                        <div style="font-family: 'JetBrains Mono', monospace; font-size: 1.6rem; font-weight: 800; color: #FFFFFF; margin-bottom: 2px;">
                            {pred_class}
                        </div>
                        <div style="font-size: 1.05rem; font-weight: 600; color: #38BDF8; margin-bottom: 12px;">
                            {disp_name}
                        </div>
                        <div style="display: flex; gap: 20px; font-family: 'JetBrains Mono', monospace; font-size: 0.85rem; color: #CBD5E1; border-top: 1px solid rgba(255,255,255,0.1); padding-top: 10px;">
                            <div>
                                <span style="color: #64748B;">THREAT LEVEL:</span>
                                <span style="font-weight: 700; color: {THREAT_COLORS.get(threat_level, '#F8FAFC')};"> {threat_level.upper()}</span>
                            </div>
                            <div>
                                <span style="color: #64748B;">PREDICTION SCORE:</span>
                                <span style="font-weight: 700; color: #10B981;"> {score_display}</span>
                            </div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Top 3 Candidates
                if sr["top_3"]:
                    st.markdown("###### Top Candidate Class Scores")
                    for cand in sr["top_3"]:
                        c1, c2 = st.columns([3, 1])
                        with c1:
                            if sr["is_proba"]:
                                st.progress(float(cand["val"]))
                            st.caption(f"{cand['display']} (`{cand['class']}`)")
                        with c2:
                            st.markdown(
                                f"<div style='font-family: monospace; font-size: 0.95rem; font-weight: 700; color: #38BDF8;'>{cand['score_text']}</div>",
                                unsafe_allow_html=True,
                            )

                # Remediation
                st.markdown(
                    f"""
                    <div class="soc-card" style="margin-top: 14px;">
                        <div style="font-size: 0.78rem; font-weight: 700; color: #94A3B8; text-transform: uppercase;">
                            SOC MITRE ATT&CK & MITIGATION
                        </div>
                        <div style="font-size: 0.85rem; margin-top: 4px; color: #F8FAFC;">
                            <b>Category:</b> {profile['category']} &nbsp;|&nbsp; <b>ID:</b> <code>{profile['mitre_id']}</code>
                        </div>
                        <div style="font-size: 0.82rem; margin-top: 4px; color: #CBD5E1;">
                            <b>Description:</b> {profile['desc']}
                        </div>
                        <div style="font-size: 0.82rem; margin-top: 4px; color: #34D399;">
                            <b>Recommended SOC Action:</b> {profile['mitigation']}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    """
                    <div class="soc-card" style="text-align: center; padding: 40px 20px;">
                        <div style="font-size: 2.5rem; margin-bottom: 12px;">🛡️</div>
                        <div style="font-size: 1.05rem; font-weight: 600; color: #F8FAFC;">
                            Awaiting Flow Parameters
                        </div>
                        <div style="font-size: 0.85rem; color: #94A3B8; margin-top: 6px;">
                            Click <b>Pre-fill with Sample Flow Data</b> and press <b>DETECT THREAT</b> to classify.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


# =============================================================================
# PAGE 3: MODEL ANALYSIS
# =============================================================================
elif nav_page == "Model Analysis":
    st.markdown("### 🏆 Comparative Model Benchmark & Analysis")
    st.markdown(
        "Empirical validation performance comparison across all 5 trained machine learning models "
        "on the RT-IoT2022 validation set."
    )

    # Highlight Banner for Selected Production Model
    st.markdown(
        """
        <div style="background: rgba(16, 185, 129, 0.12); border-left: 4px solid #10B981; padding: 14px 20px; border-radius: 8px; margin-bottom: 20px;">
            <div style="font-weight: 700; color: #34D399; font-size: 0.95rem;">
                ✓ Decision Tree Selected as Top Production Classifier
            </div>
            <div style="font-size: 0.86rem; color: #CBD5E1; margin-top: 4px;">
                The <b>Decision Tree</b> achieved the strongest validation performance among all evaluated models with <b>99.75% Accuracy</b> and <b>96.94% Macro F1-Score</b>, demonstrating superior sensitivity on rare attack vectors without requiring prohibitive inference compute.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Grouped Bar Chart
    st.plotly_chart(plot_model_comparison_bar(), use_container_width=True)

    # Detailed Table
    st.markdown("#### 📋 Experimental Validation Performance Table")
    df_comp = pd.DataFrame(VALIDATION_BENCHMARK_DATA)
    df_disp = df_comp.copy()
    df_disp["Accuracy"] = df_disp["Accuracy"].apply(lambda v: f"{v*100:.2f}%")
    df_disp["Weighted F1"] = df_disp["Weighted F1"].apply(lambda v: f"{v*100:.2f}%")
    df_disp["Macro F1"] = df_disp["Macro F1"].apply(lambda v: f"{v*100:.2f}%")
    st.table(df_disp)

    # Model In-Depth Discussion Cards
    col_d1, col_d2 = st.columns(2)
    with col_d1:
        st.markdown(
            """
            <div class="soc-card">
                <div style="font-weight: 700; color: #38BDF8; margin-bottom: 8px;">
                    1. Decision Tree vs K-Nearest Neighbors (KNN)
                </div>
                <div style="font-size: 0.83rem; color: #CBD5E1; line-height: 1.6;">
                    KNN achieved competitive accuracy (99.68%) and Macro F1 (95.90%), but requires storing the entire training set in memory (61.4 MB artifact) and computes pairwise Euclidean distances for every test query. The Decision Tree executes splits in microseconds, making it vastly superior for real-time line-rate IoT SOC monitoring.
                </div>
            </div>
            <div class="soc-card">
                <div style="font-weight: 700; color: #38BDF8; margin-bottom: 8px;">
                    2. Linear Classifiers (Logistic Regression & LinearSVC)
                </div>
                <div style="font-size: 0.83rem; color: #CBD5E1; line-height: 1.6;">
                    Both Logistic Regression (81.19% Macro F1) and SVM (83.45% Macro F1) attained high overall accuracy (>98.6%) because of the dominant <code>DOS_SYN_Hping</code> class, but struggled on minority classes (e.g. <code>Wipro_bulb</code> and stealth scans) due to non-linear boundary constraints in the feature space.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_d2:
        st.markdown(
            """
            <div class="soc-card">
                <div style="font-weight: 700; color: #38BDF8; margin-bottom: 8px;">
                    3. Naive Bayes Limitations
                </div>
                <div style="font-size: 0.83rem; color: #CBD5E1; line-height: 1.6;">
                    Gaussian Naive Bayes achieved 90.11% accuracy but a poor Macro F1 of only 58.86%. Network flow features exhibit extreme collinearity (e.g., packet rates, byte totals, duration), violating Naive Bayes' fundamental class-conditional independence assumption.
                </div>
            </div>
            <div class="soc-card">
                <div style="font-weight: 700; color: #38BDF8; margin-bottom: 8px;">
                    4. Evaluation Setting Note
                </div>
                <div style="font-size: 0.83rem; color: #CBD5E1; line-height: 1.6;">
                    All 5 models were trained on 82 original features transformed via <code>preprocessor.pkl</code> into 92 processed dimensions. In-dashboard model switching tests real inference behavior across the exact same preprocessed data.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# =============================================================================
# PAGE 4: BATCH ANALYSIS
# =============================================================================
elif nav_page == "Batch Analysis":
    st.markdown("### 📋 Batch Network Flow Threat Analysis")
    st.markdown(
        f"Inspect and filter all classified flows generated by **{selected_model_name}**."
    )

    if st.session_state.results_summary is None:
        st.info("ℹ️ No active batch dataset analyzed yet. Go to **Threat Detection** to upload a CSV or load a sample dataset.")
        sample_labeled = os.path.join(BASE_DIR, "sample_data", "sample_iot_traffic_all_classes.csv")
        if os.path.exists(sample_labeled) and st.button("🚀 Analyze Sample Multi-Class Traffic (120 Flows)"):
            df_sample = pd.read_csv(sample_labeled)
            st.session_state.uploaded_df = df_sample
            st.session_state.uploaded_filename = "sample_iot_traffic_all_classes.csv"
            X_proc, y_true, _ = preprocess_data(df_sample, feature_info, preprocessor)
            res_summary, down_df = predict_with_model(model_obj, X_proc, df_sample, model_meta)
            st.session_state.results_summary = res_summary
            st.session_state.download_df = down_df
            st.session_state.active_model_name = selected_model_name
            if y_true is not None:
                st.session_state.eval_metrics = calculate_evaluation_metrics(
                    y_true, res_summary["Predicted Attack"], class_names
                )
            st.rerun()
    else:
        res_df = st.session_state.results_summary

        # Filters
        f1, f2, f3 = st.columns([2, 2, 2])
        with f1:
            all_attacks = sorted(res_df["Display Attack"].unique().tolist())
            selected_attacks = st.multiselect(
                "Filter by Attack Vector",
                options=all_attacks,
                default=all_attacks,
            )
        with f2:
            all_threats = ["Critical", "High", "Medium"]
            selected_threats = st.multiselect(
                "Filter by Severity Tier",
                options=all_threats,
                default=[t for t in all_threats if t in res_df["Threat Level"].unique()],
            )
        with f3:
            search_query = st.text_input("Search Record ID / Attack", "")

        # Apply filtering
        filtered_df = res_df[
            (res_df["Display Attack"].isin(selected_attacks))
            & (res_df["Threat Level"].isin(selected_threats))
        ]
        if search_query:
            filtered_df = filtered_df[
                filtered_df["Record ID"].str.contains(search_query, case=False)
                | filtered_df["Display Attack"].str.contains(search_query, case=False)
                | filtered_df["Predicted Attack"].str.contains(search_query, case=False)
            ]

        st.caption(f"Displaying **{len(filtered_df):,}** of **{len(res_df):,}** classified flows")

        # Pagination
        col_p1, col_p2 = st.columns([2, 2])
        with col_p1:
            page_size = st.selectbox("Flows per page", options=[25, 50, 100, 250], index=0)
        with col_p2:
            total_pages = max(1, math.ceil(len(filtered_df) / page_size))
            current_page = st.number_input("Page", min_value=1, max_value=total_pages, value=1, step=1)

        start_idx = (current_page - 1) * page_size
        end_idx = start_idx + page_size
        paginated_df = filtered_df.iloc[start_idx:end_idx].copy()

        # Display Table
        disp_table = paginated_df[["Record ID", "Display Attack", "Threat Level", "Prediction Score"]].copy()
        disp_table.rename(columns={"Display Attack": "Predicted Attack Vector"}, inplace=True)

        st.dataframe(disp_table, use_container_width=True, hide_index=True)

        # Download Button
        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
        st.markdown("#### ⬇️ Export Classified Telemetry")
        if st.session_state.download_df is not None:
            csv_data = st.session_state.download_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label=f"⬇️ Download Prediction Results (CSV with All Original Features & Scores)",
                data=csv_data,
                file_name=f"cyberguard_{selected_model_name.lower().replace(' ', '_')}_{st.session_state.uploaded_filename or 'batch'}.csv",
                mime="text/csv",
            )
            st.caption(
                "Exported CSV preserves all 82 original attributes alongside Predicted_Attack, Display_Attack, Threat_Level, Prediction_Score, and Model_Used."
            )


# =============================================================================
# PAGE 5: FEATURE INSIGHTS
# =============================================================================
elif nav_page == "Feature Insights":
    st.markdown("### 🔬 Feature Insights & Model Interpretability")
    st.markdown(
        "Analysis of network flow attributes driving classification decisions within the trained Decision Tree model."
    )

    # Load Decision Tree specifically for feature importance
    dt_model_obj, _ = load_classifier_model("Decision Tree")

    st.plotly_chart(
        plot_feature_importance_top20(dt_model_obj, feature_info),
        use_container_width=True,
    )

    # Explanation Banner
    st.markdown(
        """
        <div style="background: rgba(245, 158, 11, 0.1); border-left: 4px solid #F59E0B; padding: 12px 18px; border-radius: 6px; font-size: 0.85rem; color: #FCD34D; margin: 16px 0;">
            ⚠️ <b>Interpretability Note:</b> Feature importance is based on the Decision Tree's impurity-based (Gini) importance and indicates which features contributed most to its learned splits. It should not be interpreted as causal importance.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Top Features Commentary
    st.markdown("#### 🔍 Key Network Flow Identifiers")
    top_fi_desc = [
        ("id.resp_p", "Destination Port", "Differentiates well-known target services (e.g. port 22 SSH brute-force, port 1883 MQTT, port 80 HTTP Slowloris)."),
        ("fwd_last_window_size", "TCP Window Negotiation", "Reveals TCP stack parameters indicative of scanning tools (Nmap custom frames) vs legitimate IoT clients."),
        ("fwd_URG_flag_count", "URG Flag Presence", "Characteristic of stealth reconnaissance probes (such as Nmap Xmas scans) that light up rarely used TCP flags."),
        ("service_mqtt / service_http", "Application Layer Protocol", "Identifies protocol-specific attacks directed at MQTT brokers or cloud IoT telemetry endpoints."),
        ("bwd_pkts_per_sec", "Backward Packet Velocity", "Measures server reply rates; floods produce near-zero replies, while scans trigger RST/ACK pulses."),
        ("flow_iat.min", "Inter-Arrival Timing Minimum", "High-frequency packet floods exhibit microsecond packet intervals compared to legitimate periodic IoT telemetry."),
    ]

    cols_fi = st.columns(2)
    for i, (f_name, f_title, f_expl) in enumerate(top_fi_desc):
        col_target = cols_fi[i % 2]
        with col_target:
            st.markdown(
                f"""
                <div class="soc-card" style="padding: 14px 18px;">
                    <div style="font-family: 'JetBrains Mono', monospace; font-size: 0.85rem; color: #38BDF8; font-weight: 700;">
                        {f_name} &bull; <span style="color: #F8FAFC;">{f_title}</span>
                    </div>
                    <div style="font-size: 0.8rem; color: #94A3B8; margin-top: 6px; line-height: 1.5;">
                        {f_expl}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# =============================================================================
# PAGE 6: ABOUT
# =============================================================================
elif nav_page == "About":
    st.markdown("### ℹ️ About CyberGuard AI Platform")
    st.markdown(
        "**AI-Powered IoT Intrusion Detection and Cyber Threat Analytics Dashboard**"
    )

    st.markdown(
        """
        <div class="soc-card">
            <h4 style="color: #38BDF8; margin-top: 0;">1. System Mission</h4>
            <p style="color: #CBD5E1; font-size: 0.88rem; line-height: 1.6;">
                CyberGuard AI provides real-time, explainable intrusion detection for resource-constrained IoT infrastructures. By combining automated schema validation, pre-trained scikit-learn models, and SOC-style severity mapping, the platform equips security teams to identify, prioritize, and neutralize cyber attacks before lateral subnet compromise occurs.
            </p>
        </div>

        <div class="soc-card">
            <h4 style="color: #38BDF8; margin-top: 0;">2. Dataset: RT-IoT2022</h4>
            <p style="color: #CBD5E1; font-size: 0.88rem; line-height: 1.6;">
                The platform is evaluated on the <b>RT-IoT2022 dataset</b>, captured from an active IoT testbed incorporating commercial smart home devices (Wipro smart lighting, ThingSpeak cloud sensors, MQTT message brokers) targeted by 12 adversarial attack families spanning DoS, DDoS, brute force, and stealth port scanning.
            </p>
        </div>

        <div class="soc-card">
            <h4 style="color: #38BDF8; margin-top: 0;">3. Machine Learning Architecture</h4>
            <ul style="color: #CBD5E1; font-size: 0.88rem; line-height: 1.6;">
                <li><b>Input Feature Schema:</b> Exactly 82 features (80 numerical + 2 categorical: <code>proto</code>, <code>service</code>).</li>
                <li><b>Preprocessor:</b> Scikit-learn <code>ColumnTransformer</code> applying <code>StandardScaler</code> to numerical features and <code>OneHotEncoder(handle_unknown='ignore')</code> to categorical features, generating a fixed 92-dimensional vector.</li>
                <li><b>Models Loaded:</b> Decision Tree (CART), K-Nearest Neighbors, Logistic Regression, Linear Support Vector Classifier (SVM), and Gaussian Naive Bayes.</li>
                <li><b>Target Taxonomy:</b> 12 attack classes categorized into Critical, High, and Medium severity tiers.</li>
            </ul>
        </div>

        <div class="soc-card">
            <h4 style="color: #38BDF8; margin-top: 0;">4. Strict Data Integrity Principles</h4>
            <ul style="color: #CBD5E1; font-size: 0.88rem; line-height: 1.6;">
                <li><b>Zero Model Retraining:</b> All models are pre-trained and loaded strictly via <code>joblib.load()</code> with caching.</li>
                <li><b>No Runtime Preprocessor Fitting:</b> Data passes exclusively through <code>preprocessor.transform()</code>.</li>
                <li><b>Target Isolation:</b> <code>Attack_type</code> is never passed as an input feature during inference.</li>
                <li><b>Score Transparency:</b> Distinguishes between calibrated class probabilities and linear decision margins.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
