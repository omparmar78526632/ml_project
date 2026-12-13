"""
RT-IoT2022 Network Intrusion Detection & ML Benchmarking Dashboard
=================================================================
Stripe / Vercel Light Theme interface with 3 educational views:
  1. Live Traffic Analysis & Data Insights
  2. Why This Model Is Best (Statistical & Visual Proof)
  3. Single Flow Simulator (All 5 Models Side-by-Side)
"""

import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import precision_recall_fscore_support

# Auto-launch with Streamlit if executed directly via `python app.py`
try:
    from streamlit.runtime import exists

    if not exists():
        import streamlit.web.cli as stcli

        sys.argv = ["streamlit", "run", os.path.abspath(__file__)]
        sys.exit(stcli.main())
except ImportError:
    pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from utils.analytics import (
    plot_accuracy_vs_footprint,
    plot_accuracy_vs_macro_f1,
    plot_decision_tree_impurity_curve,
    plot_feature_distribution_comparison,
    plot_knn_distance_curve,
    plot_linear_coef_weights,
    plot_logistic_regression_sigmoid_curve,
    plot_model_consensus_bar,
    plot_naive_bayes_gaussian_curves,
    plot_score_distribution,
    plot_svm_margin_boundary_line,
    plot_top10_feature_importance,
    plot_traffic_class_horizontal,
)
from utils.model_loader import (
    DEFAULT_MODELS_DIR,
    MODEL_REGISTRY,
    load_classifier_model,
    load_feature_metadata,
    load_preprocessor_artifact,
    load_production_pipeline,
    resolve_dashboard_models_dir,
)
from utils.preprocessing import (
    PROTO_OPTIONS,
    SERVICE_OPTIONS,
    calculate_evaluation_metrics,
    predict_production_pipeline,
    predict_single_flow,
    predict_with_model,
    preprocess_data,
    validate_input_data,
    validate_production_dataset,
)
from utils.ui_components import (
    BENIGN_TRAFFIC_CLASSES,
    inject_custom_css,
    render_kpi_card,
    render_missing_feature_banner,
    render_model_verdict_card,
    render_section_heading,
    render_supervised_vs_unsupervised_card,
    render_top_header_left,
    render_understand_traffic_card,
    render_view1_kpis,
)
from utils.unsupervised import (
    build_cluster_profile_table,
    compute_kmeans_elbow_and_silhouette,
    compute_pca_analysis,
    extract_clean_numeric_matrix,
    fit_kmeans_clustering,
    plot_cluster_vs_class_stacked,
    plot_kmeans_elbow_and_silhouette,
    plot_pca_loadings_bar,
    plot_pca_scatter_2d,
    plot_pca_scatter_3d,
    plot_pca_scree_cumulative,
    project_rows_with_reference_pca,
)

# -----------------------------------------------------------------------------
# 1. PAGE CONFIGURATION & LIGHT THEME
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="RT-IoT2022 IoT Intrusion Detection & ML Studio",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)
inject_custom_css()

MODEL_DROPDOWN_OPTIONS: List[Tuple[str, str]] = [
    ("Decision Tree (Recommended • 99.75% Val Acc)", "Decision Tree"),
    ("K-Nearest Neighbors (KNN • 99.68% Val Acc)", "KNN"),
    ("Support Vector Machine (SVM • 98.68% Val Acc)", "SVM"),
    ("Logistic Regression (98.73% Val Acc)", "Logistic Regression"),
    ("Gaussian Naive Bayes (90.11% Val Acc)", "Naive Bayes"),
]
MODEL_LABEL_TO_KEY = dict(MODEL_DROPDOWN_OPTIONS)
MODEL_KEY_TO_LABEL = {v: k for k, v in MODEL_DROPDOWN_OPTIONS}

DATASET_OPTIONS: List[Tuple[str, str, str]] = [
    ("Sample: All Traffic Classes Mix", "sample_iot_traffic_all_classes.csv", "benchmark"),
    ("Sample: Unlabeled Traffic Stream", "sample_iot_traffic_unlabeled.csv", "benchmark"),
    ("Sample: Missing Features Robustness Test", "sample_missing_features.csv", "missing"),
    ("Sample: Production 80-Feature Traffic", "sample_production_traffic_80f.csv", "production"),
    ("Sample: Single Flow Record", "sample_single_flow.csv", "single"),
    ("Upload Custom CSV", "", "upload"),
]
DATASET_LABEL_TO_INFO = {lbl: (fname, mode) for lbl, fname, mode in DATASET_OPTIONS}

VIEW_OPTIONS = [
    "📊 Live Traffic Analysis",
    "🧭 PCA Projection & Variance",
    "🧩 K-Means Clustering",
    "🏆 Why This Model Is Best",
    "🎛️ Single Flow Simulator",
]


# -----------------------------------------------------------------------------
# 2. SESSION STATE INITIALIZATION
# -----------------------------------------------------------------------------
def init_session_state() -> None:
    defaults = {
        "model_choice_label": MODEL_DROPDOWN_OPTIONS[0][0],
        "dataset_choice_label": DATASET_OPTIONS[0][0],
        "active_view": VIEW_OPTIONS[0],
        "uploaded_df": None,
        "uploaded_filename": None,
        "results_summary": None,
        "download_df": None,
        "eval_metrics": None,
        "X_proc": None,
        "active_model_name": "Decision Tree",
        "inference_ms": None,
        "missing_columns_detected": [],
        "production_80f_note": None,
        "default_loaded": False,
        "last_dataset_key": None,
        "last_model_key": None,
        "sim_flow": None,
        "sim_preset_name": "Default Sample Flow",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_session_state()


# -----------------------------------------------------------------------------
# 3. LOAD FROZEN ARTIFACTS (CACHED)
# -----------------------------------------------------------------------------
feature_info, class_names, meta_status = load_feature_metadata()
preprocessor, prep_status = load_preprocessor_artifact()
selected_model_name = MODEL_LABEL_TO_KEY[st.session_state.model_choice_label]
model_obj, model_meta = load_classifier_model(selected_model_name)
prod_model, prod_scaler, prod_features, prod_status = load_production_pipeline()

all_artifacts_ready = (
    meta_status.get("success", False)
    and prep_status.get("success", False)
    and model_meta.get("success", False)
)


# -----------------------------------------------------------------------------
# 4. PIPELINE EXECUTION HELPERS
# -----------------------------------------------------------------------------
def format_file_size(byte_count: int) -> str:
    if byte_count >= 1_000_000:
        return f"{byte_count / 1_000_000:.1f} MB"
    return f"{byte_count / 1_000:.1f} KB"


def get_model_disk_sizes() -> Dict[str, Tuple[str, float]]:
    """Read actual .pkl sizes from the resolved dashboard_models directory."""
    models_dir = resolve_dashboard_models_dir()
    sizes: Dict[str, Tuple[str, float]] = {}
    for _, m_name in MODEL_DROPDOWN_OPTIONS:
        fpath = os.path.join(models_dir, MODEL_REGISTRY[m_name]["filename"])
        b = os.path.getsize(fpath) if os.path.exists(fpath) else 0
        sizes[m_name] = (format_file_size(b), max(1.0, b / 1000.0))
    return sizes


def execute_dataset_pipeline(
    raw_df: pd.DataFrame,
    filename: str,
    target_model_name: str,
    mode: str = "benchmark",
) -> None:
    """Run validation, imputation (if incomplete), and inference without altering backend logic."""
    st.session_state.missing_columns_detected = []
    st.session_state.production_80f_note = None

    # Use dedicated 80-feature production pipeline when production dataset matches
    if mode == "production" or (
        not validate_input_data(raw_df, feature_info)["is_valid"]
        and prod_status.get("success", False)
        and validate_production_dataset(raw_df, prod_features)["is_valid"]
    ):
        t0 = time.perf_counter()
        res_summary, down_df, y_true = predict_production_pipeline(
            raw_df, prod_features, prod_scaler, prod_model
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if "Model Confidence" in res_summary.columns and "Prediction Score" not in res_summary.columns:
            res_summary["Prediction Score"] = res_summary["Model Confidence"] + " (Prob)"
        st.session_state.uploaded_df = raw_df
        st.session_state.uploaded_filename = filename
        st.session_state.results_summary = res_summary
        st.session_state.download_df = down_df
        st.session_state.X_proc = None
        st.session_state.active_model_name = "Production Decision Tree (80F)"
        st.session_state.inference_ms = elapsed_ms
        st.session_state.production_80f_note = (
            "Loaded 80-feature numerical stream (proto & service omitted) via deployment_model/decision_tree_model.pkl."
        )
        st.session_state.eval_metrics = (
            calculate_evaluation_metrics(y_true, res_summary["Predicted Attack"], class_names)
            if y_true is not None
            else None
        )
        return

    val_res = validate_input_data(raw_df, feature_info)
    working_df = raw_df.copy()

    if not val_res["is_valid"]:
        missing_cols = val_res["missing_columns"]
        cat_set = set(feature_info.get("categorical_features", []))
        for col in missing_cols:
            working_df[col] = "-" if col in cat_set else 0.0
        st.session_state.missing_columns_detected = missing_cols

    m_obj, m_meta = load_classifier_model(target_model_name)
    t0 = time.perf_counter()
    X_proc, y_true, _ = preprocess_data(working_df, feature_info, preprocessor)
    res_summary, down_df = predict_with_model(m_obj, X_proc, working_df, m_meta)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    st.session_state.uploaded_df = working_df
    st.session_state.uploaded_filename = filename
    st.session_state.results_summary = res_summary
    st.session_state.download_df = down_df
    st.session_state.X_proc = X_proc
    st.session_state.active_model_name = target_model_name
    st.session_state.inference_ms = elapsed_ms
    st.session_state.eval_metrics = (
        calculate_evaluation_metrics(y_true, res_summary["Predicted Attack"], class_names)
        if y_true is not None
        else None
    )


def build_all_models_benchmark_and_consensus(
    active_df: Optional[pd.DataFrame],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute live latency, accuracy/precision/recall across all 5 models + consensus stats."""
    # Use active dataset if valid; otherwise fall back to 120-flow labeled sample for live consensus/metrics
    eval_df = active_df
    if eval_df is None or not validate_input_data(eval_df, feature_info)["is_valid"]:
        fallback_path = os.path.join(BASE_DIR, "sample_data", "sample_iot_traffic_all_classes.csv")
        eval_df = pd.read_csv(fallback_path)

    X_proc, y_true, _ = preprocess_data(eval_df, feature_info, preprocessor)
    sizes = get_model_disk_sizes()
    rows = []
    pred_matrix: Dict[str, np.ndarray] = {}

    for _, m_name in MODEL_DROPDOWN_OPTIONS:
        m_obj, m_meta = load_classifier_model(m_name)
        t0 = time.perf_counter()
        res_df, _ = predict_with_model(m_obj, X_proc, eval_df, m_meta)
        ms = (time.perf_counter() - t0) * 1000.0
        pred_matrix[m_name] = res_df["Predicted Attack"].values

        if y_true is not None:
            em = calculate_evaluation_metrics(y_true, res_df["Predicted Attack"], class_names)
            m_prec, m_rec, _, _ = precision_recall_fscore_support(
                y_true, res_df["Predicted Attack"], average="macro", zero_division=0
            )
            prec_val = round(float(m_prec) * 100, 2)
            rec_val = round(float(m_rec) * 100, 2)
        else:
            prec_val = round(m_meta["val_weighted_f1"] * 100, 2)
            rec_val = round(m_meta["val_accuracy"] * 100, 2)

        size_str, size_kb = sizes[m_name]
        rows.append(
            {
                "Model": m_name,
                "Short Label": "Decision Tree" if m_name == "Decision Tree" else m_name,
                "Val Accuracy (%)": round(m_meta["val_accuracy"] * 100, 2),
                "Macro F1 (%)": round(m_meta["val_macro_f1"] * 100, 2),
                "Precision (%)": prec_val,
                "Recall (%)": rec_val,
                "File Size": size_str,
                "Size (KB)": round(size_kb, 1),
                "Batch Latency (ms)": round(ms, 2),
                "Bubble Size": 26 if m_name == "Decision Tree" else 16,
            }
        )

    df_preds = pd.DataFrame(pred_matrix)
    n_flows = len(df_preds)
    max_agree = df_preds.apply(lambda r: int(r.value_counts().iloc[0]), axis=1)
    buckets = {
        "5/5 Unanimous": int((max_agree == 5).sum()),
        "4/5 Strong Majority": int((max_agree == 4).sum()),
        "3/5 Split Majority": int((max_agree == 3).sum()),
        "<=2/5 Divergent": int((max_agree <= 2).sum()),
    }
    consensus_rows = [
        {
            "Agreement": k,
            "Flows": v,
            "Pct Label": f"{v} ({(v / max(1, n_flows)) * 100:.0f}%)",
        }
        for k, v in buckets.items()
        if v > 0
    ]
    return pd.DataFrame(rows), pd.DataFrame(consensus_rows)


# -----------------------------------------------------------------------------
# 5. AUTO-LOAD DEFAULT SAMPLE ON INITIAL STARTUP
# -----------------------------------------------------------------------------
if all_artifacts_ready and not st.session_state.default_loaded:
    default_path = os.path.join(BASE_DIR, "sample_data", "sample_iot_traffic_all_classes.csv")
    if os.path.exists(default_path):
        df_init = pd.read_csv(default_path)
        execute_dataset_pipeline(
            df_init, "sample_iot_traffic_all_classes.csv", selected_model_name, mode="benchmark"
        )
        st.session_state.last_dataset_key = DATASET_OPTIONS[0][0]
        st.session_state.last_model_key = selected_model_name
    st.session_state.default_loaded = True


# -----------------------------------------------------------------------------
# 6. TOP COMMAND BAR & DROPDOWN CONTROLS
# -----------------------------------------------------------------------------
if st.session_state.get("pending_view"):
    st.session_state.active_view = st.session_state.pop("pending_view")

top_left, top_right = st.columns([4.7, 1.3], gap="medium")
with top_left:
    render_top_header_left(is_ready=all_artifacts_ready)
with top_right:
    st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)
    if st.button("🏆 Why This Model Is Best", type="primary", width="stretch", key="btn_why_best_top"):
        st.session_state.pending_view = VIEW_OPTIONS[3]
        st.rerun()

if not all_artifacts_ready:
    st.error(
        f"Failed to load model artifacts from `{DEFAULT_MODELS_DIR}`: "
        f"{meta_status.get('error') or prep_status.get('error') or model_meta.get('error')}"
    )
    st.stop()

# Clean Dropdown Control Bar
ctrl_model, ctrl_data = st.columns([1, 1], gap="medium")
with ctrl_model:
    model_label = st.selectbox(
        "Active ML Classifier",
        options=[lbl for lbl, _ in MODEL_DROPDOWN_OPTIONS],
        key="model_choice_label",
    )
    selected_model_name = MODEL_LABEL_TO_KEY[model_label]
    model_obj, model_meta = load_classifier_model(selected_model_name)

with ctrl_data:
    dataset_label = st.selectbox(
        "Traffic Dataset Source",
        options=[lbl for lbl, _, _ in DATASET_OPTIONS],
        key="dataset_choice_label",
    )
    dataset_fname, dataset_mode = DATASET_LABEL_TO_INFO[dataset_label]

# Custom CSV Uploader when "Upload Custom CSV" is chosen
if dataset_mode == "upload":
    custom_file = st.file_uploader(
        "Upload RT-IoT2022 Network Flow CSV (82 features; optional Attack_type)",
        type=["csv"],
        key="custom_csv_uploader",
    )
    if custom_file is not None and (
        st.session_state.uploaded_filename != custom_file.name
        or st.session_state.last_model_key != selected_model_name
    ):
        try:
            df_custom = pd.read_csv(custom_file)
            execute_dataset_pipeline(df_custom, custom_file.name, selected_model_name, mode="benchmark")
            st.session_state.last_dataset_key = f"upload::{custom_file.name}"
            st.session_state.last_model_key = selected_model_name
        except Exception as exc:
            st.error(f"Could not read CSV file: {exc}")
else:
    # Auto-execute when dataset preset or active model changes
    if (
        st.session_state.last_dataset_key != dataset_label
        or st.session_state.last_model_key != selected_model_name
    ):
        preset_path = os.path.join(BASE_DIR, "sample_data", dataset_fname)
        if os.path.exists(preset_path):
            df_preset = pd.read_csv(preset_path)
            execute_dataset_pipeline(df_preset, dataset_fname, selected_model_name, mode=dataset_mode)
            st.session_state.last_dataset_key = dataset_label
            st.session_state.last_model_key = selected_model_name

# View Navigation Strip
active_view = st.radio(
    "Dashboard View",
    options=VIEW_OPTIONS,
    horizontal=True,
    key="active_view",
    label_visibility="collapsed",
)
st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)


# =============================================================================
# HELPER: SHARED UNSUPERVISED CONTEXT (PCA & K-MEANS)
# =============================================================================
def get_unsupervised_context(raw_df: pd.DataFrame, res_df: pd.DataFrame) -> Dict[str, Any]:
    """Prepare scaled numeric features, PCA results, and reference fallback for tiny (<4 row) CSVs."""
    X_num_active, missing_num = extract_clean_numeric_matrix(raw_df, feature_info)
    if len(raw_df) >= 4:
        pca_res = compute_pca_analysis(X_num_active, max_components=12)
        return {
            "pca_res": pca_res,
            "proj_df": pca_res["projections"],
            "raw_df": raw_df,
            "res_df": res_df,
            "is_fallback": False,
            "query_mask": None,
            "missing_num": missing_num,
        }

    # Tiny CSV (<4 rows, e.g. sample_single_flow.csv / sample_missing_features.csv):
    # Compute PCA/K-Means on the 120-flow reference baseline and overlay active flow(s).
    ref_path = os.path.join(BASE_DIR, "sample_data", "sample_iot_traffic_all_classes.csv")
    ref_df = pd.read_csv(ref_path)
    X_num_ref, _ = extract_clean_numeric_matrix(ref_df, feature_info)
    pca_ref = compute_pca_analysis(X_num_ref, max_components=12)
    ref_proj = pca_ref["projections"]
    query_proj = project_rows_with_reference_pca(X_num_active, pca_ref)

    X_proc_ref, _, _ = preprocess_data(ref_df, feature_info, preprocessor)
    m_obj, m_meta = load_classifier_model(selected_model_name)
    ref_res, _ = predict_with_model(m_obj, X_proc_ref, ref_df, m_meta)

    combined_proj = pd.concat([ref_proj, query_proj], ignore_index=True)
    combined_raw = pd.concat([ref_df, raw_df], ignore_index=True)
    combined_res = pd.concat([ref_res, res_df], ignore_index=True)
    query_mask = np.array([False] * len(ref_df) + [True] * len(raw_df))

    return {
        "pca_res": pca_ref,
        "proj_df": combined_proj,
        "raw_df": combined_raw,
        "res_df": combined_res,
        "is_fallback": True,
        "query_mask": query_mask,
        "missing_num": missing_num,
    }


# =============================================================================
# VIEW 1: LIVE TRAFFIC ANALYSIS & DATA INSIGHTS
# =============================================================================
if active_view == VIEW_OPTIONS[0]:
    res_df = st.session_state.results_summary
    raw_df = st.session_state.uploaded_df

    if st.session_state.missing_columns_detected:
        render_missing_feature_banner(
            st.session_state.missing_columns_detected,
            st.session_state.uploaded_filename or "dataset.csv",
        )
    elif st.session_state.production_80f_note:
        st.markdown(
            f'<div class="light-amber-banner" style="background:#EFF6FF; border-color:#BFDBFE; color:#1E40AF;">'
            f'ℹ️ <b>Production 80-Feature Stream:</b> {st.session_state.production_80f_note}</div>',
            unsafe_allow_html=True,
        )

    if res_df is not None and raw_df is not None:
        summary = render_view1_kpis(
            res_df,
            MODEL_REGISTRY.get(st.session_state.active_model_name, model_meta),
            st.session_state.inference_ms,
        )
        render_understand_traffic_card(
            raw_df, res_df, st.session_state.active_model_name, summary
        )

        # Two Side-by-Side Interactive Plotly Charts
        c_left, c_right = st.columns([1.05, 1], gap="large")
        with c_left:
            st.plotly_chart(
                plot_traffic_class_horizontal(res_df),
                use_container_width=True,
                key="v1_class_bar",
            )
        with c_right:
            candidate_features = [
                f
                for f in [
                    "flow_duration",
                    "fwd_pkts_tot",
                    "bwd_pkts_tot",
                    "fwd_header_size_tot",
                    "flow_pkts_per_sec",
                    "flow_pkts_payload.avg",
                    "id.resp_p",
                ]
                if f in raw_df.columns
            ]
            chosen_feat = st.selectbox(
                "Why Are Flows Flagged? Explore Feature Distribution (Normal vs. Attack)",
                options=candidate_features or ["flow_duration"],
                key="v1_feature_explorer",
            )
            st.plotly_chart(
                plot_feature_distribution_comparison(raw_df, res_df, chosen_feat),
                use_container_width=True,
                key="v1_feat_box",
            )

        # Model-Specific Line Graph & Internal Decision Visuals
        active_name = st.session_state.active_model_name
        X_proc_active = st.session_state.X_proc
        render_section_heading(
            f"How {active_name} Classifies This Traffic",
            "Model-specific decision curve, boundary line graph, and internal parameters from the frozen .pkl artifact.",
        )

        if active_name == "Logistic Regression" and X_proc_active is not None:
            lr_target = st.selectbox(
                "Inspect Sigmoid Curve & Linear Weights for Target Class",
                options=class_names,
                index=class_names.index("DOS_SYN_Hping") if "DOS_SYN_Hping" in class_names else 0,
                key="lr_target_cls",
            )
            mc1, mc2 = st.columns(2, gap="large")
            with mc1:
                st.plotly_chart(
                    plot_logistic_regression_sigmoid_curve(model_obj, X_proc_active, res_df, lr_target),
                    use_container_width=True,
                    key="v1_lr_sigmoid",
                )
            with mc2:
                st.plotly_chart(
                    plot_linear_coef_weights(model_obj, feature_info, lr_target, "Logistic Regression"),
                    use_container_width=True,
                    key="v1_lr_coef",
                )
        elif active_name == "SVM" and X_proc_active is not None:
            svm_target = st.selectbox(
                "Inspect Hyperplane Margin Curve for Target Class",
                options=class_names,
                index=class_names.index("DOS_SYN_Hping") if "DOS_SYN_Hping" in class_names else 0,
                key="svm_target_cls",
            )
            mc1, mc2 = st.columns(2, gap="large")
            with mc1:
                st.plotly_chart(
                    plot_svm_margin_boundary_line(model_obj, X_proc_active, res_df, svm_target),
                    use_container_width=True,
                    key="v1_svm_margin",
                )
            with mc2:
                st.plotly_chart(
                    plot_linear_coef_weights(model_obj, feature_info, svm_target, "LinearSVC"),
                    use_container_width=True,
                    key="v1_svm_coef",
                )
        elif active_name == "KNN" and X_proc_active is not None:
            mc1, mc2 = st.columns(2, gap="large")
            with mc1:
                st.plotly_chart(
                    plot_knn_distance_curve(model_obj, X_proc_active, res_df),
                    use_container_width=True,
                    key="v1_knn_dist",
                )
            with mc2:
                st.plotly_chart(
                    plot_score_distribution(res_df, "Probability"),
                    use_container_width=True,
                    key="v1_knn_scores",
                )
        elif active_name == "Naive Bayes":
            numeric_clean = [f.replace("num__", "").replace("cat__", "") for f in feature_info.get("numeric_features", [])]
            nb_feat = st.selectbox(
                "Inspect Gaussian Bell Curve (μ, σ²) for Feature",
                options=numeric_clean or ["id.resp_p"],
                index=numeric_clean.index("id.resp_p") if "id.resp_p" in numeric_clean else 0,
                key="nb_feat_select",
            )
            mc1, mc2 = st.columns(2, gap="large")
            with mc1:
                st.plotly_chart(
                    plot_naive_bayes_gaussian_curves(model_obj, feature_info, nb_feat),
                    use_container_width=True,
                    key="v1_nb_gauss",
                )
            with mc2:
                st.plotly_chart(
                    plot_score_distribution(res_df, "Probability"),
                    use_container_width=True,
                    key="v1_nb_scores",
                )
        else:
            # Decision Tree or Production Decision Tree (80F)
            tree_target = prod_model if active_name.startswith("Production") and prod_model is not None else model_obj
            mc1, mc2 = st.columns(2, gap="large")
            with mc1:
                st.plotly_chart(
                    plot_decision_tree_impurity_curve(tree_target),
                    use_container_width=True,
                    key="v1_dt_impurity",
                )
            with mc2:
                if active_name.startswith("Production"):
                    st.plotly_chart(
                        plot_score_distribution(res_df, "Probability"),
                        use_container_width=True,
                        key="v1_dt80_scores",
                    )
                else:
                    st.plotly_chart(
                        plot_top10_feature_importance(tree_target, feature_info),
                        use_container_width=True,
                        key="v1_dt_top10",
                    )

        # Filterable Prediction Results Table
        render_section_heading(
            "Prediction Results Table",
            f"Inspect per-flow verdicts, confidence scores, and download predictions ({st.session_state.uploaded_filename}).",
        )

        table_df = res_df.copy()
        table_df["Status"] = np.where(
            table_df["Predicted Attack"].isin(BENIGN_TRAFFIC_CLASSES),
            "🟢 Benign",
            "🔴 Attack",
        )
        is_proba = not table_df["Prediction Score"].astype(str).str.contains("Score").any()
        table_df["Confidence"] = (
            (table_df["Raw Score"].clip(0.0, 1.0) * 100.0).round(1)
            if is_proba
            else table_df["Raw Score"].round(2)
        )

        flt1, flt2 = st.columns([2.2, 1], gap="medium")
        with flt1:
            all_classes = sorted(table_df["Predicted Attack"].unique().tolist())
            selected_classes = st.multiselect(
                "Filter by Predicted Class",
                options=all_classes,
                default=all_classes,
            )
        with flt2:
            status_filter = st.selectbox(
                "Filter by Traffic Status",
                options=["All Traffic", "🔴 Attack Only", "🟢 Benign Only"],
            )

        filtered = table_df[table_df["Predicted Attack"].isin(selected_classes)]
        if status_filter == "🔴 Attack Only":
            filtered = filtered[~filtered["Predicted Attack"].isin(BENIGN_TRAFFIC_CLASSES)]
        elif status_filter == "🟢 Benign Only":
            filtered = filtered[filtered["Predicted Attack"].isin(BENIGN_TRAFFIC_CLASSES)]

        disp_cols = ["Record ID", "Status", "Predicted Attack", "Display Attack", "Threat Level", "Confidence", "Prediction Score"]
        col_cfg: Dict[str, Any] = {
            "Record ID": st.column_config.TextColumn("Flow ID", width="small"),
            "Status": st.column_config.TextColumn("Verdict", width="small"),
            "Predicted Attack": st.column_config.TextColumn("Predicted Class", width="medium"),
            "Display Attack": st.column_config.TextColumn("Readable Label", width="medium"),
            "Threat Level": st.column_config.TextColumn("Tier", width="small"),
            "Prediction Score": st.column_config.TextColumn("Raw Output", width="small"),
        }
        if is_proba:
            col_cfg["Confidence"] = st.column_config.ProgressColumn(
                "Confidence", format="%.1f%%", min_value=0.0, max_value=100.0
            )
        else:
            col_cfg["Confidence"] = st.column_config.NumberColumn("Decision Margin", format="%+.2f")

        st.dataframe(filtered[disp_cols], width="stretch", hide_index=True, column_config=col_cfg)

        if st.session_state.download_df is not None:
            csv_bytes = st.session_state.download_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Predictions CSV",
                data=csv_bytes,
                file_name=f"predictions_{st.session_state.active_model_name.lower().replace(' ', '_')}.csv",
                mime="text/csv",
            )


# =============================================================================
# VIEW 2: PCA PROJECTION & VARIANCE
# =============================================================================
elif active_view == VIEW_OPTIONS[1]:
    res_df = st.session_state.results_summary
    raw_df = st.session_state.uploaded_df
    render_section_heading(
        "PCA Projection & Variance Analysis",
        "StandardScaler + Principal Component Analysis across the 80 numeric RT-IoT2022 flow features.",
    )

    if res_df is not None and raw_df is not None:
        ctx = get_unsupervised_context(raw_df, res_df)
        pca_res = ctx["pca_res"]
        proj_df = ctx["proj_df"]
        disp_raw = ctx["raw_df"]
        disp_res = ctx["res_df"]

        if ctx["is_fallback"]:
            st.markdown(
                f'<div class="light-amber-banner">ℹ️ <b>Small-Batch Mode ({len(raw_df)} flow):</b> '
                f'PCA requires multiple flows to estimate covariance. Displaying the 120-flow reference manifold '
                f'with your active flow (<code>{st.session_state.uploaded_filename}</code>) overlaid as a marker.</div>',
                unsafe_allow_html=True,
            )

        top3_var = pca_res["pc1_var"] + pca_res["pc2_var"] + pca_res["pc3_var"]
        k1, k2, k3, k4 = st.columns(4, gap="medium")
        with k1:
            render_kpi_card("PC1–PC3 Variance", f"{top3_var:.1f}%", '<span class="pill-blue">3D subspace coverage</span>')
        with k2:
            render_kpi_card("90% Variance Cutoff", f"{pca_res['n_components_90']} PCs", '<span class="pill-benign">Out of 80 features</span>')
        with k3:
            render_kpi_card("95% Variance Cutoff", f"{pca_res['n_components_95']} PCs", '<span class="pill-amber">High-fidelity compression</span>')
        with k4:
            render_kpi_card("Flows Projected", f"{len(proj_df):,}", f'<span class="pill-blue">{pca_res["n_features"]} numeric dims</span>')

        st.plotly_chart(plot_pca_scree_cumulative(pca_res), use_container_width=True, key="pca_scree")

        # Interactive Scatter Controls
        c_ctrl1, c_ctrl2 = st.columns([1.2, 1], gap="medium")
        color_choices = ["Predicted Class", "K-Means Cluster ID"]
        if "Attack_type" in disp_raw.columns and not disp_raw["Attack_type"].isna().all():
            color_choices.insert(1, "True Label (Attack_type)")

        with c_ctrl1:
            color_by = st.selectbox("Color PCA Projection By", options=color_choices, key="pca_color_by")
        with c_ctrl2:
            dim_mode = st.radio(
                "Projection Dimension",
                options=["2D (PC1 vs PC2)", "3D (PC1, PC2, PC3)"],
                horizontal=True,
                key="pca_dim_mode",
            )

        if color_by == "Predicted Class":
            color_series = disp_res["Predicted Attack"]
        elif color_by == "True Label (Attack_type)":
            color_series = disp_raw["Attack_type"].fillna("Unknown")
        else:
            km_k = int(st.session_state.get("kmeans_k_slider", 4))
            km_fit = fit_kmeans_clustering(pca_res["X_scaled"], km_k)
            lbls = km_fit["labels"]
            if len(lbls) < len(proj_df):
                lbls = np.append(lbls, [lbls[-1]] * (len(proj_df) - len(lbls)))
            color_series = pd.Series([f"Cluster {int(c)}" for c in lbls], index=proj_df.index)

        if dim_mode.startswith("2D"):
            st.plotly_chart(
                plot_pca_scatter_2d(proj_df, color_series, color_by, pca_res, query_mask=ctx["query_mask"]),
                use_container_width=True,
                key="pca_scatter_2d",
            )
        else:
            st.plotly_chart(
                plot_pca_scatter_3d(proj_df, color_series, color_by, pca_res),
                use_container_width=True,
                key="pca_scatter_3d",
            )

        ld1, ld2 = st.columns(2, gap="large")
        with ld1:
            st.plotly_chart(plot_pca_loadings_bar(pca_res["loadings_pc1"], "PC1"), use_container_width=True, key="pca_load1")
        with ld2:
            st.plotly_chart(plot_pca_loadings_bar(pca_res["loadings_pc2"], "PC2"), use_container_width=True, key="pca_load2")


# =============================================================================
# VIEW 3: UNSUPERVISED K-MEANS CLUSTERING
# =============================================================================
elif active_view == VIEW_OPTIONS[2]:
    res_df = st.session_state.results_summary
    raw_df = st.session_state.uploaded_df
    render_section_heading(
        "Unsupervised K-Means Clustering",
        "Discover natural traffic groupings in scaled 80-feature space without Attack_type labels.",
    )

    if res_df is not None and raw_df is not None:
        ctx = get_unsupervised_context(raw_df, res_df)
        pca_res = ctx["pca_res"]
        X_scaled = pca_res["X_scaled"]
        disp_raw = ctx["raw_df"].iloc[: len(X_scaled)].copy()
        disp_res = ctx["res_df"].iloc[: len(X_scaled)].copy()

        if ctx["is_fallback"]:
            st.markdown(
                f'<div class="light-amber-banner">ℹ️ <b>Small-Batch Mode ({len(raw_df)} flow):</b> '
                f'K-Means clustering requires multiple flows. Running Elbow, Silhouette, and cluster profiling '
                f'on the 120-flow reference baseline (<code>sample_iot_traffic_all_classes.csv</code>).</div>',
                unsafe_allow_html=True,
            )

        max_k = min(8, max(2, len(X_scaled) - 1))
        sel_k = st.slider(
            "Select Number of Clusters (K)",
            min_value=2,
            max_value=max_k,
            value=min(4, max_k),
            key="kmeans_k_slider",
        )

        metrics_df = compute_kmeans_elbow_and_silhouette(X_scaled, k_min=2, k_max=8)
        km_res = fit_kmeans_clustering(X_scaled, sel_k)
        profile_df = build_cluster_profile_table(disp_raw, km_res["labels"], disp_res)

        c1, c2, c3, c4 = st.columns(4, gap="medium")
        with c1:
            render_kpi_card("Active Clusters (K)", f"{km_res['k']}", '<span class="pill-blue">KMeans (n_init=10)</span>')
        with c2:
            sil_badge = "pill-benign" if km_res["silhouette"] >= 0.35 else "pill-amber"
            render_kpi_card("Silhouette Score", f"{km_res['silhouette']:.3f}", f'<span class="{sil_badge}">Cluster cohesion (-1 to +1)</span>')
        with c3:
            render_kpi_card("WCSS / Inertia", f"{km_res['inertia']:,.0f}", '<span class="pill-blue">Within-cluster sum of squares</span>')
        with c4:
            top_share = float(profile_df["Share (%)"].max()) if len(profile_df) else 0.0
            render_kpi_card("Largest Cluster Share", f"{top_share:.1f}%", f'<span class="pill-blue">{len(X_scaled):,} flows clustered</span>')

        if len(metrics_df) > 0:
            st.plotly_chart(
                plot_kmeans_elbow_and_silhouette(metrics_df, sel_k),
                use_container_width=True,
                key="km_elbow_sil",
            )

        st.plotly_chart(
            plot_cluster_vs_class_stacked(km_res["labels"], disp_res),
            use_container_width=True,
            key="km_stacked",
        )

        render_section_heading(
            "Cluster Profile Summary",
            "Flow counts, dominant predicted class, benign proportion, and mean traffic characteristics per cluster.",
        )
        st.dataframe(profile_df, width="stretch", hide_index=True)


# =============================================================================
# VIEW 4: WHY THIS MODEL IS BEST (STATISTICAL & VISUAL PROOF)
# =============================================================================
elif active_view == VIEW_OPTIONS[3]:
    sizes_map = {k: v[0] for k, v in get_model_disk_sizes().items()}
    render_model_verdict_card(sizes_map)
    render_supervised_vs_unsupervised_card()

    bench_df, consensus_df = build_all_models_benchmark_and_consensus(st.session_state.uploaded_df)

    render_section_heading(
        "All-5-Models Benchmark Comparison",
        "Validation accuracy & Macro F1 alongside live batch Precision, Recall, disk footprint, and latency.",
    )
    table_cols = [
        "Model",
        "Val Accuracy (%)",
        "Macro F1 (%)",
        "Precision (%)",
        "Recall (%)",
        "File Size",
        "Batch Latency (ms)",
    ]
    st.dataframe(bench_df[table_cols], width="stretch", hide_index=True)

    c_ch1, c_ch2 = st.columns(2, gap="large")
    with c_ch1:
        st.plotly_chart(plot_accuracy_vs_macro_f1(), use_container_width=True, key="v2_acc_f1")
    with c_ch2:
        st.plotly_chart(plot_accuracy_vs_footprint(bench_df), use_container_width=True, key="v2_footprint")

    dt_obj, _ = load_classifier_model("Decision Tree")
    c_ch3a, c_ch3b = st.columns(2, gap="large")
    with c_ch3a:
        st.plotly_chart(plot_top10_feature_importance(dt_obj, feature_info), use_container_width=True, key="v2_top10")
    with c_ch3b:
        st.plotly_chart(plot_model_consensus_bar(consensus_df), use_container_width=True, key="v2_consensus")


# =============================================================================
# VIEW 5: SINGLE FLOW SIMULATOR (ALL 5 MODELS SIDE-BY-SIDE)
# =============================================================================
elif active_view == VIEW_OPTIONS[4]:
    render_section_heading(
        "Single Flow Simulator",
        "Load a real Benign IoT or DDoS flow preset, tweak network parameters, and watch all 5 models classify simultaneously.",
    )

    all_classes_path = os.path.join(BASE_DIR, "sample_data", "sample_iot_traffic_all_classes.csv")
    single_flow_path = os.path.join(BASE_DIR, "sample_data", "sample_single_flow.csv")

    if st.session_state.sim_flow is None and os.path.exists(single_flow_path):
        st.session_state.sim_flow = pd.read_csv(single_flow_path).iloc[0].to_dict()

    p1, p2, p3 = st.columns([1.2, 1.2, 2.6], gap="medium")
    with p1:
        if st.button("Load Benign IoT Preset", type="secondary", width="stretch"):
            df_all = pd.read_csv(all_classes_path)
            st.session_state.sim_flow = df_all[df_all["Attack_type"] == "MQTT_Publish"].iloc[0].to_dict()
            st.session_state.sim_preset_name = "Benign IoT (MQTT_Publish)"
            st.rerun()
    with p2:
        if st.button("Load DDoS Attack Preset", type="secondary", width="stretch"):
            df_all = pd.read_csv(all_classes_path)
            st.session_state.sim_flow = df_all[df_all["Attack_type"] == "DDOS_Slowloris"].iloc[0].to_dict()
            st.session_state.sim_preset_name = "DDoS Attack (DDOS_Slowloris)"
            st.rerun()
    with p3:
        st.markdown(
            f"<div style='padding-top:8px;'><span class='pill-blue'>Active Preset: {st.session_state.sim_preset_name}</span></div>",
            unsafe_allow_html=True,
        )

    base_flow = st.session_state.sim_flow or {}
    col_inputs, col_preds = st.columns([1.05, 1.15], gap="large")

    with col_inputs:
        st.markdown('<div class="light-card">', unsafe_allow_html=True)
        st.markdown("**Key Network Flow Parameters**")
        c_a, c_b = st.columns(2)
        proto_def = str(base_flow.get("proto", "tcp")).lower()
        serv_def = str(base_flow.get("service", "-")).lower()
        with c_a:
            sim_proto = st.selectbox(
                "Protocol (proto)",
                options=PROTO_OPTIONS,
                index=PROTO_OPTIONS.index(proto_def) if proto_def in PROTO_OPTIONS else 0,
            )
            sim_orig_p = st.number_input("Source Port (id.orig_p)", value=float(base_flow.get("id.orig_p", 38667.0)))
            sim_dur = st.number_input("Flow Duration (sec)", value=float(base_flow.get("flow_duration", 0.05)), format="%.6f")
            sim_fwd = st.number_input("Forward Packets (fwd_pkts_tot)", value=float(base_flow.get("fwd_pkts_tot", 5.0)))
            sim_hdr = st.number_input("Fwd Header Size Tot", value=float(base_flow.get("fwd_header_size_tot", 160.0)))
        with c_b:
            sim_service = st.selectbox(
                "Service (service)",
                options=SERVICE_OPTIONS,
                index=SERVICE_OPTIONS.index(serv_def) if serv_def in SERVICE_OPTIONS else 0,
            )
            sim_resp_p = st.number_input("Dest Port (id.resp_p)", value=float(base_flow.get("id.resp_p", 1883.0)))
            sim_bwd = st.number_input("Backward Packets (bwd_pkts_tot)", value=float(base_flow.get("bwd_pkts_tot", 0.0)))
            sim_syn = st.number_input("SYN Flag Count", value=float(base_flow.get("flow_SYN_flag_count", 1.0)))
            sim_pps = st.number_input("Flow Packets / sec", value=float(base_flow.get("flow_pkts_per_sec", 100.0)))
        st.markdown("</div>", unsafe_allow_html=True)

    payload = {f: base_flow.get(f, 0.0) for f in feature_info.get("original_features", [])}
    payload.update(
        {
            "proto": sim_proto,
            "service": sim_service,
            "id.orig_p": sim_orig_p,
            "id.resp_p": sim_resp_p,
            "flow_duration": sim_dur,
            "fwd_pkts_tot": sim_fwd,
            "bwd_pkts_tot": sim_bwd,
            "fwd_header_size_tot": sim_hdr,
            "flow_SYN_flag_count": sim_syn,
            "flow_pkts_per_sec": sim_pps,
        }
    )

    with col_preds:
        st.markdown("**Live Side-by-Side Predictions Across All 5 Models**")
        sim_rows = []
        for _, m_name in MODEL_DROPDOWN_OPTIONS:
            m_obj, m_meta = load_classifier_model(m_name)
            res = predict_single_flow(payload, feature_info, preprocessor, m_obj, m_meta)
            is_benign = res["prediction"] in BENIGN_TRAFFIC_CLASSES
            sim_rows.append(
                {
                    "Model": f"{m_name} {'★' if m_name == 'Decision Tree' else ''}".strip(),
                    "Status": "🟢 Benign" if is_benign else "🔴 Attack",
                    "Predicted Class": res["prediction"],
                    "Readable Label": res["display_name"],
                    "Confidence / Score": res["score_display"],
                }
            )
        st.dataframe(pd.DataFrame(sim_rows), width="stretch", hide_index=True)

        agreed = len({r["Predicted Class"] for r in sim_rows})
        if agreed == 1:
            st.success(f"Unanimous 5/5 Consensus: All 5 models classify this flow as `{sim_rows[0]['Predicted Class']}`.")
        else:
            st.info(f"Model Divergence: The 5 classifiers produced {agreed} distinct labels for these parameters.")
