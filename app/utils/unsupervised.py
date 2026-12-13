"""
Unsupervised Learning Utilities (PCA & K-Means Clustering)
for RT-IoT2022 Intrusion Detection & ML Studio.
Reuses the exact 80 numeric flow features with StandardScaler and provides
cached PCA projections, variance retention metrics, K-Means Elbow/Silhouette
diagnostics, cluster profiling, and plotly_white light-theme visualizations.
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
import streamlit as st

from utils.analytics import LIGHT_PLOT_COLORS, apply_light_theme

BENIGN_TRAFFIC_CLASSES = {"MQTT_Publish", "Thing_Speak", "Wipro_bulb"}

CLUSTER_PALETTE = [
    "#2563EB",
    "#059669",
    "#D97706",
    "#DC2626",
    "#7C3AED",
    "#0891B2",
    "#DB2777",
    "#475569",
]


def extract_clean_numeric_matrix(
    df: pd.DataFrame,
    feature_info: Dict[str, Any],
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Extract and sanitize the 80 numeric flow features cleanly.
    Missing numeric columns are padded with 0.0; Inf/NaN values are coerced to 0.0.
    """
    num_features = list(feature_info.get("numeric_features", []))
    X_num = pd.DataFrame(index=df.index)
    missing_num: List[str] = []

    for col in num_features:
        if col in df.columns:
            series = pd.to_numeric(df[col], errors="coerce")
            X_num[col] = series.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        else:
            X_num[col] = 0.0
            missing_num.append(col)

    return X_num, missing_num


@st.cache_data(show_spinner=False)
def compute_pca_analysis(
    X_num: pd.DataFrame,
    max_components: int = 12,
) -> Dict[str, Any]:
    """Fit StandardScaler + PCA on clean numeric features and return projections & variance stats."""
    n_samples, n_features = X_num.shape
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_num.values)

    full_k = min(n_samples, n_features)
    if full_k < 2:
        return {
            "valid": False,
            "n_samples": n_samples,
            "n_features": n_features,
            "X_scaled": X_scaled,
        }

    pca_full = PCA(n_components=full_k, random_state=42)
    scores_full = pca_full.fit_transform(X_scaled)

    evr_full = pca_full.explained_variance_ratio_
    cum_full = np.cumsum(evr_full)

    n_90 = int(np.searchsorted(cum_full, 0.90) + 1)
    n_95 = int(np.searchsorted(cum_full, 0.95) + 1)
    n_90 = min(n_90, full_k)
    n_95 = min(n_95, full_k)

    show_k = min(max_components, full_k)
    pc_cols = [f"PC{i + 1}" for i in range(min(3, full_k))]
    proj_df = pd.DataFrame(scores_full[:, : len(pc_cols)], columns=pc_cols, index=X_num.index)
    for col in ["PC1", "PC2", "PC3"]:
        if col not in proj_df.columns:
            proj_df[col] = 0.0

    # Top absolute feature loadings for PC1 and PC2
    feature_names = list(X_num.columns)
    loadings_pc1 = pd.DataFrame(
        {"Feature": feature_names, "Loading": pca_full.components_[0], "Abs": np.abs(pca_full.components_[0])}
    ).sort_values("Abs", ascending=False).head(10)

    loadings_pc2 = pd.DataFrame(
        {"Feature": feature_names, "Loading": pca_full.components_[1], "Abs": np.abs(pca_full.components_[1])}
    ).sort_values("Abs", ascending=False).head(10)

    return {
        "valid": True,
        "n_samples": n_samples,
        "n_features": n_features,
        "X_scaled": X_scaled,
        "evr": evr_full[:show_k],
        "cum_evr": cum_full[:show_k],
        "pc_labels": [f"PC{i + 1}" for i in range(show_k)],
        "n_components_90": n_90,
        "n_components_95": n_95,
        "pc1_var": float(evr_full[0] * 100),
        "pc2_var": float(evr_full[1] * 100),
        "pc3_var": float(evr_full[2] * 100) if full_k >= 3 else 0.0,
        "projections": proj_df,
        "loadings_pc1": loadings_pc1,
        "loadings_pc2": loadings_pc2,
        "scaler_mean": scaler.mean_,
        "scaler_scale": scaler.scale_,
        "components": pca_full.components_,
    }


def project_rows_with_reference_pca(
    X_num_query: pd.DataFrame,
    pca_ref: Dict[str, Any],
) -> pd.DataFrame:
    """Project small (<3 row) datasets into a reference PCA space."""
    X_scaled = (X_num_query.values - pca_ref["scaler_mean"]) / np.where(
        pca_ref["scaler_scale"] == 0, 1.0, pca_ref["scaler_scale"]
    )
    scores = X_scaled @ pca_ref["components"][:3].T
    cols = [f"PC{i + 1}" for i in range(scores.shape[1])]
    proj = pd.DataFrame(scores, columns=cols, index=X_num_query.index)
    for col in ["PC1", "PC2", "PC3"]:
        if col not in proj.columns:
            proj[col] = 0.0
    return proj


@st.cache_data(show_spinner=False)
def compute_kmeans_elbow_and_silhouette(
    X_scaled: np.ndarray,
    k_min: int = 2,
    k_max: int = 8,
) -> pd.DataFrame:
    """Compute WCSS/Inertia and Silhouette Score across K values."""
    n_samples = len(X_scaled)
    max_possible = min(k_max, n_samples - 1)
    if max_possible < k_min:
        return pd.DataFrame(columns=["K", "Inertia", "Silhouette"])

    rows = []
    for k in range(k_min, max_possible + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X_scaled)
        n_unique = len(np.unique(labels))
        sil = float(silhouette_score(X_scaled, labels)) if 1 < n_unique < n_samples else 0.0
        rows.append({"K": k, "Inertia": float(km.inertia_), "Silhouette": sil})

    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def fit_kmeans_clustering(
    X_scaled: np.ndarray,
    n_clusters: int,
) -> Dict[str, Any]:
    """Fit KMeans(n_clusters=K, n_init=10, random_state=42) and return labels & quality metrics."""
    n_samples = len(X_scaled)
    k = max(1, min(int(n_clusters), n_samples))
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = km.fit_predict(X_scaled)
    n_unique = len(np.unique(labels))
    sil = float(silhouette_score(X_scaled, labels)) if 1 < n_unique < n_samples else 0.0
    return {
        "labels": labels,
        "k": k,
        "inertia": float(km.inertia_),
        "silhouette": sil,
    }


def build_cluster_profile_table(
    raw_df: pd.DataFrame,
    cluster_labels: np.ndarray,
    results_df: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize each unsupervised K-Means cluster with dominant class, benign share, and key flow stats."""
    work = pd.DataFrame(
        {
            "Cluster": [f"Cluster {int(c)}" for c in cluster_labels],
            "ClusterNum": cluster_labels,
            "Predicted": results_df["Predicted Attack"].values,
            "IsBenign": results_df["Predicted Attack"].isin(BENIGN_TRAFFIC_CLASSES).values,
        }
    )
    for col in ["flow_duration", "fwd_pkts_tot", "bwd_pkts_tot", "flow_pkts_per_sec"]:
        if col in raw_df.columns:
            work[col] = pd.to_numeric(raw_df[col], errors="coerce").fillna(0.0).values

    total = max(1, len(work))
    rows = []
    for c_num in sorted(work["ClusterNum"].unique()):
        sub = work[work["ClusterNum"] == c_num]
        dom_cls = str(sub["Predicted"].value_counts().index[0])
        benign_pct = float(sub["IsBenign"].mean() * 100.0)
        row: Dict[str, Any] = {
            "Cluster": f"Cluster {int(c_num)}",
            "Flows": int(len(sub)),
            "Share (%)": round((len(sub) / total) * 100.0, 1),
            "Dominant Class": dom_cls,
            "Benign (%)": round(benign_pct, 1),
        }
        if "flow_duration" in sub.columns:
            row["Mean Duration (s)"] = round(float(sub["flow_duration"].mean()), 3)
        if "fwd_pkts_tot" in sub.columns:
            row["Mean Fwd Pkts"] = round(float(sub["fwd_pkts_tot"].mean()), 1)
        if "bwd_pkts_tot" in sub.columns:
            row["Mean Bwd Pkts"] = round(float(sub["bwd_pkts_tot"].mean()), 1)
        if "flow_pkts_per_sec" in sub.columns:
            row["Mean Pkts/sec"] = round(float(sub["flow_pkts_per_sec"].mean()), 1)
        rows.append(row)

    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# LIGHT-THEME PCA & K-MEANS PLOTLY CHARTS
# -----------------------------------------------------------------------------
def plot_pca_scree_cumulative(pca_res: Dict[str, Any]) -> go.Figure:
    """Scree bar chart + cumulative variance line with 90% and 95% threshold lines."""
    labels = pca_res["pc_labels"]
    evr_pct = pca_res["evr"] * 100.0
    cum_pct = pca_res["cum_evr"] * 100.0

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Individual Variance (%)",
            x=labels,
            y=evr_pct,
            marker_color=LIGHT_PLOT_COLORS["blue"],
            text=[f"{v:.1f}%" for v in evr_pct],
            textposition="outside",
            textfont=dict(family="JetBrains Mono, monospace", size=10, color="#0F172A"),
            hovertemplate="<b>%{x}</b><br>Explained: %{y:.2f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            name="Cumulative Variance (%)",
            x=labels,
            y=cum_pct,
            mode="lines+markers",
            line=dict(color=LIGHT_PLOT_COLORS["emerald"], width=2.5),
            marker=dict(size=7, color=LIGHT_PLOT_COLORS["emerald"]),
            hovertemplate="<b>%{x}</b><br>Cumulative: %{y:.2f}%<extra></extra>",
        )
    )
    fig.add_hline(
        y=90.0,
        line_dash="dash",
        line_color=LIGHT_PLOT_COLORS["amber"],
        annotation_text=f"90% ({pca_res['n_components_90']} PCs)",
        annotation_position="bottom right",
    )
    fig.add_hline(
        y=95.0,
        line_dash="dot",
        line_color=LIGHT_PLOT_COLORS["crimson"],
        annotation_text=f"95% ({pca_res['n_components_95']} PCs)",
        annotation_position="top right",
    )
    apply_light_theme(fig, title="PCA Scree & Cumulative Explained Variance", height=400)
    fig.update_layout(
        yaxis=dict(range=[0, 108], title="Explained Variance (%)"),
        xaxis_title="Principal Component",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def plot_pca_scatter_2d(
    proj_df: pd.DataFrame,
    color_series: pd.Series,
    color_title: str,
    pca_res: Dict[str, Any],
    query_mask: Optional[np.ndarray] = None,
) -> go.Figure:
    """2D scatter projection (PC1 vs PC2) colored by class, ground truth, or K-Means cluster."""
    plot_df = proj_df.copy()
    plot_df[color_title] = color_series.astype(str).values
    if query_mask is not None:
        plot_df["Origin"] = np.where(query_mask, "Active Query Flow", "Reference Baseline")
        symbol_col = "Origin"
    else:
        symbol_col = None

    fig = px.scatter(
        plot_df,
        x="PC1",
        y="PC2",
        color=color_title,
        symbol=symbol_col,
        color_discrete_sequence=CLUSTER_PALETTE + px.colors.qualitative.Safe,
        title=f"2D PCA Projection (PC1: {pca_res['pc1_var']:.1f}% • PC2: {pca_res['pc2_var']:.1f}%)",
    )
    apply_light_theme(fig, height=430)
    fig.update_traces(marker=dict(size=9, opacity=0.88, line=dict(width=0.8, color="#FFFFFF")))
    fig.update_layout(
        xaxis_title=f"PC1 ({pca_res['pc1_var']:.1f}% variance)",
        yaxis_title=f"PC2 ({pca_res['pc2_var']:.1f}% variance)",
    )
    return fig


def plot_pca_scatter_3d(
    proj_df: pd.DataFrame,
    color_series: pd.Series,
    color_title: str,
    pca_res: Dict[str, Any],
) -> go.Figure:
    """3D scatter projection (PC1, PC2, PC3) in clean light theme."""
    plot_df = proj_df.copy()
    plot_df[color_title] = color_series.astype(str).values

    fig = px.scatter_3d(
        plot_df,
        x="PC1",
        y="PC2",
        z="PC3",
        color=color_title,
        color_discrete_sequence=CLUSTER_PALETTE + px.colors.qualitative.Safe,
        title=f"3D PCA Projection (PC1–PC3: {pca_res['pc1_var'] + pca_res['pc2_var'] + pca_res['pc3_var']:.1f}% variance)",
    )
    apply_light_theme(fig, height=460)
    fig.update_traces(marker=dict(size=5, opacity=0.88))
    fig.update_layout(
        scene=dict(
            xaxis=dict(backgroundcolor="#FFFFFF", gridcolor="#E2E8F0", title=f"PC1 ({pca_res['pc1_var']:.1f}%)"),
            yaxis=dict(backgroundcolor="#FFFFFF", gridcolor="#E2E8F0", title=f"PC2 ({pca_res['pc2_var']:.1f}%)"),
            zaxis=dict(backgroundcolor="#FFFFFF", gridcolor="#E2E8F0", title=f"PC3 ({pca_res['pc3_var']:.1f}%)"),
        )
    )
    return fig


def plot_pca_loadings_bar(loadings_df: pd.DataFrame, pc_name: str) -> go.Figure:
    """Horizontal bar chart of top feature loadings on PC1 or PC2."""
    df_sorted = loadings_df.sort_values("Loading", ascending=True).copy()
    df_sorted["Sign"] = np.where(df_sorted["Loading"] >= 0, "Positive (+)", "Negative (-)")
    fig = px.bar(
        df_sorted,
        x="Loading",
        y="Feature",
        color="Sign",
        orientation="h",
        color_discrete_map={
            "Positive (+)": LIGHT_PLOT_COLORS["blue"],
            "Negative (-)": LIGHT_PLOT_COLORS["emerald"],
        },
        title=f"Top 10 Feature Loadings on {pc_name}",
    )
    apply_light_theme(fig, height=340)
    fig.update_layout(xaxis_title="Component Loading Weight", yaxis_title="")
    return fig


def plot_kmeans_elbow_and_silhouette(metrics_df: pd.DataFrame, selected_k: int) -> go.Figure:
    """Side-by-side Elbow (Inertia) and Silhouette Score curves across K."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Elbow Method (WCSS / Inertia)", "Silhouette Score (Higher = Better)"),
        horizontal_spacing=0.12,
    )
    fig.add_trace(
        go.Scatter(
            x=metrics_df["K"],
            y=metrics_df["Inertia"],
            mode="lines+markers",
            name="Inertia (WCSS)",
            line=dict(color=LIGHT_PLOT_COLORS["blue"], width=2.5),
            marker=dict(size=7),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=metrics_df["K"],
            y=metrics_df["Silhouette"],
            mode="lines+markers",
            name="Silhouette",
            line=dict(color=LIGHT_PLOT_COLORS["emerald"], width=2.5),
            marker=dict(size=7),
        ),
        row=1,
        col=2,
    )
    fig.add_vline(x=selected_k, line_dash="dash", line_color=LIGHT_PLOT_COLORS["amber"], row=1, col=1)
    fig.add_vline(x=selected_k, line_dash="dash", line_color=LIGHT_PLOT_COLORS["amber"], row=1, col=2)

    apply_light_theme(fig, title=f"Optimal Cluster Diagnostics (Selected K = {selected_k})", height=370)
    fig.update_xaxes(title_text="Number of Clusters (K)", dtick=1, row=1, col=1)
    fig.update_xaxes(title_text="Number of Clusters (K)", dtick=1, row=1, col=2)
    fig.update_yaxes(title_text="WCSS / Inertia", row=1, col=1)
    fig.update_yaxes(title_text="Silhouette Score", row=1, col=2)
    fig.update_layout(showlegend=False)
    return fig


def plot_cluster_vs_class_stacked(
    cluster_labels: np.ndarray,
    results_df: pd.DataFrame,
) -> go.Figure:
    """Stacked bar chart comparing unsupervised K-Means clusters vs. supervised traffic labels."""
    df_tmp = pd.DataFrame(
        {
            "Cluster": [f"Cluster {int(c)}" for c in cluster_labels],
            "Traffic Class": results_df["Predicted Attack"].values,
        }
    )
    counts = df_tmp.groupby(["Cluster", "Traffic Class"]).size().reset_index(name="Flows")
    fig = px.bar(
        counts,
        x="Cluster",
        y="Flows",
        color="Traffic Class",
        barmode="stack",
        color_discrete_sequence=CLUSTER_PALETTE + px.colors.qualitative.Set2,
        title="Unsupervised K-Means Clusters vs. Predicted Traffic Classes",
    )
    apply_light_theme(fig, height=400)
    fig.update_layout(xaxis_title="K-Means Cluster", yaxis_title="Flow Count")
    return fig
