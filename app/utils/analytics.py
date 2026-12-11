"""
Visualizations and Plotly Analytics Utility for RT-IoT2022 Light Mode Dashboard.
Uses crisp `plotly_white` styling aligned with the Stripe / Vercel Light aesthetic
while keeping all existing chart exports backward-compatible.
"""

from typing import Any, Dict, List
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

BENIGN_TRAFFIC_CLASSES = {"MQTT_Publish", "Thing_Speak", "Wipro_bulb"}

LIGHT_PLOT_COLORS = {
    "paper_bg": "rgba(0,0,0,0)",
    "plot_bg": "#FFFFFF",
    "grid": "#E2E8F0",
    "zero": "#CBD5E1",
    "text": "#0F172A",
    "muted": "#475569",
    "blue": "#2563EB",
    "emerald": "#059669",
    "amber": "#D97706",
    "crimson": "#DC2626",
    "violet": "#7C3AED",
}

# Validation Benchmark Data for the 5 Models (Exact project validation values)
VALIDATION_BENCHMARK_DATA = [
    {
        "Model": "Decision Tree (Selected)",
        "Accuracy": 0.9975,
        "Weighted F1": 0.9975,
        "Macro F1": 0.9694,
        "Status": "Strongest Overall Baseline",
    },
    {
        "Model": "KNN (k=3)",
        "Accuracy": 0.9968,
        "Weighted F1": 0.9968,
        "Macro F1": 0.9590,
        "Status": "High Accuracy Baseline",
    },
    {
        "Model": "Logistic Regression",
        "Accuracy": 0.9873,
        "Weighted F1": 0.9887,
        "Macro F1": 0.8119,
        "Status": "Linear Classifier",
    },
    {
        "Model": "SVM (LinearSVC)",
        "Accuracy": 0.9868,
        "Weighted F1": 0.9874,
        "Macro F1": 0.8345,
        "Status": "Margin Classifier",
    },
    {
        "Model": "Naive Bayes",
        "Accuracy": 0.9011,
        "Weighted F1": 0.9100,
        "Macro F1": 0.5886,
        "Status": "Probabilistic Baseline",
    },
]


def apply_light_theme(fig: go.Figure, title: str = None, height: int = None) -> go.Figure:
    """Apply crisp plotly_white Stripe/Vercel Light styling to any Plotly figure."""
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor=LIGHT_PLOT_COLORS["paper_bg"],
        plot_bgcolor=LIGHT_PLOT_COLORS["plot_bg"],
        font=dict(color=LIGHT_PLOT_COLORS["text"], family="Inter, system-ui, sans-serif", size=12),
        title_font=dict(size=14, color=LIGHT_PLOT_COLORS["text"], family="Plus Jakarta Sans, Inter, sans-serif"),
        margin=dict(l=44, r=24, t=50, b=40),
        hoverlabel=dict(
            bgcolor="#FFFFFF",
            bordercolor="#CBD5E1",
            font=dict(color="#0F172A", family="JetBrains Mono, monospace", size=12),
        ),
    )
    if title:
        fig.update_layout(title=dict(text=title, x=0.01, xanchor="left"))
    if height:
        fig.update_layout(height=height)

    fig.update_xaxes(
        gridcolor=LIGHT_PLOT_COLORS["grid"],
        zerolinecolor=LIGHT_PLOT_COLORS["zero"],
        tickfont=dict(color=LIGHT_PLOT_COLORS["muted"], size=11),
        title_font=dict(color=LIGHT_PLOT_COLORS["muted"], size=12),
    )
    fig.update_yaxes(
        gridcolor=LIGHT_PLOT_COLORS["grid"],
        zerolinecolor=LIGHT_PLOT_COLORS["zero"],
        tickfont=dict(color=LIGHT_PLOT_COLORS["muted"], size=11),
        title_font=dict(color=LIGHT_PLOT_COLORS["muted"], size=12),
    )
    return fig


def apply_soc_theme(fig: go.Figure, title: str = None, height: int = None) -> go.Figure:
    """Backward-compatible wrapper applying the clean light theme."""
    return apply_light_theme(fig, title=title, height=height)


# -----------------------------------------------------------------------------
# VIEW 1 CHARTS (LIGHT THEME)
# -----------------------------------------------------------------------------
def plot_traffic_class_horizontal(results_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of flow counts per predicted class (Benign=Emerald, Attack=Red)."""
    df_tmp = results_df.copy()
    df_tmp["Category"] = np.where(
        df_tmp["Predicted Attack"].isin(BENIGN_TRAFFIC_CLASSES),
        "Benign / Normal IoT",
        "Attack / Intrusion",
    )
    counts = (
        df_tmp.groupby(["Predicted Attack", "Display Attack", "Category"])
        .size()
        .reset_index(name="Count")
        .sort_values(by="Count", ascending=True)
    )

    fig = px.bar(
        counts,
        x="Count",
        y="Predicted Attack",
        color="Category",
        orientation="h",
        text="Count",
        color_discrete_map={
            "Benign / Normal IoT": LIGHT_PLOT_COLORS["emerald"],
            "Attack / Intrusion": LIGHT_PLOT_COLORS["crimson"],
        },
        custom_data=["Display Attack"],
        title="Traffic Class Breakdown (Normal vs. Attack Flows)",
    )
    apply_light_theme(fig, height=400)
    fig.update_layout(
        xaxis_title="Number of Flows",
        yaxis_title="",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            title_text="",
        ),
    )
    fig.update_traces(
        textposition="outside",
        textfont=dict(family="JetBrains Mono, monospace", size=11, color="#0F172A"),
        hovertemplate="<b>%{y}</b> (%{customdata[0]})<br>Flows: %{x:,}<extra></extra>",
    )
    return fig


def plot_feature_distribution_comparison(
    raw_df: pd.DataFrame,
    results_df: pd.DataFrame,
    feature_col: str,
) -> go.Figure:
    """Compare Benign vs. Attack feature distributions using interactive box + jittered points."""
    if feature_col not in raw_df.columns or len(raw_df) != len(results_df):
        return apply_light_theme(go.Figure(), title=f"Feature '{feature_col}' unavailable", height=400)

    plot_df = pd.DataFrame(
        {
            "Value": pd.to_numeric(raw_df[feature_col], errors="coerce").fillna(0.0).values,
            "Category": np.where(
                results_df["Predicted Attack"].isin(BENIGN_TRAFFIC_CLASSES),
                "Benign / Normal IoT",
                "Attack / Intrusion",
            ),
            "Class": results_df["Predicted Attack"].values,
        }
    )

    fig = px.box(
        plot_df,
        x="Category",
        y="Value",
        color="Category",
        points="all",
        hover_data=["Class"],
        color_discrete_map={
            "Benign / Normal IoT": LIGHT_PLOT_COLORS["emerald"],
            "Attack / Intrusion": LIGHT_PLOT_COLORS["crimson"],
        },
        title=f"Normal vs. Attack Distribution — {feature_col}",
    )
    apply_light_theme(fig, height=400)
    fig.update_layout(
        showlegend=False,
        xaxis_title="",
        yaxis_title=feature_col,
    )
    return fig


# -----------------------------------------------------------------------------
# VIEW 2 CHARTS (WHY THIS MODEL IS BEST)
# -----------------------------------------------------------------------------
def plot_accuracy_vs_macro_f1() -> go.Figure:
    """Chart 1: Grouped bar chart comparing Validation Accuracy vs. Macro F1 across all 5 models."""
    df_comp = pd.DataFrame(VALIDATION_BENCHMARK_DATA)
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Validation Accuracy (%)",
            x=df_comp["Model"],
            y=df_comp["Accuracy"] * 100,
            marker_color=LIGHT_PLOT_COLORS["blue"],
            text=[f"{v * 100:.2f}%" for v in df_comp["Accuracy"]],
            textposition="outside",
            textfont=dict(family="JetBrains Mono, monospace", size=10, color="#0F172A"),
        )
    )
    fig.add_trace(
        go.Bar(
            name="Macro F1-Score (%)",
            x=df_comp["Model"],
            y=df_comp["Macro F1"] * 100,
            marker_color=LIGHT_PLOT_COLORS["emerald"],
            text=[f"{v * 100:.2f}%" for v in df_comp["Macro F1"]],
            textposition="outside",
            textfont=dict(family="JetBrains Mono, monospace", size=10, color="#0F172A"),
        )
    )
    apply_light_theme(fig, title="Chart 1 — Accuracy vs. Macro F1-Score Across All 5 Models", height=400)
    fig.update_layout(
        barmode="group",
        xaxis_title="",
        yaxis=dict(range=[45, 108], title="Score (%)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def plot_accuracy_vs_footprint(benchmark_df: pd.DataFrame) -> go.Figure:
    """Chart 2: Scatter/bubble plot of Validation Accuracy vs. Model File Size (log KB)."""
    fig = px.scatter(
        benchmark_df,
        x="Size (KB)",
        y="Val Accuracy (%)",
        size="Bubble Size",
        color="Model",
        text="Short Label",
        log_x=True,
        hover_data=["Macro F1 (%)", "File Size", "Batch Latency (ms)"],
        title="Chart 2 — Validation Accuracy vs. Model Footprint (Optimal = Top-Left)",
        color_discrete_sequence=[
            LIGHT_PLOT_COLORS["emerald"],
            LIGHT_PLOT_COLORS["crimson"],
            LIGHT_PLOT_COLORS["blue"],
            LIGHT_PLOT_COLORS["violet"],
            LIGHT_PLOT_COLORS["amber"],
        ],
    )
    apply_light_theme(fig, height=400)
    fig.update_traces(
        textposition="top center",
        textfont=dict(size=11, color="#0F172A", family="Inter, sans-serif"),
        marker=dict(line=dict(width=1.5, color="#FFFFFF")),
    )
    fig.update_layout(
        showlegend=False,
        xaxis_title="Model File Size on Disk (KB, log scale)",
        yaxis=dict(range=[88, 101.5], title="Validation Accuracy (%)"),
    )
    return fig


def plot_top10_feature_importance(dt_model: Any, feature_info: Dict[str, Any]) -> go.Figure:
    """Horizontal bar chart of top 10 most important features driving Decision Tree splits."""
    proc_features = feature_info.get("processed_features", [])
    if not hasattr(dt_model, "feature_importances_") or len(proc_features) == 0:
        return apply_light_theme(go.Figure(), title="Top 10 Features", height=380)

    df_fi = pd.DataFrame({"feature": proc_features, "importance": dt_model.feature_importances_})
    top10 = df_fi.sort_values(by="importance", ascending=False).head(10).sort_values(by="importance", ascending=True)
    top10["display_feature"] = [f.replace("num__", "").replace("cat__", "") for f in top10["feature"]]

    fig = px.bar(
        top10,
        x="importance",
        y="display_feature",
        orientation="h",
        text=top10["importance"].apply(lambda v: f"{v * 100:.2f}%"),
        color_discrete_sequence=[LIGHT_PLOT_COLORS["blue"]],
        title="Chart 3A — Top 10 Decision Tree Split Features",
    )
    apply_light_theme(fig, height=380)
    fig.update_layout(xaxis_title="Gini Importance", yaxis_title="")
    fig.update_traces(
        textposition="outside",
        textfont=dict(family="JetBrains Mono, monospace", size=10, color="#0F172A"),
    )
    return fig


def plot_model_consensus_bar(consensus_counts: pd.DataFrame) -> go.Figure:
    """Bar chart showing how often all 5 classifiers agree on the active dataset."""
    fig = px.bar(
        consensus_counts,
        x="Agreement",
        y="Flows",
        text="Pct Label",
        color="Agreement",
        color_discrete_map={
            "5/5 Unanimous": LIGHT_PLOT_COLORS["emerald"],
            "4/5 Strong Majority": LIGHT_PLOT_COLORS["blue"],
            "3/5 Split Majority": LIGHT_PLOT_COLORS["amber"],
            "<=2/5 Divergent": LIGHT_PLOT_COLORS["crimson"],
        },
        title="Chart 3B — Live 5-Model Consensus on Active Dataset",
    )
    apply_light_theme(fig, height=380)
    fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Flow Count")
    fig.update_traces(
        textposition="outside",
        textfont=dict(family="JetBrains Mono, monospace", size=11, color="#0F172A"),
    )
    return fig


# -----------------------------------------------------------------------------
# EXISTING FUNCTIONS (PRESERVED FOR test_all_models.py & FULL COMPATIBILITY)
# -----------------------------------------------------------------------------
def plot_threat_distribution(results_df: pd.DataFrame, model_name: str = "") -> go.Figure:
    """Interactive frequency-sorted bar chart of predicted threat classes."""
    counts = (
        results_df.groupby(["Display Attack", "Threat Level"])
        .size()
        .reset_index(name="Count")
        .sort_values(by="Count", ascending=False)
    )
    color_map = {
        "Critical": LIGHT_PLOT_COLORS["crimson"],
        "High": LIGHT_PLOT_COLORS["amber"],
        "Medium": LIGHT_PLOT_COLORS["emerald"],
    }
    fig = px.bar(
        counts,
        x="Display Attack",
        y="Count",
        color="Threat Level",
        color_discrete_map=color_map,
        text="Count",
        title=f"Traffic & Attack Class Distribution — {model_name or 'Active Model'}",
    )
    apply_light_theme(fig, height=400)
    fig.update_layout(xaxis_tickangle=-25, xaxis_title="", yaxis_title="Flow Count")
    fig.update_traces(textposition="outside")
    return fig


def plot_threat_level_donut(results_df: pd.DataFrame) -> go.Figure:
    """Donut chart illustrating severity tier proportions."""
    tier_counts = results_df["Threat Level"].value_counts().reset_index()
    tier_counts.columns = ["Threat Level", "Count"]
    color_map = {
        "Critical": LIGHT_PLOT_COLORS["crimson"],
        "High": LIGHT_PLOT_COLORS["amber"],
        "Medium": LIGHT_PLOT_COLORS["emerald"],
    }
    colors = [color_map.get(t, "#64748B") for t in tier_counts["Threat Level"]]
    fig = go.Figure(
        data=[
            go.Pie(
                labels=tier_counts["Threat Level"],
                values=tier_counts["Count"],
                hole=0.62,
                marker=dict(colors=colors, line=dict(color="#FFFFFF", width=2)),
                textinfo="label+percent",
            )
        ]
    )
    apply_light_theme(fig, title="Severity Tier Share", height=400)
    return fig


def plot_model_comparison_bar() -> go.Figure:
    """Grouped bar chart comparing the 5 trained models on the validation set."""
    return plot_accuracy_vs_macro_f1()


def plot_live_multi_model_comparison(comparison_df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart comparing live batch metrics across all 5 classifiers."""
    fig = go.Figure()
    for col, color in [
        ("Accuracy (%)", LIGHT_PLOT_COLORS["blue"]),
        ("Precision (%)", LIGHT_PLOT_COLORS["emerald"]),
        ("Recall (%)", LIGHT_PLOT_COLORS["amber"]),
        ("Macro F1 (%)", LIGHT_PLOT_COLORS["violet"]),
    ]:
        if col in comparison_df.columns:
            fig.add_trace(
                go.Bar(
                    name=col.replace(" (%)", ""),
                    x=comparison_df["Model"],
                    y=comparison_df[col],
                    marker_color=color,
                    text=[f"{v:.1f}%" for v in comparison_df[col]],
                    textposition="outside",
                )
            )
    apply_light_theme(fig, title="Live Batch Metrics — All 5 Classifiers", height=400)
    fig.update_layout(barmode="group", yaxis=dict(range=[0, 112], title="Score (%)"))
    return fig


def plot_confusion_matrix_heatmap(
    cm: np.ndarray,
    class_names: List[str],
    model_name: str = "",
) -> go.Figure:
    """Dynamic interactive Plotly confusion matrix heatmap."""
    short_labels = [
        c.replace("_poisioning", " Poison")
        .replace("DDOS_", "DDoS ")
        .replace("DOS_", "DoS ")
        .replace("Metasploit_Brute_Force_SSH", "SSH Brute")
        .replace("NMAP_", "Nmap ")
        .replace("_SCAN", " Scan")
        .replace("_scan", " Scan")
        .replace("_", " ")
        for c in class_names
    ]
    total_samples = int(np.sum(cm))
    correct_samples = int(np.trace(cm))
    accuracy = (correct_samples / max(1, total_samples)) * 100
    z_text = [[str(val) if val > 0 else "0" for val in row] for row in cm]

    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=short_labels,
            y=short_labels,
            text=z_text,
            texttemplate="%{text}",
            textfont={"size": 10, "family": "JetBrains Mono, monospace"},
            colorscale=[[0.0, "#F8FAFC"], [0.1, "#DBEAFE"], [0.5, "#60A5FA"], [1.0, "#1D4ED8"]],
            hoverongaps=False,
        )
    )
    apply_light_theme(
        fig,
        title=f"Confusion Matrix — {model_name} (Flows: {total_samples:,} | Accuracy: {accuracy:.2f}%)",
        height=540,
    )
    fig.update_xaxes(tickangle=-35, gridcolor="rgba(0,0,0,0)")
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
    return fig


def plot_feature_importance_top20(dt_model: Any, feature_info: Dict[str, Any]) -> go.Figure:
    """Top 20 Decision Tree feature importances."""
    proc_features = feature_info.get("processed_features", [])
    if not hasattr(dt_model, "feature_importances_") or len(proc_features) == 0:
        return go.Figure()

    df_fi = pd.DataFrame({"feature": proc_features, "importance": dt_model.feature_importances_})
    top20 = df_fi.sort_values(by="importance", ascending=False).head(20).sort_values(by="importance", ascending=True)
    top20["display_feature"] = [f.replace("num__", "").replace("cat__", "") for f in top20["feature"]]

    fig = px.bar(
        top20,
        x="importance",
        y="display_feature",
        orientation="h",
        title="Top 20 Most Influential Features (Decision Tree Gini Importance)",
        text=top20["importance"].apply(lambda v: f"{v * 100:.2f}%"),
        color_discrete_sequence=[LIGHT_PLOT_COLORS["blue"]],
    )
    apply_light_theme(fig, height=520)
    fig.update_traces(textposition="outside")
    return fig


def plot_score_distribution(results_df: pd.DataFrame, score_type: str = "Probability") -> go.Figure:
    """Distribution of model prediction scores."""
    fig = px.histogram(
        results_df,
        x="Raw Score",
        nbins=25,
        title=f"Prediction {score_type} Distribution",
        color_discrete_sequence=[LIGHT_PLOT_COLORS["blue"]],
        marginal="box",
    )
    apply_light_theme(fig, height=340)
    return fig
