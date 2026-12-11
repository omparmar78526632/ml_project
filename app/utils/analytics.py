"""
Visualizations and Plotly Analytics Utility for CyberGuard AI Dashboard.
Provides interactive cybersecurity charts: threat distribution, threat level donut,
dynamic confusion matrix, 5-model benchmark comparison, and Decision Tree feature importances.
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, List, Any


def apply_soc_theme(fig: go.Figure, title: str = None, height: int = None) -> go.Figure:
    """Apply consistent SOC dark theme styling to any Plotly figure."""
    fig.update_layout(
        paper_bgcolor="rgba(11, 15, 25, 0.7)",
        plot_bgcolor="rgba(15, 23, 42, 0.6)",
        font=dict(color="#E2E8F0", family="Inter, system-ui, sans-serif"),
        margin=dict(l=40, r=40, t=50, b=40),
    )
    if title:
        fig.update_layout(title=title)
    if height:
        fig.update_layout(height=height)
    fig.update_xaxes(
        gridcolor="#1E293B",
        zerolinecolor="#334155",
        tickfont=dict(color="#94A3B8"),
        title_font=dict(color="#CBD5E1"),
    )
    fig.update_yaxes(
        gridcolor="#1E293B",
        zerolinecolor="#334155",
        tickfont=dict(color="#94A3B8"),
        title_font=dict(color="#CBD5E1"),
    )
    return fig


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


def plot_threat_distribution(results_df: pd.DataFrame, model_name: str = "") -> go.Figure:
    """Interactive frequency-sorted bar chart of predicted threat classes."""
    counts = (
        results_df.groupby(["Display Attack", "Threat Level"])
        .size()
        .reset_index(name="Count")
        .sort_values(by="Count", ascending=False)
    )

    color_map = {
        "Critical": "#EF4444",
        "High": "#F97316",
        "Medium": "#38BDF8",
    }

    fig = px.bar(
        counts,
        x="Display Attack",
        y="Count",
        color="Threat Level",
        color_discrete_map=color_map,
        text="Count",
        title=f"Detected Threat Distribution — {model_name or 'Current Model'}",
    )

    apply_soc_theme(fig, height=420)
    fig.update_layout(
        xaxis_tickangle=-30,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    fig.update_traces(
        textposition="outside",
        marker_line_color="#0F172A",
        marker_line_width=1.2,
    )
    return fig


def plot_threat_level_donut(results_df: pd.DataFrame) -> go.Figure:
    """Donut chart illustrating severity tier proportions (Critical, High, Medium)."""
    tier_counts = results_df["Threat Level"].value_counts().reset_index()
    tier_counts.columns = ["Threat Level", "Count"]

    color_map = {
        "Critical": "#EF4444",
        "High": "#F97316",
        "Medium": "#06B6D4",
    }
    colors = [color_map.get(t, "#94A3B8") for t in tier_counts["Threat Level"]]

    total_records = len(results_df)

    fig = go.Figure(
        data=[
            go.Pie(
                labels=tier_counts["Threat Level"],
                values=tier_counts["Count"],
                hole=0.6,
                marker=dict(colors=colors, line=dict(color="#0B0F19", width=2)),
                textinfo="label+percent",
                hoverinfo="label+value+percent",
                pull=[0.05 if t == "Critical" else 0 for t in tier_counts["Threat Level"]],
            )
        ]
    )

    apply_soc_theme(fig, title="Threat Severity Tier Breakdown", height=380)
    fig.update_layout(
        showlegend=True,
        annotations=[
            dict(
                text=f"<b>{total_records:,}</b><br><span style='font-size:11px;color:#94A3B8'>Flows</span>",
                x=0.5,
                y=0.5,
                font_size=18,
                font_color="#F8FAFC",
                showarrow=False,
            )
        ],
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.15,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    return fig


def plot_model_comparison_bar() -> go.Figure:
    """Grouped bar chart comparing the 5 trained models on the validation set."""
    df_comp = pd.DataFrame(VALIDATION_BENCHMARK_DATA)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Validation Accuracy",
            x=df_comp["Model"],
            y=df_comp["Accuracy"] * 100,
            marker_color="#06B6D4",
            text=[f"{v*100:.2f}%" for v in df_comp["Accuracy"]],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Weighted F1-Score",
            x=df_comp["Model"],
            y=df_comp["Weighted F1"] * 100,
            marker_color="#3B82F6",
            text=[f"{v*100:.2f}%" for v in df_comp["Weighted F1"]],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Macro F1-Score",
            x=df_comp["Model"],
            y=df_comp["Macro F1"] * 100,
            marker_color="#8B5CF6",
            text=[f"{v*100:.2f}%" for v in df_comp["Macro F1"]],
            textposition="outside",
        )
    )

    apply_soc_theme(fig, title="5-Model Validation Benchmark (RT-IoT2022 Validation Set)", height=450)
    fig.update_layout(
        barmode="group",
        yaxis=dict(range=[50, 108], title="Score (%)", gridcolor="#1E293B"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    return fig


def plot_confusion_matrix_heatmap(
    cm: np.ndarray,
    class_names: List[str],
    model_name: str = ""
) -> go.Figure:
    """Dynamic interactive Plotly confusion matrix heatmap calculated on uploaded ground-truth data."""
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
            textfont={"size": 10, "color": "#F8FAFC"},
            colorscale=[
                [0.0, "#0B1120"],
                [0.01, "#1E293B"],
                [0.1, "#0E7490"],
                [0.4, "#0284C7"],
                [1.0, "#38BDF8"],
            ],
            hoverongaps=False,
            hovertemplate=(
                "<b>True Class:</b> %{y}<br>"
                "<b>Predicted:</b> %{x}<br>"
                "<b>Flows:</b> %{z}<extra></extra>"
            ),
        )
    )

    title_text = f"Confusion Matrix — {model_name} (Total: {total_samples:,} | Accuracy: {accuracy:.2f}%)"
    apply_soc_theme(fig, title=title_text, height=600)
    fig.update_layout(
        xaxis_title="Predicted Class",
        yaxis_title="True Class (Ground Truth)",
    )
    fig.update_xaxes(
        tickangle=-40,
        tickfont=dict(size=10, color="#CBD5E1"),
        gridcolor="rgba(0,0,0,0)",
    )
    fig.update_yaxes(
        autorange="reversed",
        tickfont=dict(size=10, color="#CBD5E1"),
        gridcolor="rgba(0,0,0,0)",
    )
    return fig


def plot_feature_importance_top20(dt_model: Any, feature_info: Dict[str, Any]) -> go.Figure:
    """Feature importance bar chart from Decision Tree (impurity-based Gini importance)."""
    proc_features = feature_info.get("processed_features", [])

    if not hasattr(dt_model, "feature_importances_") or len(proc_features) == 0:
        return go.Figure()

    importances = dt_model.feature_importances_
    df_fi = pd.DataFrame({"feature": proc_features, "importance": importances})
    df_fi = df_fi.sort_values(by="importance", ascending=False).reset_index(drop=True)

    top20 = df_fi.head(20).copy()
    top20 = top20.sort_values(by="importance", ascending=True)

    # Clean display labels
    clean_labels = [
        f.replace("num__", "").replace("cat__", "") for f in top20["feature"]
    ]
    top20["display_feature"] = clean_labels

    fig = px.bar(
        top20,
        x="importance",
        y="display_feature",
        orientation="h",
        title="Top 20 Most Influential Features (Decision Tree Impurity-Based Importance)",
        text=top20["importance"].apply(lambda v: f"{v*100:.2f}%"),
        color="importance",
        color_continuous_scale="Purples",
    )

    apply_soc_theme(fig, height=520)
    fig.update_layout(
        coloraxis_showscale=False,
        xaxis_title="Relative Feature Importance (Gini)",
        yaxis_title="Network Feature Identifier",
    )
    fig.update_traces(textposition="outside")
    return fig


def plot_score_distribution(results_df: pd.DataFrame, score_type: str = "Probability") -> go.Figure:
    """Distribution of model prediction scores (probabilities or decision scores)."""
    fig = px.histogram(
        results_df,
        x="Raw Score",
        nbins=25,
        title=f"Prediction {score_type} Distribution across Analyzed Flows",
        color_discrete_sequence=["#38BDF8"],
        marginal="box",
    )
    apply_soc_theme(fig, height=350)
    fig.update_layout(
        xaxis_title=f"Prediction {score_type}",
        yaxis_title="Flow Count",
    )
    return fig
