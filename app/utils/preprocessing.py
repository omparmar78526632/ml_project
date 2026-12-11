"""
Preprocessing and Inference Utility for CyberGuard AI IoT Threat Analytics.
Implements strict schema validation, ColumnTransformer execution for benchmark models,
dedicated 80-feature pipeline for production deployment Decision Tree,
and concise attack intelligence profiles grounded in RT-IoT2022 dataset context.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any, Optional
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)

# Threat Level Mapping as specified in Project Requirements
THREAT_LEVEL_MAPPING = {
    # Critical Tier
    "DOS_SYN_Hping": "Critical",
    "DDOS_Slowloris": "Critical",
    "Metasploit_Brute_Force_SSH": "Critical",
    # High Tier
    "ARP_poisioning": "High",
    "NMAP_FIN_SCAN": "High",
    "NMAP_OS_DETECTION": "High",
    "NMAP_TCP_scan": "High",
    "NMAP_UDP_SCAN": "High",
    "NMAP_XMAS_TREE_SCAN": "High",
    # Medium Tier
    "MQTT_Publish": "Medium",
    "Thing_Speak": "Medium",
    "Wipro_bulb": "Medium",
}

THREAT_COLORS = {
    "Critical": "#EF4444",  # Crimson Red
    "High": "#F97316",      # Vibrant Orange
    "Medium": "#06B6D4",    # Cyan / Warning Yellow
    "Normal": "#10B981",    # Emerald Green
}

READABLE_ATTACK_NAMES = {
    "ARP_poisioning": "ARP Poisoning",
    "DDOS_Slowloris": "DDoS Slowloris",
    "DOS_SYN_Hping": "DoS SYN Flood (Hping)",
    "MQTT_Publish": "MQTT Publish Telemetry Flood",
    "Metasploit_Brute_Force_SSH": "Metasploit SSH Brute Force",
    "NMAP_FIN_SCAN": "Nmap Stealth FIN Scan",
    "NMAP_OS_DETECTION": "Nmap OS Fingerprinting",
    "NMAP_TCP_scan": "Nmap TCP Connect Scan",
    "NMAP_UDP_SCAN": "Nmap UDP Port Scan",
    "NMAP_XMAS_TREE_SCAN": "Nmap Xmas Tree Scan",
    "Thing_Speak": "ThingSpeak Telemetry Abuse",
    "Wipro_bulb": "Wipro Smart Bulb Protocol Exploit",
}

# Categorical options supported by saved preprocessor OneHotEncoder
PROTO_OPTIONS = ["tcp", "udp", "icmp"]
SERVICE_OPTIONS = ["-", "dhcp", "dns", "http", "irc", "mqtt", "ntp", "ssh", "ssl"]

# Grounded Attack Guidance Profiles (Derived strictly from RT-IoT2022 dataset context)
ATTACK_PROFILES = {
    "DOS_SYN_Hping": {
        "threat_level": "Critical",
        "explanation": "High-frequency TCP SYN packet flood generated via Hping to exhaust socket connection states on target servers.",
        "recommended_response": "Activate TCP SYN cookies, apply per-IP connection rate limits at perimeter firewalls, and drop malformed SYN bursts.",
    },
    "DDOS_Slowloris": {
        "threat_level": "Critical",
        "explanation": "Low-and-slow application-layer HTTP flood holding web server connections open with incomplete header requests.",
        "recommended_response": "Set strict HTTP keep-alive timeouts, limit concurrent open sockets per client, and route traffic through a reverse proxy.",
    },
    "Metasploit_Brute_Force_SSH": {
        "threat_level": "Critical",
        "explanation": "Automated dictionary attack via Metasploit targeting SSH authentication on IoT management interfaces.",
        "recommended_response": "Enforce public key authentication, disable direct root SSH login, and trigger automated IP ban via Fail2ban.",
    },
    "ARP_poisioning": {
        "threat_level": "High",
        "explanation": "Spoofed ARP announcements linking the attacker's MAC address with a gateway IP to intercept or tamper with subnet traffic.",
        "recommended_response": "Enable Dynamic ARP Inspection (DAI) and DHCP snooping on managed switches; configure static gateway ARP bindings.",
    },
    "NMAP_TCP_scan": {
        "threat_level": "High",
        "explanation": "Active TCP SYN/connect scanning probing destination ports to identify listening network services.",
        "recommended_response": "Block unsolicited inbound port sweep probes at the firewall and log reconnaissance signatures in the network IDS.",
    },
    "NMAP_UDP_SCAN": {
        "threat_level": "High",
        "explanation": "UDP port probing targeting stateless services (e.g. DNS, SNMP, CoAP) to discover responsive open ports.",
        "recommended_response": "Restrict unnecessary UDP listening services and rate-limit outbound ICMP Port Unreachable responses.",
    },
    "NMAP_XMAS_TREE_SCAN": {
        "threat_level": "High",
        "explanation": "Stealth TCP reconnaissance with FIN, URG, and PSH flags enabled simultaneously to bypass basic packet filters.",
        "recommended_response": "Enforce stateful packet filtering rules to drop TCP packets exhibiting non-standard flag combinations.",
    },
    "NMAP_FIN_SCAN": {
        "threat_level": "High",
        "explanation": "Stealthy probe transmitting standalone FIN packets outside of established sessions to determine closed vs open ports.",
        "recommended_response": "Configure stateful firewall rules to drop unsolicited FIN packets that lack an active session record.",
    },
    "NMAP_OS_DETECTION": {
        "threat_level": "High",
        "explanation": "Fingerprinting probes measuring TCP window size, options, and flag behaviors to identify the underlying operating system.",
        "recommended_response": "Normalize TCP stack option responses where supported and isolate IoT administrative subnets.",
    },
    "MQTT_Publish": {
        "threat_level": "Medium",
        "explanation": "Anomalous high-volume MQTT message publishing to broker topics, straining message brokers or flooding telemetry channels.",
        "recommended_response": "Implement client TLS certificate authentication, enforce topic-level ACLs, and apply rate-limiting per client ID.",
    },
    "Thing_Speak": {
        "threat_level": "Medium",
        "explanation": "Excessive polling or unauthorized data transfers communicating with public ThingSpeak cloud IoT REST channels.",
        "recommended_response": "Enforce outbound egress filtering to permit only approved cloud API endpoints and monitor payload transmission rates.",
    },
    "Wipro_bulb": {
        "threat_level": "Medium",
        "explanation": "Protocol manipulation and command injection directed at local Wipro smart bulb lighting control services.",
        "recommended_response": "Place smart home devices on an isolated IoT VLAN, block inter-VLAN discovery broadcasts, and disable local unauthenticated APIs.",
    },
}


def get_attack_summary_breakdown(results_df: pd.DataFrame) -> List[Dict[str, Any]]:
    """
    Generate structured attack information for every predicted threat in the batch:
    - Attack type
    - Threat level
    - Number of detected records
    - Percentage of total records
    - Short explanation
    - Recommended security response
    """
    total_records = len(results_df)
    breakdown = []

    counts = results_df["Predicted Attack"].value_counts()
    for attack_type, count in counts.items():
        pct = (count / total_records) * 100
        threat_level = THREAT_LEVEL_MAPPING.get(attack_type, "Medium")
        profile = ATTACK_PROFILES.get(attack_type, {
            "threat_level": threat_level,
            "explanation": "Network flow anomaly identified by trained IoT intrusion model.",
            "recommended_response": "Audit device socket connections and restrict communication to verified subnets.",
        })
        breakdown.append({
            "attack_type": attack_type,
            "display_name": READABLE_ATTACK_NAMES.get(attack_type, attack_type),
            "threat_level": threat_level,
            "count": int(count),
            "percentage": float(pct),
            "explanation": profile["explanation"],
            "recommended_response": profile["recommended_response"],
        })
    return breakdown


# -----------------------------------------------------------------------------
# BENCHMARK PIPELINE FUNCTIONS (82 -> 92 Features)
# -----------------------------------------------------------------------------
def validate_input_data(df: pd.DataFrame, feature_info: Dict[str, Any]) -> Dict[str, Any]:
    """Validate uploaded dataset schema against the 82 original input features."""
    if df is None or len(df) == 0:
        return {
            "is_valid": False,
            "has_ground_truth": False,
            "error": "The uploaded dataset is empty.",
            "rows": 0,
            "cols": 0,
            "missing_columns": feature_info.get("original_features", []),
            "extra_columns": [],
            "nan_count": 0,
        }

    df_columns = list(df.columns)
    required_features = feature_info.get("original_features", [])
    has_ground_truth = "Attack_type" in df_columns

    missing_cols = [c for c in required_features if c not in df_columns]
    extra_cols = [c for c in df_columns if c not in required_features and c != "Attack_type"]

    is_valid = len(missing_cols) == 0
    nan_count = 0
    if is_valid:
        subset = df[required_features]
        nan_count = int(subset.isna().sum().sum())

    return {
        "is_valid": is_valid,
        "has_ground_truth": has_ground_truth,
        "rows": len(df),
        "cols": len(df_columns),
        "missing_columns": missing_cols,
        "present_columns": [c for c in required_features if c in df_columns],
        "extra_columns": extra_cols,
        "nan_count": nan_count,
        "error": None if is_valid else f"Dataset is missing {len(missing_cols)} of the 82 required features.",
    }


def preprocess_data(
    df: pd.DataFrame,
    feature_info: Dict[str, Any],
    preprocessor: Any
) -> Tuple[np.ndarray, Optional[pd.Series], pd.DataFrame]:
    """Execute ColumnTransformer transformation (82 features -> 92 processed features)."""
    required_features = feature_info.get("original_features", [])
    num_features = feature_info.get("numeric_features", [])
    cat_features = feature_info.get("categorical_features", [])

    y_true = df["Attack_type"].copy() if "Attack_type" in df.columns else None
    X = df[required_features].copy()

    for col in num_features:
        if col in X.columns:
            X[col] = pd.to_numeric(X[col], errors="coerce")
            X[col] = X[col].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    for col in cat_features:
        if col in X.columns:
            X[col] = X[col].astype(str).str.strip().str.lower()
            X[col] = X[col].replace(["nan", "none", ""], "-")

    X_processed = preprocessor.transform(X)
    return X_processed, y_true, X


def predict_with_model(
    model: Any,
    X_processed: np.ndarray,
    df_original: pd.DataFrame,
    model_meta: Dict[str, Any]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate model predictions, scores, and threat levels for benchmark models."""
    predictions = model.predict(X_processed)
    n_samples = len(predictions)

    supports_proba = model_meta.get("supports_proba", False) and hasattr(model, "predict_proba")
    supports_decision = hasattr(model, "decision_function")

    raw_scores = []
    score_labels = []

    if supports_proba:
        probs = model.predict_proba(X_processed)
        max_probs = np.max(probs, axis=1)
        raw_scores = [float(p) for p in max_probs]
        score_labels = [f"{p*100:.1f}% (Prob)" for p in max_probs]
    elif supports_decision:
        dec_scores = model.decision_function(X_processed)
        if dec_scores.ndim > 1:
            max_decs = np.max(dec_scores, axis=1)
        else:
            max_decs = dec_scores
        raw_scores = [float(s) for s in max_decs]
        score_labels = [f"{s:+.2f} (Score)" for s in max_decs]
    else:
        raw_scores = [1.0] * n_samples
        score_labels = ["100.0%"] * n_samples

    threat_levels = [THREAT_LEVEL_MAPPING.get(p, "Medium") for p in predictions]
    display_names = [READABLE_ATTACK_NAMES.get(p, p) for p in predictions]
    record_ids = [f"FLOW-{i+1:05d}" for i in range(n_samples)]

    results_summary = pd.DataFrame({
        "Record ID": record_ids,
        "Predicted Attack": predictions,
        "Display Attack": display_names,
        "Threat Level": threat_levels,
        "Prediction Score": score_labels,
        "Raw Score": raw_scores,
    })

    download_df = df_original.copy()
    download_df.insert(0, "Record_ID", record_ids)
    download_df["Predicted_Attack"] = predictions
    download_df["Display_Attack"] = display_names
    download_df["Threat_Level"] = threat_levels
    download_df["Prediction_Score"] = score_labels
    download_df["Model_Used"] = model_meta.get("filename", "model")

    return results_summary, download_df


def predict_single_flow(
    flow_dict: Dict[str, Any],
    feature_info: Dict[str, Any],
    preprocessor: Any,
    model: Any,
    model_meta: Dict[str, Any]
) -> Dict[str, Any]:
    """Run prediction on a single network flow for benchmark suite."""
    required_features = feature_info.get("original_features", [])
    df_single = pd.DataFrame([{f: flow_dict.get(f, 0.0) for f in required_features}])

    X_proc, _, _ = preprocess_data(df_single, feature_info, preprocessor)
    prediction = model.predict(X_proc)[0]
    threat_level = THREAT_LEVEL_MAPPING.get(prediction, "Medium")
    readable_name = READABLE_ATTACK_NAMES.get(prediction, prediction)

    score_val = 1.0
    score_display = ""
    top_3 = []
    classes = model.classes_ if hasattr(model, "classes_") else []

    if model_meta.get("supports_proba", False) and hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_proc)[0]
        class_probs = sorted(zip(classes, probs), key=lambda x: x[1], reverse=True)
        top_3 = [
            {
                "class": c,
                "display": READABLE_ATTACK_NAMES.get(c, c),
                "score_text": f"{p*100:.1f}%",
                "val": float(p),
                "threat": THREAT_LEVEL_MAPPING.get(c, "Medium"),
            }
            for c, p in class_probs[:3]
        ]
        score_val = float(class_probs[0][1])
        score_display = f"{score_val*100:.1f}% (Probability)"

    elif hasattr(model, "decision_function"):
        dec_scores = model.decision_function(X_proc)[0]
        if isinstance(dec_scores, np.ndarray) and len(dec_scores) == len(classes):
            class_scores = sorted(zip(classes, dec_scores), key=lambda x: x[1], reverse=True)
            top_3 = [
                {
                    "class": c,
                    "display": READABLE_ATTACK_NAMES.get(c, c),
                    "score_text": f"{s:+.2f}",
                    "val": float(s),
                    "threat": THREAT_LEVEL_MAPPING.get(c, "Medium"),
                }
                for c, s in class_scores[:3]
            ]
            score_val = float(class_scores[0][1])
            score_display = f"{score_val:+.2f} (Decision Score)"
        else:
            score_display = f"{float(dec_scores):+.2f} (Decision Score)"

    profile = ATTACK_PROFILES.get(prediction, {
        "threat_level": threat_level,
        "explanation": "Flow matches recognized IoT attack signature.",
        "recommended_response": "Audit local subnet telemetry and enforce firewall rate limits.",
    })

    return {
        "prediction": prediction,
        "display_name": readable_name,
        "threat_level": threat_level,
        "score_display": score_display,
        "score_val": score_val,
        "is_proba": model_meta.get("supports_proba", False),
        "top_3": top_3,
        "profile": profile,
    }


# -----------------------------------------------------------------------------
# DEDICATED PRODUCTION PIPELINE FUNCTIONS (80 NUMERICAL FEATURES)
# -----------------------------------------------------------------------------
def validate_production_dataset(df: pd.DataFrame, prod_features: List[str]) -> Dict[str, Any]:
    """Validate uploaded dataset schema against the 80 required numerical features for production model."""
    if df is None or len(df) == 0:
        return {"is_valid": False, "missing": prod_features, "rows": 0, "cols": 0, "has_ground_truth": False}

    cols = list(df.columns)
    missing = [f for f in prod_features if f not in cols]
    has_ground_truth = "Attack_type" in cols
    is_valid = len(missing) == 0

    return {
        "is_valid": is_valid,
        "missing": missing,
        "present": [f for f in prod_features if f in cols],
        "extra": [c for c in cols if c not in prod_features and c != "Attack_type"],
        "rows": len(df),
        "cols": len(cols),
        "has_ground_truth": has_ground_truth,
    }


def predict_production_pipeline(
    df: pd.DataFrame,
    prod_features: List[str],
    prod_scaler: Any,
    prod_model: Any
) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[pd.Series]]:
    """
    Execute dedicated production pipeline (80 numerical features -> StandardScaler -> DecisionTreeClassifier).
    Categorical proto/service are strictly omitted to guarantee deterministic line-rate deployment.
    """
    y_true = df["Attack_type"].copy() if "Attack_type" in df.columns else None

    # Deterministically extract the 80 numerical features
    X = df[prod_features].copy()
    for col in prod_features:
        X[col] = pd.to_numeric(X[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # Scale using production StandardScaler (DO NOT FIT)
    X_scaled = prod_scaler.transform(X)

    # Predict with production Decision Tree
    predictions = prod_model.predict(X_scaled)
    probs = prod_model.predict_proba(X_scaled)
    max_probs = np.max(probs, axis=1)

    threat_levels = [THREAT_LEVEL_MAPPING.get(p, "Medium") for p in predictions]
    display_names = [READABLE_ATTACK_NAMES.get(p, p) for p in predictions]
    record_ids = [f"PROD-{i+1:05d}" for i in range(len(df))]

    results_summary = pd.DataFrame({
        "Record ID": record_ids,
        "Predicted Attack": predictions,
        "Display Attack": display_names,
        "Threat Level": threat_levels,
        "Model Confidence": [f"{p*100:.1f}%" for p in max_probs],
        "Raw Score": [float(p) for p in max_probs],
    })

    download_df = df.copy()
    download_df.insert(0, "Record_ID", record_ids)
    download_df["Predicted_Attack"] = predictions
    download_df["Display_Attack"] = display_names
    download_df["Threat_Level"] = threat_levels
    download_df["Model_Confidence"] = [round(float(p) * 100, 2) for p in max_probs]
    download_df["Engine"] = "Production Decision Tree (80 Numerical Features)"

    return results_summary, download_df, y_true


def calculate_evaluation_metrics(
    y_true: pd.Series,
    y_pred: pd.Series,
    class_names: List[str]
) -> Dict[str, Any]:
    """Calculate full classification metrics, classification report DataFrame, and confusion matrix."""
    acc = accuracy_score(y_true, y_pred)
    w_prec, w_rec, w_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    m_prec, m_rec, m_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )

    rep_dict = classification_report(
        y_true, y_pred, labels=class_names, output_dict=True, zero_division=0
    )

    rep_rows = []
    for c in class_names:
        if c in rep_dict:
            rep_rows.append({
                "Attack Class": c,
                "Display Name": READABLE_ATTACK_NAMES.get(c, c),
                "Precision": round(rep_dict[c]["precision"], 4),
                "Recall": round(rep_dict[c]["recall"], 4),
                "F1-Score": round(rep_dict[c]["f1-score"], 4),
                "Support": int(rep_dict[c]["support"]),
                "Threat Level": THREAT_LEVEL_MAPPING.get(c, "Medium"),
            })
    df_report = pd.DataFrame(rep_rows)
    cm = confusion_matrix(y_true, y_pred, labels=class_names)

    return {
        "accuracy": acc,
        "weighted_precision": w_prec,
        "weighted_recall": w_rec,
        "weighted_f1": w_f1,
        "macro_f1": m_f1,
        "classification_report_df": df_report,
        "confusion_matrix": cm,
        "class_names": class_names,
    }
