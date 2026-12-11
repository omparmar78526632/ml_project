# AI-Powered IoT Intrusion Detection and Cyber Threat Analytics Dashboard 🛡️

A production-grade, multi-model Security Operations Center (SOC) Streamlit dashboard for classifying network intrusions across IoT ecosystems using the **RT-IoT2022 dataset** and 5 pre-trained machine learning classifiers.

---

## 📌 Executive Summary

Modern Internet of Things (IoT) devices deployed in industrial, smart-home, and healthcare environments communicate over specialized lightweight protocols (e.g. MQTT, HTTP, DNS) and are frequent targets of high-volume and stealthy cyber attacks. This dashboard provides real-time threat monitoring and forensic batch analysis across **12 attack categories**, mapping detected threats to **Critical, High, and Medium SOC severity tiers** with MITRE ATT&CK mitigation guidance.

---

## ⚙️ Multi-Model Architecture

The application loads 5 pre-trained models from `d:\ml_lab\ml_project\notebooks\dashboard_models` and allows dynamic switching:

| Model | Type | Validation Accuracy | Validation Weighted F1 | Validation Macro F1 | Scoring Metric | Status |
|---|---|---:|---:|---:|---|---|
| **Decision Tree** | CART (Gini) | **99.75%** | **99.75%** | **96.94%** | Probability | **Selected Production Model** |
| **KNN** | k=3 (Euclidean) | 99.68% | 99.68% | 95.90% | Probability | Comparative Baseline |
| **Logistic Regression** | Multinomial L2 | 98.73% | 98.87% | 81.19% | Probability | Linear Baseline |
| **SVM** | LinearSVC (OvR) | 98.68% | 98.74% | 83.45% | Decision Score | Margin Baseline |
| **Naive Bayes** | Gaussian NB | 90.11% | 91.00% | 58.86% | Probability | Probabilistic Baseline |

> **Model Selection Principle:** Selecting a model from the sidebar dynamically loads that model's `.pkl` artifact, transforms the input using the saved ColumnTransformer pipeline, and performs live prediction. No model retraining occurs.

---

## 🏛️ Data Pipeline & Preprocessing

```text
       Raw Input (CSV or Single Flow Form)
                       ↓
  Schema Audit (80 Numerical + proto + service)
                       ↓
    Ground Truth Separation (Attack_type isolated)
                       ↓
  ColumnTransformer (StandardScaler + OneHotEncoder)
                       ↓
         Processed Matrix (92 Dimensions)
                       ↓
     Selected Model (Decision Tree, KNN, etc.)
                       ↓
  Predictions, Scores & Threat Tier Classification
```

### Input Schema (82 Features)
- **80 Numerical Features**: Flow duration, packet counts, rates, TCP flags, window sizes, payload statistics, inter-arrival times.
- **2 Categorical Features**:
  - `proto`: `['tcp', 'udp', 'icmp']`
  - `service`: `['-', 'dhcp', 'dns', 'http', 'irc', 'mqtt', 'ntp', 'ssh', 'ssl']`
- **Optional Column**:
  - `Attack_type`: Used strictly for evaluation (Accuracy, Precision, Recall, F1, Confusion Matrix). Never passed as a feature to models.

---

## 🎯 Threat Severity Tiers (12 Attack Classes)

| Threat Level | Attack Classes | Impact & Response |
|---|---|---|
| **CRITICAL** | `DOS_SYN_Hping`<br>`DDOS_Slowloris`<br>`Metasploit_Brute_Force_SSH` | Resource exhaustion and unauthorized administrative takeover; immediate automated rate-limiting and host quarantine. |
| **HIGH** | `ARP_poisioning`<br>`NMAP_FIN_SCAN`<br>`NMAP_OS_DETECTION`<br>`NMAP_TCP_scan`<br>`NMAP_UDP_SCAN`<br>`NMAP_XMAS_TREE_SCAN` | Subnet spoofing and active network reconnaissance; update firewall rules and enable Dynamic ARP Inspection. |
| **MEDIUM** | `MQTT_Publish`<br>`Thing_Speak`<br>`Wipro_bulb` | Telemetry flood, broker exhaustion, cloud exfiltration; enforce topic ACLs and isolate IoT VLANs. |

---

## 🚀 Running the Dashboard

### 1. Prerequisites
Install dependencies:
```bash
cd D:\ml_lab\ml_project\app
pip install -r requirements.txt
```

### 2. Launch the Application
```bash
streamlit run app.py
```
*(Or execute `python app.py` — an automatic Streamlit launcher wrapper will start the application).*

Open your browser at `http://localhost:8501`.

---

## 📁 Artifacts & Directory Structure

```text
D:\ml_lab\ml_project\
├── app/
│   ├── app.py                      # Main Streamlit SOC Application
│   ├── requirements.txt            # Production dependencies
│   ├── README.md                   # System documentation
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── model_loader.py         # Multi-model cached loading & registry
│   │   ├── preprocessing.py        # 82-to-92 feature pipeline & metrics
│   │   ├── analytics.py            # Dark Plotly SOC visualizations
│   │   └── ui_components.py        # CSS styling, KPI cards & threat badges
│   └── sample_data/
│       ├── sample_iot_traffic_all_classes.csv  # 120-flow multi-class labeled sample
│       ├── sample_iot_traffic_unlabeled.csv    # 120-flow operational unlabeled sample
│       └── sample_single_flow.csv              # Single-flow sample
└── notebooks/
    └── dashboard_models/           # Saved trained model artifacts
        ├── decision_tree.pkl
        ├── knn.pkl
        ├── logistic_regression.pkl
        ├── svm.pkl
        ├── naive_bayes.pkl
        ├── preprocessor.pkl
        ├── feature_info.pkl
        └── class_names.pkl
```

---

## ⚠️ Academic Honesty & Limitations

- **Confidence vs Decision Score:** For probabilistic models (Decision Tree, KNN, Logistic Regression, Naive Bayes), the highest class probability is reported as Model Confidence. For LinearSVC, the signed distance to margin is explicitly reported as a **Decision Score** rather than a pseudo-probability.
- **Dataset Imbalance:** `DOS_SYN_Hping` represents over 76% of traffic in RT-IoT2022. Macro F1 is emphasized over accuracy to evaluate minority attack sensitivity.
- **Record Similarity:** Testbed network traffic generated via automated attack scripts exhibits strong feature similarity across flows. Performance on random splits reflects these testbed conditions and should be evaluated with domain awareness.
