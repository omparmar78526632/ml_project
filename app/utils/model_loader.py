"""
Model Loader Utility for CyberGuard AI IoT Intrusion Detection Dashboard.
Loads pre-trained dashboard models: Decision Tree, KNN, Logistic Regression, SVM, and Naive Bayes,
along with ColumnTransformer preprocessor and feature schema artifacts.
Also provides a separate loader for the production deployment Decision Tree (80 numerical features).
Uses st.cache_resource to prevent redundant disk I/O and prevent re-training.
"""

import os
import sys
import warnings
import joblib
import pandas as pd
import streamlit as st
from typing import Dict, Tuple, Any, List

# Suppress sklearn unpickling warnings and joblib loky cpu warnings
warnings.filterwarnings("ignore")
os.environ["LOKY_MAX_CPU_COUNT"] = "4"

# Primary artifact directories
DEFAULT_MODELS_DIR = r"d:\ml_lab\ml_project\notebooks\dashboard_models"
DEFAULT_PRODUCTION_DIR = r"d:\ml_lab\ml_project\notebooks\deployment_model"

# Available Benchmark Models Registry
MODEL_REGISTRY = {
    "Decision Tree": {
        "filename": "decision_tree.pkl",
        "description": "Unbalanced CART Decision Tree (Gini Impurity, Max Depth Unrestricted)",
        "supports_proba": True,
        "score_type": "Probability",
        "val_accuracy": 0.9975,
        "val_weighted_f1": 0.9975,
        "val_macro_f1": 0.9694,
        "is_best": True,
    },
    "KNN": {
        "filename": "knn.pkl",
        "description": "K-Nearest Neighbors Classifier (k=3, Euclidean Distance)",
        "supports_proba": True,
        "score_type": "Probability",
        "val_accuracy": 0.9968,
        "val_weighted_f1": 0.9968,
        "val_macro_f1": 0.9590,
        "is_best": False,
    },
    "Logistic Regression": {
        "filename": "logistic_regression.pkl",
        "description": "Multinomial Logistic Regression (L2 Penalty, Softmax Classification)",
        "supports_proba": True,
        "score_type": "Probability",
        "val_accuracy": 0.9873,
        "val_weighted_f1": 0.9887,
        "val_macro_f1": 0.8119,
        "is_best": False,
    },
    "SVM": {
        "filename": "svm.pkl",
        "description": "Linear Support Vector Classifier (LinearSVC, One-vs-Rest Margin)",
        "supports_proba": False,
        "score_type": "Decision Score",
        "val_accuracy": 0.9868,
        "val_weighted_f1": 0.9874,
        "val_macro_f1": 0.8345,
        "is_best": False,
    },
    "Naive Bayes": {
        "filename": "naive_bayes.pkl",
        "description": "Gaussian Naive Bayes (Independent Feature Density Assumption)",
        "supports_proba": True,
        "score_type": "Probability",
        "val_accuracy": 0.9011,
        "val_weighted_f1": 0.9100,
        "val_macro_f1": 0.5886,
        "is_best": False,
    },
}


def resolve_dashboard_models_dir(custom_path: str = None) -> str:
    """Resolve directory containing dashboard benchmark models."""
    candidates = []
    if custom_path:
        candidates.append(custom_path)
    if os.environ.get("DASHBOARD_MODELS_DIR"):
        candidates.append(os.environ.get("DASHBOARD_MODELS_DIR"))
    candidates.append(DEFAULT_MODELS_DIR)

    current_dir = os.path.dirname(os.path.abspath(__file__))
    candidates.append(os.path.join(current_dir, "..", "dashboard_models"))
    candidates.append(os.path.join(current_dir, "..", "..", "notebooks", "dashboard_models"))
    candidates.append(os.path.join(os.getcwd(), "dashboard_models"))
    candidates.append(os.path.join(os.getcwd(), "notebooks", "dashboard_models"))

    for p in candidates:
        if p and os.path.exists(p):
            req = ["preprocessor.pkl", "feature_info.pkl", "class_names.pkl", "decision_tree.pkl"]
            if all(os.path.exists(os.path.join(p, f)) for f in req):
                return os.path.abspath(p)

    return os.path.abspath(DEFAULT_MODELS_DIR)


def resolve_production_models_dir(custom_path: str = None) -> str:
    """Resolve directory containing production deployment model artifacts."""
    candidates = []
    if custom_path:
        candidates.append(custom_path)
    if os.environ.get("PRODUCTION_MODELS_DIR"):
        candidates.append(os.environ.get("PRODUCTION_MODELS_DIR"))
    candidates.append(DEFAULT_PRODUCTION_DIR)

    current_dir = os.path.dirname(os.path.abspath(__file__))
    candidates.append(os.path.join(current_dir, "..", "deployment_model"))
    candidates.append(os.path.join(current_dir, "..", "..", "notebooks", "deployment_model"))
    candidates.append(os.path.join(os.getcwd(), "deployment_model"))
    candidates.append(os.path.join(os.getcwd(), "notebooks", "deployment_model"))

    for p in candidates:
        if p and os.path.exists(p):
            req = ["decision_tree_model.pkl", "scaler.pkl", "feature_names.pkl"]
            if all(os.path.exists(os.path.join(p, f)) for f in req):
                return os.path.abspath(p)

    return os.path.abspath(DEFAULT_PRODUCTION_DIR)


@st.cache_resource(show_spinner=False)
def load_feature_metadata(model_dir: str = None) -> Tuple[Dict[str, Any], List[str], Dict[str, Any]]:
    """Load feature_info and class_names metadata for the benchmark suite."""
    resolved_dir = resolve_dashboard_models_dir(model_dir)
    fi_path = os.path.join(resolved_dir, "feature_info.pkl")
    cn_path = os.path.join(resolved_dir, "class_names.pkl")

    if not os.path.exists(fi_path) or not os.path.exists(cn_path):
        return {}, [], {
            "success": False,
            "error": f"Metadata files missing in {resolved_dir}.",
            "dir": resolved_dir,
        }

    try:
        feature_info = joblib.load(fi_path)
        class_names = joblib.load(cn_path)
        if isinstance(class_names, (list, tuple)):
            class_names = list(class_names)
        else:
            class_names = list(class_names.tolist())

        status = {
            "success": True,
            "dir": resolved_dir,
            "n_numeric": len(feature_info.get("numeric_features", [])),
            "n_categorical": len(feature_info.get("categorical_features", [])),
            "n_original": len(feature_info.get("original_features", [])),
            "n_processed": len(feature_info.get("processed_features", [])),
            "n_classes": len(class_names),
            "error": None,
        }
        return feature_info, class_names, status
    except Exception as e:
        return {}, [], {"success": False, "error": str(e), "dir": resolved_dir}


@st.cache_resource(show_spinner=False)
def load_preprocessor_artifact(model_dir: str = None) -> Tuple[Any, Dict[str, Any]]:
    """Load saved ColumnTransformer preprocessor.pkl for benchmark suite."""
    resolved_dir = resolve_dashboard_models_dir(model_dir)
    prep_path = os.path.join(resolved_dir, "preprocessor.pkl")

    if not os.path.exists(prep_path):
        return None, {"success": False, "error": f"preprocessor.pkl not found in {resolved_dir}"}

    try:
        preprocessor = joblib.load(prep_path)
        return preprocessor, {"success": True, "error": None}
    except Exception as e:
        return None, {"success": False, "error": str(e)}


@st.cache_resource(show_spinner=False)
def load_classifier_model(model_name: str, model_dir: str = None) -> Tuple[Any, Dict[str, Any]]:
    """Load a specific machine learning benchmark model by name from the registry."""
    if model_name not in MODEL_REGISTRY:
        return None, {"success": False, "error": f"Unknown model name '{model_name}'"}

    resolved_dir = resolve_dashboard_models_dir(model_dir)
    fname = MODEL_REGISTRY[model_name]["filename"]
    model_path = os.path.join(resolved_dir, fname)

    if not os.path.exists(model_path):
        return None, {"success": False, "error": f"Model artifact '{fname}' not found in {resolved_dir}"}

    try:
        model = joblib.load(model_path)
        meta = MODEL_REGISTRY[model_name].copy()
        meta["success"] = True
        meta["model_type"] = type(model).__name__
        return model, meta
    except Exception as e:
        return None, {"success": False, "error": str(e)}


@st.cache_resource(show_spinner=False)
def load_production_pipeline(model_dir: str = None) -> Tuple[Any, Any, List[str], Dict[str, Any]]:
    """
    Load the dedicated production deployment model (decision_tree_model.pkl, scaler.pkl, feature_names.pkl).
    This model uses strictly the 80 numerical features without categorical proto/service.
    """
    resolved_dir = resolve_production_models_dir(model_dir)
    m_path = os.path.join(resolved_dir, "decision_tree_model.pkl")
    s_path = os.path.join(resolved_dir, "scaler.pkl")
    f_path = os.path.join(resolved_dir, "feature_names.pkl")

    missing = [f for p, f in [(m_path, "decision_tree_model.pkl"), (s_path, "scaler.pkl"), (f_path, "feature_names.pkl")] if not os.path.exists(p)]
    if missing:
        return None, None, [], {
            "success": False,
            "error": f"Production artifacts missing in {resolved_dir}: {', '.join(missing)}",
            "dir": resolved_dir,
        }

    try:
        prod_model = joblib.load(m_path)
        prod_scaler = joblib.load(s_path)
        prod_features = list(joblib.load(f_path))

        status = {
            "success": True,
            "dir": resolved_dir,
            "n_features": len(prod_features),
            "n_classes": len(prod_model.classes_) if hasattr(prod_model, "classes_") else 12,
            "classes": list(prod_model.classes_) if hasattr(prod_model, "classes_") else [],
            "test_accuracy": 0.998191,
            "test_weighted_f1": 0.998188,
            "test_macro_f1": 0.982075,
            "error": None,
        }
        return prod_model, prod_scaler, prod_features, status
    except Exception as e:
        return None, None, [], {"success": False, "error": str(e), "dir": resolved_dir}
