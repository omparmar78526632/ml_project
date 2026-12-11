import os
import sys
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from utils.model_loader import (
    MODEL_REGISTRY,
    load_feature_metadata,
    load_preprocessor_artifact,
    load_classifier_model,
)
from utils.preprocessing import (
    validate_input_data,
    preprocess_data,
    predict_with_model,
    predict_single_flow,
    calculate_evaluation_metrics,
)
from utils.analytics import (
    plot_threat_distribution,
    plot_threat_level_donut,
    plot_model_comparison_bar,
    plot_confusion_matrix_heatmap,
    plot_feature_importance_top20,
    plot_score_distribution,
)

print("=" * 70)
print("TESTING COMPLETE MULTI-MODEL SOC PIPELINE")
print("=" * 70)

# 1. Test Feature Metadata
print("\n--- 1. Testing Feature Metadata & Classes ---")
feature_info, class_names, meta_status = load_feature_metadata()
assert meta_status["success"], f"Failed to load metadata: {meta_status}"
assert meta_status["n_numeric"] == 80, f"Expected 80 numeric, got {meta_status['n_numeric']}"
assert meta_status["n_categorical"] == 2, f"Expected 2 categorical, got {meta_status['n_categorical']}"
assert meta_status["n_original"] == 82, f"Expected 82 original, got {meta_status['n_original']}"
assert meta_status["n_processed"] == 92, f"Expected 92 processed, got {meta_status['n_processed']}"
assert len(class_names) == 12, f"Expected 12 classes, got {len(class_names)}"
print("✓ Metadata verified: 80 numerical + 2 categorical = 82 input features, 92 processed, 12 classes.")

# 2. Test Preprocessor
print("\n--- 2. Testing Preprocessor Loading & Transformation ---")
preprocessor, prep_status = load_preprocessor_artifact()
assert prep_status["success"], f"Failed loading preprocessor: {prep_status}"

sample_path = os.path.join(BASE_DIR, "sample_data", "sample_iot_traffic_all_classes.csv")
sample_df = pd.read_csv(sample_path)
val_res = validate_input_data(sample_df, feature_info)
assert val_res["is_valid"], f"Validation failed: {val_res}"
assert val_res["has_ground_truth"], "Expected Attack_type in labeled sample"

X_proc, y_true, X_clean = preprocess_data(sample_df, feature_info, preprocessor)
assert X_proc.shape == (len(sample_df), 92), f"Expected shape ({len(sample_df)}, 92), got {X_proc.shape}"
print(f"✓ Transformed {len(sample_df)} sample rows from 82 original to exactly 92 processed features.")

# 3. Test All 5 Models
print("\n--- 3. Testing Real Predictions across all 5 Models ---")
all_model_names = ["Decision Tree", "KNN", "Logistic Regression", "SVM", "Naive Bayes"]

for m_name in all_model_names:
    model_obj, model_meta = load_classifier_model(m_name)
    assert model_meta["success"], f"Failed loading {m_name}: {model_meta}"
    
    # Run batch prediction
    res_summary, down_df = predict_with_model(model_obj, X_proc, sample_df, model_meta)
    assert len(res_summary) == len(sample_df), f"Prediction count mismatch for {m_name}"
    assert "Predicted Attack" in res_summary.columns
    assert "Threat Level" in res_summary.columns
    assert "Prediction Score" in res_summary.columns
    
    # Test evaluation metrics when Attack_type exists
    eval_metrics = calculate_evaluation_metrics(y_true, res_summary["Predicted Attack"], class_names)
    assert "accuracy" in eval_metrics
    assert eval_metrics["accuracy"] > 0.50, f"Unusually low accuracy for {m_name}: {eval_metrics['accuracy']}"
    
    print(f"✓ Model '{m_name}' predicted {len(res_summary)} flows | Batch Acc on Sample: {eval_metrics['accuracy']*100:.2f}% | Score Type: {model_meta['score_type']}")

# 4. Test Single Flow Prediction on All Models
print("\n--- 4. Testing Single Flow Inference ---")
single_path = os.path.join(BASE_DIR, "sample_data", "sample_single_flow.csv")
single_df = pd.read_csv(single_path).iloc[0].to_dict()

for m_name in all_model_names:
    model_obj, model_meta = load_classifier_model(m_name)
    single_res = predict_single_flow(single_df, feature_info, preprocessor, model_obj, model_meta)
    assert "prediction" in single_res
    assert single_res["threat_level"] in ["Critical", "High", "Medium"]
    assert len(single_res["top_3"]) > 0
    print(f"✓ Single Flow with '{m_name}': {single_res['prediction']} ({single_res['threat_level']}) | Score: {single_res['score_display']}")

# 5. Test Visualizations Generation
print("\n--- 5. Testing Visualizations & Analytics ---")
dt_obj, _ = load_classifier_model("Decision Tree")
fig1 = plot_threat_distribution(res_summary, "Decision Tree")
fig2 = plot_threat_level_donut(res_summary)
fig3 = plot_model_comparison_bar()
fig4 = plot_confusion_matrix_heatmap(eval_metrics["confusion_matrix"], class_names, "Decision Tree")
fig5 = plot_feature_importance_top20(dt_obj, feature_info)
fig6 = plot_score_distribution(res_summary, "Probability")
print("✓ All Plotly visualizations generated successfully.")

print("\n" + "=" * 70)
print("ALL VERIFICATION CHECKS PASSED WITH 100% SUCCESS!")
print("=" * 70)
