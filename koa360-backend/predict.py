import sys
import json
import joblib
import pandas as pd
import numpy as np
import os
import shap

# =========================
# LOAD MODEL
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_gb_model.pkl")

model = joblib.load(MODEL_PATH)

# =========================
# INPUT
# =========================
input_data = json.loads(sys.stdin.read())
features = input_data["features"]

# =========================
# FEATURE LIST (MATCH TRAINING EXACTLY)
# =========================
FEATURE_COLUMNS = [
    "age", "gender", "height", "weight", "occupation",
    "living_environment", "knee_pain", "knee_pain_in_past_week",
    "stifness_after_resting", "knee_injuries", "swelling",
    "difficulty_in_performing", "family_history", "obesity",
    "diabetes", "hypertension", "vitaminD_deficiency",
    "rheumatoid_arthritis", "fbs", "wbc", "platelets",
    "cs", "cholesterol", "crp", "esr", "rf", "fbc"
]

# =========================
# CREATE DATAFRAME
# =========================
X = pd.DataFrame([[
    features.get(col, 0) for col in FEATURE_COLUMNS
]], columns=FEATURE_COLUMNS)

# =========================
# BMI FEATURE (IMPORTANT — FROM NOTEBOOK)
# =========================
X["BMI"] = X["weight"] / ((X["height"] / 100) ** 2)

# =========================
# ONE-HOT ENCODING (MATCH NOTEBOOK)
# =========================
# physical_activity_level was encoded in training
if "physical_activity_level" in features:
    pal = features["physical_activity_level"].lower()

    X["physical_activity_level_low"] = 1 if pal == "low" else 0
    X["physical_activity_level_moderate"] = 1 if pal == "moderate" else 0
else:
    X["physical_activity_level_low"] = 0
    X["physical_activity_level_moderate"] = 0

# =========================
# FINAL FEATURE ORDER (VERY IMPORTANT)
# =========================
final_columns = [
    "age", "gender", "height", "weight", "occupation",
    "living_environment", "knee_pain", "knee_pain_in_past_week",
    "stifness_after_resting", "knee_injuries", "swelling",
    "difficulty_in_performing", "family_history", "obesity",
    "diabetes", "hypertension", "vitaminD_deficiency",
    "rheumatoid_arthritis", "fbs", "wbc", "platelets",
    "cs", "cholesterol", "crp", "esr", "rf", "fbc",
    "physical_activity_level_low",
    "physical_activity_level_moderate",
    "BMI"
]

X = X.reindex(columns=final_columns, fill_value=0)

# =========================
# PREDICTION
# =========================
prediction = model.predict(X)[0]
probability = model.predict_proba(X)[0]
confidence = float(np.max(probability))

# =========================
# SHAP EXPLANATION (ROBUST FIX)
# =========================
top_5_explanations = []

try:
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    # Handle binary classification safely
    if isinstance(shap_values, list):
        values = shap_values[1][0] if len(shap_values) > 1 else shap_values[0][0]
    else:
        values = shap_values[0]

    explanations = []
    for i, col in enumerate(final_columns):
        explanations.append({
            "feature": col,
            "value": float(values[i])
        })

    explanations.sort(key=lambda x: abs(x["value"]), reverse=True)
    top_5_explanations = explanations[:5]

except Exception as e:
    top_5_explanations = [{"error": str(e)}]

# =========================
# OUTPUT
# =========================
print(json.dumps({
    "model": "GradientBoosting (best_gb_model.pkl)",
    "prediction": int(prediction),
    "label": "KOA" if prediction == 1 else "Non-KOA",
    "confidence": confidence,
    "probability": {
        "non_koa": float(probability[0]),
        "koa": float(probability[1])
    },
    "explanations": top_5_explanations
}))