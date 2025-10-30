# ============================================================
# 🏏 Cricket Ball Outcome Prediction - MLflow Tracking Script
# ============================================================
import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np
import os
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, StandardScaler
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from imblearn.over_sampling import SMOTE

# ============================================================
# 1️⃣ Load dataset
# ============================================================
data = pd.read_csv("cricket_next_ball_prediction_dataset.csv")
print("✅ Dataset loaded successfully!")

# Drop unused columns
data.drop(columns=['match_no', 'runs_given', 'extras_given'], inplace=True)

# Split features and target
X = data.drop("ball_outcome", axis=1)
y = data["ball_outcome"]

# ============================================================
# 2️⃣ Encode categorical features
# ============================================================
label_encoder = LabelEncoder()
X["bowler_name"] = label_encoder.fit_transform(X["bowler_name"])

ordinal_encoder = OrdinalEncoder()
X[["pitch_condition", "ball_condition"]] = ordinal_encoder.fit_transform(
    X[["pitch_condition", "ball_condition"]]
)

target_encoder = LabelEncoder()
y = target_encoder.fit_transform(y)

# ============================================================
# 3️⃣ Balance the data using SMOTE
# ============================================================
sm = SMOTE(random_state=42)
X_res, y_res = sm.fit_resample(X, y)

# ============================================================
# 4️⃣ Train-test split and scaling
# ============================================================
X_train, X_test, y_train, y_test = train_test_split(
    X_res, y_res, test_size=0.25, random_state=42, stratify=y_res
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ============================================================
# 5️⃣ Define models
# ============================================================
models = {
    "XGBoost": XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=8,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="multi:softmax",
        num_class=len(np.unique(y_res)),
        random_state=42
    ),
    "RandomForest": RandomForestClassifier(
        n_estimators=400, max_depth=12, random_state=42
    ),
    "SVC": SVC(probability=True, kernel='rbf', C=2, gamma='scale', random_state=42)
}

# ============================================================
# 6️⃣ Configure MLflow tracking
# ============================================================
mlflow.set_tracking_uri("file:///tmp/mlruns")  # local storage path
mlflow.set_experiment("Cricket_Ball_Outcome_Prediction")

# ============================================================
# 7️⃣ Train, evaluate, and log each model
# ============================================================
results = []

for name, model in models.items():
    with mlflow.start_run(run_name=f"{name}_run"):
        print(f"\n🔹 Training {name}...")

        # Train
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        # Evaluate
        acc = round(accuracy_score(y_test, y_pred) * 100, 2)
        f1 = round(f1_score(y_test, y_pred, average="weighted") * 100, 2)
        print(f"{name} → Accuracy: {acc}% | F1: {f1}%")

        # Log parameters and metrics
        mlflow.log_param("model_type", name)
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_score", f1)

        # Save model as artifact
        os.makedirs("artifacts", exist_ok=True)
        model_path = f"artifacts/{name}_cricket_model.pkl"
        with open(model_path, "wb") as f:
            pickle.dump(model, f)
        mlflow.log_artifact(model_path, artifact_path="models")

        # Log model in MLflow registry format
        mlflow.sklearn.log_model(model, artifact_path=f"{name}_mlflow_model")

        results.append((name, acc, f1))

# ============================================================
# 8️⃣ Stacking ensemble model
# ============================================================
estimators = [
    ('xgb', models['XGBoost']),
    ('rf', models['RandomForest']),
    ('svc', models['SVC'])
]
stack_model = StackingClassifier(
    estimators=estimators,
    final_estimator=LogisticRegression(max_iter=1000),
    n_jobs=-1
)

with mlflow.start_run(run_name="Stacking_Ensemble"):
    print("\n🔹 Training Stacking Ensemble Model...")
    stack_model.fit(X_train, y_train)
    y_pred_stack = stack_model.predict(X_test)

    acc_stack = round(accuracy_score(y_test, y_pred_stack) * 100, 2)
    f1_stack = round(f1_score(y_test, y_pred_stack, average="weighted") * 100, 2)
    print(f"Stacking Model → Accuracy: {acc_stack}% | F1: {f1_stack}%")

    mlflow.log_param("model_type", "StackingClassifier")
    mlflow.log_metric("accuracy", acc_stack)
    mlflow.log_metric("f1_score", f1_stack)

    # Log model
    mlflow.sklearn.log_model(stack_model, artifact_path="Stacking_Model")

    # Save final pkl for Flask app
    model_package = {
        "model": stack_model,
        "scaler": scaler,
        "label_encoder": label_encoder,
        "ordinal_encoder": ordinal_encoder,
        "target_encoder": target_encoder
    }
    with open("cricket_model.pkl", "wb") as f:
        pickle.dump(model_package, f)

    mlflow.log_artifact("cricket_model.pkl")

print("\n✅ MLflow logging completed successfully!")
print("📊 All models and metrics are tracked in MLflow UI.")
