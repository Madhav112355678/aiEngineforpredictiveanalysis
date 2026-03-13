"""
train_model.py — Train RandomForest on rejections.csv, save model.pkl + model.onnx
Run:  python train_model.py
"""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

# ── 1. Load data ──────────────────────────────────────────────
df = pd.read_csv("rejections.csv")

# Drop non-numeric / non-feature columns
df_encoded = pd.get_dummies(df, columns=["scheme"])
df_encoded = df_encoded.drop(columns=["rejection_reason"], errors="ignore")

X = df_encoded.drop("rejected", axis=1)
y = df_encoded["rejected"]

# ── 2. Train / test split ────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ── 3. Train model ───────────────────────────────────────────
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Accuracy: {acc:.2%}")

# ── 4. Save as .pkl ──────────────────────────────────────────
joblib.dump(model, "model.pkl")
print("Saved model.pkl")

# ── 5. Export as .onnx ────────────────────────────────────────
try:
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

    initial_type = [("float_input", FloatTensorType([None, X.shape[1]]))]
    onnx_model = convert_sklearn(model, initial_types=initial_type)

    with open("model.onnx", "wb") as f:
        f.write(onnx_model.SerializeToString())
    print("Saved model.onnx")
except ImportError:
    print("skl2onnx not installed — skipping ONNX export")

# ── 6. Save feature names for inference ──────────────────────
feature_names = list(X.columns)
print(f"\nFeature columns ({len(feature_names)}):")
print(feature_names)
