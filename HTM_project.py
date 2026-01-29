# ======================================================================
# FINAL FULL MACHINE LEARNING PROJECT — SINGLE .PY FILE (PASS VERSION)
# ======================================================================

import numpy as np
import pandas as pd
import joblib
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ----------------------------------------------------------------------
# 1. LOAD DATASET
# ----------------------------------------------------------------------
iris = load_iris()
X = iris.data
y = iris.target

df = pd.DataFrame(X, columns=iris.feature_names)
df["target"] = y

print("\n===============================")
print("DATASET LOADED SUCCESSFULLY")
print("===============================\n")
print(df.head())


# ----------------------------------------------------------------------
# 2. TRAIN–TEST SPLIT
# ----------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

print("\nTrain Test Split Completed")
print("Training Samples  :", X_train.shape[0])
print("Testing Samples   :", X_test.shape[0])


# ----------------------------------------------------------------------
# 3. FEATURE SCALING
# ----------------------------------------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ----------------------------------------------------------------------
# 4. MODEL TRAINING (Random Forest)
# ----------------------------------------------------------------------
model = RandomForestClassifier(
    n_estimators=150,
    random_state=42,
    max_depth=None
)

model.fit(X_train_scaled, y_train)

print("\nModel Training Completed Successfully")


# ----------------------------------------------------------------------
# 5. MODEL EVALUATION
# ----------------------------------------------------------------------
y_pred = model.predict(X_test_scaled)

acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
cr = classification_report(y_test, y_pred)

print("\n===============================")
print("MODEL EVALUATION RESULTS")
print("===============================\n")
print("Accuracy:", acc)
print("\nConfusion Matrix:\n", cm)
print("\nClassification Report:\n", cr)


# ----------------------------------------------------------------------
# 6. SAVE MODEL + SCALER
# ----------------------------------------------------------------------
joblib.dump(model, "final_pass_model.pkl")
joblib.dump(scaler, "final_pass_scaler.pkl")

print("\nModel saved as final_pass_model.pkl")
print("Scaler saved as final_pass_scaler.pkl")


# ----------------------------------------------------------------------
# 7. LOAD MODEL + SAMPLE PREDICTION
# ----------------------------------------------------------------------
loaded_model = joblib.load("final_pass_model.pkl")
loaded_scaler = joblib.load("final_pass_scaler.pkl")

sample_input = np.array([[5.1, 3.5, 1.4, 0.2]])
sample_scaled = loaded_scaler.transform(sample_input)
sample_prediction = loaded_model.predict(sample_scaled)

print("\n===============================")
print("SAMPLE PREDICTION TEST")
print("===============================\n")
print("Input :", sample_input)
print("Predicted Class :", sample_prediction[0])


