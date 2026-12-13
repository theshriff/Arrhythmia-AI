
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# Load dataset
data = pd.read_excel("arrhythmia.xlsx")

# Separate features and target
X = data.drop(columns=["arrhythmia", "patient_id"])
y = data["arrhythmia"]

# Split before feature selection to avoid data leakage
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

# Initial model for feature importance
selector_model = DecisionTreeClassifier(random_state=42)
selector_model.fit(X_train, y_train)

# Select top 5 features
importance = pd.Series(
    selector_model.feature_importances_,
    index=X_train.columns
).sort_values(ascending=False)

top_features = importance.head(5).index.tolist()

print("\nTOP 5 IMPORTANT FEATURES")
print("========================")
for feature in top_features:
    print(f"{feature}: {importance[feature]:.4f}")

# Train final model using only top 5 features
final_model = DecisionTreeClassifier(random_state=42)
final_model.fit(X_train[top_features], y_train)

# Evaluate
predictions = final_model.predict(X_test[top_features])

print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, predictions))

accuracy = accuracy_score(y_test, predictions)
print(f"\nAccuracy: {accuracy * 100:.2f}%")

# Save model and selected features
os.makedirs("models", exist_ok=True)

joblib.dump(final_model, "models/arrhythmia_model.pkl")
joblib.dump(top_features, "models/top_features.pkl")

print("\nModel and top 5 features saved successfully!")
