import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib

print("Loading dataset...")

# Load dataset
data = pd.read_csv("Friday-WorkingHours-Afternoon-DDos.csv")

# Remove spaces from column names
data.columns = data.columns.str.strip()

print("Dataset shape before cleaning:", data.shape)

# Replace infinity values with NaN
data.replace([np.inf, -np.inf], np.nan, inplace=True)

# Drop rows with missing values
data.dropna(inplace=True)

print("Dataset shape after cleaning:", data.shape)

# Convert Label to binary
# BENIGN = 0, ATTACK = 1
data['Label'] = data['Label'].apply(lambda x: 0 if x == "BENIGN" else 1)

# Optional: reduce size for faster training
data = data.sample(100000, random_state=42)

# Separate features and target
X = data.drop("Label", axis=1)
y = data["Label"]

print("Splitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training model...")

model = RandomForestClassifier(
    n_estimators=50,
    max_depth=10,
    n_jobs=-1,
    random_state=42
)

model.fit(X_train, y_train)

print("Evaluating model...")

predictions = model.predict(X_test)

print("\nClassification Report:\n")
print(classification_report(y_test, predictions))

print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, predictions))

# Save model
joblib.dump(model, "ids_model.pkl")

print("\nModel saved as ids_model.pkl")
