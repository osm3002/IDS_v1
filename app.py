from flask import Flask, request, jsonify
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

print("Loading trained model...")
model = joblib.load("ids_model.pkl")

# Load dataset once to get feature order
data = pd.read_csv("Friday-WorkingHours-Afternoon-DDos.csv")
data.columns = data.columns.str.strip()
data = data.drop("Label", axis=1)

feature_names = data.columns.tolist()

@app.route("/")
def home():
    return "AI Intrusion Detection System is Running 🚀"

@app.route("/predict", methods=["POST"])
def predict():
    try:
        input_data = request.json

        # Ensure correct order of features
        features = [input_data[feature] for feature in feature_names]

        features_array = np.array(features).reshape(1, -1)

        prediction = model.predict(features_array)

        result = "ATTACK 🚨" if prediction[0] == 1 else "NORMAL ✅"

        return jsonify({
            "prediction": result
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        })

if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=5000)
