from flask import Flask, render_template, request
import numpy as np
import os
import pickle

# === Configuration ===
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'payments.pkl')

# === Load trained model ===
with open(MODEL_PATH, 'rb') as f:
    model = pickle.load(f)

# === Initialize Flask app ===
app = Flask(__name__)

# === Routes ===

@app.route("/")
@app.route("/home")
def home():
    return render_template("home.html")


@app.route("/predict")
def predict_form():
    return render_template("predict.html")


@app.route("/about")
def about_page():
    return render_template("about.html")


# === Prediction Logic ===
@app.route("/pred", methods=["POST", "GET"])
def predict():
    try:
        # --- Read form inputs in correct feature order ---
        input_data = [[
            float(request.form['step']),
            float(request.form['type']),
            float(request.form['amount']),
            float(request.form['oldbalanceOrg']),
            float(request.form['newbalanceOrig']),
            float(request.form['oldbalanceDest']),
            float(request.form['newbalanceDest'])
        ]]

        x = np.array(input_data)

        # --- Get fraud probability ---
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(x)[0][1] * 100  # probability of fraud
        else:
            # For models without predict_proba (e.g., LinearSVC)
            score = model.decision_function(x)[0]
            proba = (1 / (1 + np.exp(-score))) * 100  # sigmoid conversion

        # --- Threshold-based classification ---
        if proba >= 60:  # You can tune this threshold (60–70 recommended)
            result_text = f"🚨 Fraudulent Transaction Detected! (Fraud Probability: {proba:.2f}%)"
        else:
            result_text = f"✅ Transaction Appears Legitimate. (Fraud Probability: {proba:.2f}%)"

        # --- Render result page ---
        return render_template("submit.html", prediction_text=result_text)

    except Exception as e:
        return f"Error: {str(e)}"


# === Run the Flask App ===
if __name__ == "__main__":
    app.run(debug=True)
