from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import re
import pickle
import os

from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

app = Flask(__name__)

# ==============================
# CONFIG
# ==============================

DATASET_2 = "symptom_based_medicine_recommendation_dataset.csv"
SEVERITY_DATASET = "Symptom-severity.csv"

MODEL_PATH = "model.pkl"
MLB_PATH = "mlb.pkl"
MED_PATH = "medicine.pkl"
MAP_PATH = "disease_map.pkl"

VALID_DISEASES = [
    "influenza", "common cold", "migraine", "malaria",
    "pneumonia", "diabetes", "hypertension",
    "asthma", "food poisoning", "allergy"
]

# ==============================
# CLEAN TEXT
# ==============================

def clean_text(text):
    return str(text).strip().lower().replace("_", " ")

# ==============================
# LOAD DATA
# ==============================

def load_data():
    X_data = []
    y_data = []
    medicine_map = {}

    # Load severity
    severity_df = pd.read_csv(SEVERITY_DATASET)
    severity_df.columns = [clean_text(col) for col in severity_df.columns]
    severity_map = dict(zip(severity_df['symptom'], severity_df['weight']))

    # Dataset 2
    df2 = pd.read_csv(DATASET_2)
    df2.columns = [clean_text(col) for col in df2.columns]

    symptom_cols = [col for col in df2.columns if "symptom" in col]

    for _, row in df2.iterrows():
        symptoms = [clean_text(row[col]) for col in symptom_cols if str(row[col]) != "nan"]
        disease = clean_text(row["disease"])

        if "allergy" in disease:
            disease = "allergy"
        if "gastroenteritis" in disease:
            disease = "food poisoning"

        if disease in VALID_DISEASES:
            X_data.append(symptoms)
            y_data.append(disease)

            if "medicine" in df2.columns:
                medicine_map[disease] = row["medicine"]

    return X_data, y_data, medicine_map, severity_map

# ==============================
# TRAIN MODEL
# ==============================

def train_model():
    print("🔄 Training final model...")

    X_data, y_data, medicine_map, severity_map = load_data()

    mlb = MultiLabelBinarizer()
    X = mlb.fit_transform(X_data).astype(np.int8)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_data, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    print("✅ Accuracy:", model.score(X_test, y_test))

    # Disease map
    disease_map = {}
    for symptoms, disease in zip(X_data, y_data):
        disease_map.setdefault(disease, set()).update(symptoms)

    # Save
    pickle.dump(model, open(MODEL_PATH, "wb"))
    pickle.dump(mlb, open(MLB_PATH, "wb"))
    pickle.dump(medicine_map, open(MED_PATH, "wb"))
    pickle.dump(disease_map, open(MAP_PATH, "wb"))
    pickle.dump(severity_map, open("severity.pkl", "wb"))

    return model, mlb, medicine_map, disease_map, severity_map

# ==============================
# LOAD OR TRAIN
# ==============================

if all(os.path.exists(p) for p in [MODEL_PATH, MLB_PATH, MED_PATH, MAP_PATH, "severity.pkl"]):
    model = pickle.load(open(MODEL_PATH, "rb"))
    mlb = pickle.load(open(MLB_PATH, "rb"))
    medicine_map = pickle.load(open(MED_PATH, "rb"))
    disease_map = pickle.load(open(MAP_PATH, "rb"))
    severity_map = pickle.load(open("severity.pkl", "rb"))
else:
    model, mlb, medicine_map, disease_map, severity_map = train_model()

# ==============================
# PREDICTION (FINAL FIXED)
# ==============================

def predict(symptoms_text):
    symptoms = [clean_text(s) for s in re.split(r'[,;\n]+', symptoms_text)]

    known = set(mlb.classes_)
    symptoms = [s for s in symptoms if s in known]

    if not symptoms:
        return [{"disease": "Invalid symptoms", "probability": 0}]

    X_input = mlb.transform([symptoms])
    probs = model.predict_proba(X_input)[0]

    results = []

    for i in np.argsort(probs)[::-1]:
        disease = model.classes_[i]
        prob = float(probs[i])

        disease_symptoms = disease_map.get(disease, set())
        matched_symptoms = set(symptoms) & disease_symptoms
        match_score = sum(severity_map.get(s, 1) for s in matched_symptoms)

        total_input_severity = sum(severity_map.get(s, 1) for s in symptoms)
        match_ratio = match_score / total_input_severity if total_input_severity > 0 else 0

        # 🔥 FINAL STRICT FILTER (fix migraine + noise)
        if match_score < 2 or match_ratio < 0.1:
            continue

        # Balanced score
        final_score = (prob * 0.7) + (match_ratio * 0.3)

        results.append({
            "disease": disease.title(),
            "probability": round(final_score, 3),
            "medicine": medicine_map.get(disease, "Consult doctor")
        })

    results = sorted(results, key=lambda x: x["probability"], reverse=True)

    return results[:3] if results else [{"disease": "Uncertain", "probability": 0}]

# ==============================
# ROUTE
# ==============================

@app.route("/", methods=["GET", "POST"])
def home():
    results = None
    symptoms = ""

    if request.method == "POST":
        symptoms = request.form.get("symptoms")
        results = predict(symptoms)

    return render_template("index.html", results=results, symptoms=symptoms)

# ==============================
# RUN
# ==============================

if __name__ == "__main__":
    app.run(debug=True)