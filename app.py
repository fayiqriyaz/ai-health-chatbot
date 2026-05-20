from flask import Flask, abort, flash, g, redirect, render_template, request, session, url_for
import pandas as pd
import numpy as np
import re
import pickle
import os
import secrets
import sqlite3
from functools import wraps
from flask import Flask, abort, flash, g, redirect, jsonify, render_template, request, session, url_for
# ...existing code...
try:
    import google.generativeai as genai
except ImportError:
    genai = None
from werkzeug.security import check_password_hash, generate_password_hash

from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier

app = Flask(__name__)
app.config.update(
    SECRET_KEY=os.environ.get("SECRET_KEY", secrets.token_hex(32)),
    DATABASE=os.environ.get("DATABASE_PATH", os.path.join(app.instance_path, "users.db")),
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("SESSION_COOKIE_SECURE", "false").lower() == "true",
)

# ==============================
# CONFIG
# ==============================

DATASET_2 = "symptom_based_medicine_recommendation_dataset.csv"
SEVERITY_DATASET = "Symptom-severity.csv"

MODEL_PATH = "model.pkl"
MLB_PATH = "mlb.pkl"
MED_PATH = "medicine.pkl"
MAP_PATH = "disease_map.pkl"
ADDITIONAL_MODELS_PATH = "additional_models.pkl"
FOCUSED_MODELS_PATH = "focused_disease_models.pkl"

VALID_DISEASES = [
    "influenza", "common cold", "migraine", "malaria",
    "pneumonia", "diabetes", "hypertension",
    "asthma", "food poisoning", "allergy"
]

# ==============================
# AUTH / DATABASE
# ==============================

def get_db():
    if "db" not in g:
        os.makedirs(app.instance_path, exist_ok=True)
        g.db = sqlite3.connect(app.config["DATABASE"])
        g.db.row_factory = sqlite3.Row
    return g.db


def init_db():
    with app.app_context():
        db = get_db()
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        db.commit()


@app.teardown_appcontext
def close_db(error=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


@app.before_request
def load_logged_in_user():
    user_id = session.get("user_id")
    g.user = None

    if user_id is not None:
        g.user = get_db().execute(
            "SELECT id, name, email, created_at FROM users WHERE id = ?", (user_id,)
        ).fetchone()


@app.after_request
def add_security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    return response


def login_required(view):
    @wraps(view)
    def wrapped_view(*args, **kwargs):
        if g.user is None:
            flash("Please sign in to continue.", "info")
            return redirect(url_for("login"))
        return view(*args, **kwargs)

    return wrapped_view


def csrf_token():
    token = session.get("_csrf_token")
    if not token:
        token = secrets.token_urlsafe(32)
        session["_csrf_token"] = token
    return token


@app.context_processor
def inject_csrf_token():
    return {"csrf_token": csrf_token}




# ==============================
# CLEAN TEXT
# ==============================

def clean_text(text):
    return str(text).strip().lower().replace("_", " ")

# ==============================
# LOAD DATA
# ==============================

def resolve_data_path(filename):
    candidates = [
        filename,
        os.path.join("datasets", filename),
        os.path.join(app.root_path, filename),
        os.path.join(app.root_path, "datasets", filename),
    ]

    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate

    return filename

def load_data():
    X_data = []
    y_data = []
    medicine_map = {}

    # Load severity
    severity_df = pd.read_csv(resolve_data_path(SEVERITY_DATASET))
    severity_df.columns = [clean_text(col) for col in severity_df.columns]
    severity_map = dict(zip(severity_df['symptom'], severity_df['weight']))

    # Dataset 2
    df2 = pd.read_csv(resolve_data_path(DATASET_2))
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


def load_full_symptom_data():
    df = pd.read_csv(resolve_data_path(DATASET_2))
    df.columns = [clean_text(col) for col in df.columns]
    symptom_cols = [col for col in df.columns if "symptom" in col]

    symptoms = []
    diseases = []

    for _, row in df.iterrows():
        symptoms.append([clean_text(row[col]) for col in symptom_cols if str(row[col]) != "nan"])
        diseases.append(clean_text(row["disease"]))

    return symptoms, diseases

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
# ADDITIONAL ANALYZER MODELS
# ==============================

def build_additional_model_configs():
    return {
        "decision_tree": {
            "label": "Decision Tree",
            "model": DecisionTreeClassifier(
                max_depth=18,
                random_state=42,
            ),
        },
        "logistic_regression": {
            "label": "Logistic Regression",
            "model": LogisticRegression(
                max_iter=1000,
                random_state=42,
                solver="lbfgs",
            ),
        },
        "naive_bayes": {
            "label": "Naive Bayes",
            "model": MultinomialNB(alpha=0.4),
        },
    }


def train_additional_models():
    X_data, y_data, _, _ = load_data()
    X = mlb.transform(X_data)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_data, test_size=0.2, random_state=42
    )

    trained_models = {}
    for key, config in build_additional_model_configs().items():
        estimator = config["model"]
        estimator.fit(X_train, y_train)
        trained_models[key] = {
            "label": config["label"],
            "model": estimator,
            "accuracy": round(float(estimator.score(X_test, y_test)), 3),
        }

    pickle.dump(trained_models, open(ADDITIONAL_MODELS_PATH, "wb"))
    return trained_models


def load_additional_models():
    if os.path.exists(ADDITIONAL_MODELS_PATH):
        try:
            cached_models = pickle.load(open(ADDITIONAL_MODELS_PATH, "rb"))
            if "decision_tree" in cached_models and "extra_trees" not in cached_models:
                return cached_models
        except (pickle.UnpicklingError, EOFError, AttributeError, ImportError):
            pass

    try:
        return train_additional_models()
    except Exception as error:
        print("Additional model training skipped:", error)
        return {}


additional_models = load_additional_models()


# ==============================
# FOCUSED DISEASE SCREENS
# ==============================

HEART_ATTACK_RISK_SYMPTOMS = {
    "chest pain",
    "chest tightness",
    "shortness of breath",
    "difficulty breathing",
    "sweating",
    "dizziness",
    "palpitations",
    "nausea",
    "fatigue",
}


def train_focused_models():
    symptom_rows, diseases = load_full_symptom_data()
    focused_mlb = MultiLabelBinarizer()
    X = focused_mlb.fit_transform(symptom_rows).astype(np.int8)

    labels = {
        "diabetes": np.array([disease == "diabetes" for disease in diseases]),
        "heart_attack": np.array([
            len(set(symptoms) & HEART_ATTACK_RISK_SYMPTOMS) >= 3
            for symptoms in symptom_rows
        ]),
    }

    configs = {
        "diabetes": {
            "label": "Diabetes Screen",
            "status": "Dataset labeled",
            "positive": "Diabetes indicators detected",
            "negative": "Low diabetes signal",
            "model": RandomForestClassifier(
                n_estimators=160,
                max_depth=18,
                random_state=42,
                class_weight="balanced",
                n_jobs=-1,
            ),
        },
        "heart_attack": {
            "label": "Heart Attack Risk Screen",
            "status": "Symptom proxy",
            "positive": "Urgent cardiac risk signal",
            "negative": "Low cardiac symptom signal",
            "model": ExtraTreesClassifier(
                n_estimators=160,
                max_depth=14,
                random_state=42,
                class_weight="balanced",
                n_jobs=-1,
            ),
        },
    }

    trained = {"mlb": focused_mlb, "models": {}}
    for key, config in configs.items():
        y = labels[key]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        estimator = config["model"]
        estimator.fit(X_train, y_train)
        trained["models"][key] = {
            "label": config["label"],
            "status": config["status"],
            "positive": config["positive"],
            "negative": config["negative"],
            "model": estimator,
            "accuracy": round(float(estimator.score(X_test, y_test)), 3),
        }

    pickle.dump(trained, open(FOCUSED_MODELS_PATH, "wb"))
    return trained


def load_focused_models():
    if os.path.exists(FOCUSED_MODELS_PATH):
        try:
            return pickle.load(open(FOCUSED_MODELS_PATH, "rb"))
        except (pickle.UnpicklingError, EOFError, AttributeError, ImportError):
            pass

    try:
        return train_focused_models()
    except Exception as error:
        print("Focused disease model training skipped:", error)
        return {"mlb": None, "models": {}}


focused_models = load_focused_models()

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


def compare_models(symptoms_text):
    symptoms = [clean_text(s) for s in re.split(r'[,;\n]+', symptoms_text)]
    known = set(mlb.classes_)
    symptoms = [s for s in symptoms if s in known]

    if not symptoms or not additional_models:
        return []

    X_input = mlb.transform([symptoms])
    comparisons = []

    for model_info in additional_models.values():
        estimator = model_info["model"]
        disease = clean_text(estimator.predict(X_input)[0])
        confidence = 0

        if hasattr(estimator, "predict_proba"):
            probabilities = estimator.predict_proba(X_input)[0]
            class_index = list(estimator.classes_).index(disease)
            confidence = round(float(probabilities[class_index]), 3)

        comparisons.append({
            "model": model_info["label"],
            "disease": disease.title(),
            "confidence": confidence,
            "accuracy": model_info.get("accuracy"),
        })

    return comparisons


def run_focused_screens(symptoms_text):
    focused_mlb = focused_models.get("mlb")
    trained_models = focused_models.get("models", {})
    symptoms = [clean_text(s) for s in re.split(r'[,;\n]+', symptoms_text)]

    if focused_mlb is None or not trained_models:
        return []

    known = set(focused_mlb.classes_)
    symptoms = [s for s in symptoms if s in known]

    if not symptoms:
        return []

    X_input = focused_mlb.transform([symptoms])
    screens = []

    for model_info in trained_models.values():
        estimator = model_info["model"]
        probabilities = estimator.predict_proba(X_input)[0]
        positive_index = list(estimator.classes_).index(True)
        risk_score = round(float(probabilities[positive_index]), 3)
        positive = bool(risk_score >= 0.5)

        screens.append({
            "name": model_info["label"],
            "status": model_info["status"],
            "result": model_info["positive"] if positive else model_info["negative"],
            "score": risk_score,
            "accuracy": model_info["accuracy"],
            "urgent": model_info["label"] == "Heart Attack Risk Screen" and risk_score >= 0.5,
        })

    return screens

# ==============================
# ROUTE
# ==============================

def analyzer_model_count():
    return len(additional_models) + len(focused_models.get("models", {})) + 1


@app.route("/")
def home():
    return render_template(
        "landing.html",
        model_count=analyzer_model_count(),
    )


@app.route("/dashboard")
@login_required
def dashboard():
    return render_template(
        "dashboard.html",
        active_page="dashboard",
        model_count=analyzer_model_count(),
    )


@app.route("/symptom-analysis", methods=["GET", "POST"])
@login_required
def symptom_analysis():
    results = None
    model_comparisons = None
    focused_screens = None
    symptoms = ""

    if request.method == "POST":
        symptoms = request.form.get("symptoms")
        results = predict(symptoms)
        model_comparisons = compare_models(symptoms)
        focused_screens = run_focused_screens(symptoms)

    return render_template(
        "symptom_analysis.html",
        active_page="symptom_analysis",
        results=results,
        model_comparisons=model_comparisons,
        focused_screens=focused_screens,
        symptoms=symptoms,
        model_count=analyzer_model_count(),
    )


@app.route("/clinical-disclaimer")
@login_required
def clinical_disclaimer():
    return render_template("clinical_disclaimer.html", active_page="clinical_disclaimer")


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if g.user:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        if not name or not email or not password:
            flash("Name, email, and password are required.", "error")
        elif len(password) < 8:
            flash("Password must be at least 8 characters.", "error")
        else:
            try:
                db = get_db()
                cursor = db.execute(
                    "INSERT INTO users (name, email, password_hash) VALUES (?, ?, ?)",
                    (name, email, generate_password_hash(password)),
                )
                db.commit()
                session.clear()
                session["user_id"] = cursor.lastrowid
                flash("Your account is ready.", "success")
                return redirect(url_for("dashboard"))
            except sqlite3.IntegrityError:
                flash("An account with that email already exists.", "error")

    return render_template("signup.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if g.user:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        user = get_db().execute(
            "SELECT id, password_hash FROM users WHERE email = ?", (email,)
        ).fetchone()

        if user is None or not check_password_hash(user["password_hash"], password):
            flash("Invalid email or password.", "error")
        else:
            session.clear()
            session["user_id"] = user["id"]
            flash("Welcome back.", "success")
            return redirect(url_for("dashboard"))

    return render_template("login.html")


@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    flash("You have been signed out.", "info")
    return redirect(url_for("login"))


@app.route("/health")
def health():
    return {"status": "ok"}

# ==============================
# GEMINI AI HEALTH CHATBOT
# ==============================


# Configure Gemini
if genai is not None:
    genai.configure(
        api_key="AIzaSyD_o3zLIf4atn30gQozkTp2GnNH4EGrI40"
    )

    # Gemini model
    gemini_model = genai.GenerativeModel(
        "gemini-2.0-flash"
    )
else:
    gemini_model = None

# ==============================
# SYSTEM PROMPT
# ==============================

SYSTEM_PROMPT = """
You are an AI Healthcare Assistant.

Your role:
- Answer ONLY health-related questions.
- Help users with:
  - symptoms
  - diseases
  - medicines
  - diet
  - exercise
  - hydration
  - wellness
  - sleep
  - stress
  - mental health awareness
  - first aid
  - healthy lifestyle

Important Safety Rules:
- Never claim to be a real doctor.
- Never provide final diagnoses.
- Never prescribe dangerous medications or dosages.
- Encourage professional medical consultation for serious conditions.
- If symptoms appear dangerous or emergency-related,
  advise the user to seek emergency medical help immediately.

Emergency examples:
- chest pain
- breathing difficulty
- stroke symptoms
- seizures
- unconsciousness
- suicidal thoughts
- severe bleeding

Behavior:
- Be calm
- Be concise
- Be beginner friendly
- Use short clear explanations
- Refuse non-health questions politely

Never answer:
- hacking
- illegal activities
- unrelated coding questions
- harmful instructions
"""

# ==============================
# FALLBACK LOCAL BOT
# ==============================

def local_health_fallback(message):

    text = clean_text(message)

    if "fever" in text:
        return (
            "Fever can happen due to infection or illness. "
            "Drink fluids, rest properly, and monitor temperature. "
            "Consult a doctor if fever becomes severe or lasts several days."
        )

    if "headache" in text:
        return (
            "Headaches may occur due to stress, dehydration, poor sleep, "
            "or illness. Drink water, rest, and avoid stress."
        )

    if "cough" in text:
        return (
            "For cough, stay hydrated and avoid cold drinks or smoke. "
            "Seek medical help if breathing difficulty develops."
        )

    return (
        "I can help with symptoms, diseases, medicines, diet, "
        "and wellness-related questions."
    )

# ==============================
# GENERATE AI RESPONSE
# ==============================

def generate_health_response(user_message):

    try:
        if gemini_model is None:
            return local_health_fallback(user_message)

        prompt = f"""
{SYSTEM_PROMPT}

User Question:
{user_message}
"""

        response = gemini_model.generate_content(prompt)

        if response and response.text:
            return response.text.strip()

        return local_health_fallback(user_message)

    except Exception as error:

        print("Gemini Error:", error)

        # Fallback to local chatbot
        return local_health_fallback(user_message)

# ==============================
# CHATBOT API
# ==============================

@app.route("/chatbot-api", methods=["POST"])
def chatbot_api():

    payload = request.get_json(silent=True) or {}

    message = payload.get("message", "").strip()

    if not message:
        return jsonify({
            "reply": "Please type your health question."
        })

    ai_reply = generate_health_response(message)

    return jsonify({
        "reply": ai_reply
    })

# ==============================
# RUN
# ==============================

init_db()

if __name__ == "__main__":
    app.run(
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", 5000)),
        debug=os.environ.get("FLASK_DEBUG", "false").lower() == "true",
    )
