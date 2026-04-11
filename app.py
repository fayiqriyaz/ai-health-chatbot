from flask import Flask, render_template, request
import re
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import MultiLabelBinarizer
import numpy as np

app = Flask(__name__)

# Machine learning setup: small realistic dataset and training
SYMPTOMS = [
    'fever', 'cough', 'sore throat', 'body ache', 'fatigue',
    'sneezing', 'runny nose', 'stuffy nose', 'itchy eyes', 'rash',
    'headache', 'nausea', 'sensitivity to light', 'vomiting',
    'diarrhea', 'stomach pain'
]

# Small training set: list of ₹symptom lists mapped to disease labels
TRAIN_X = [
    ['fever', 'cough', 'sore throat', 'body ache', 'fatigue'],            # flu
    ['sneezing', 'runny nose', 'stuffy nose', 'sore throat'],            # common cold
    ['itchy eyes', 'sneezing', 'runny nose', 'rash'],                    # allergy
    ['headache', 'nausea', 'sensitivity to light', 'vomiting'],         # migraine
    ['nausea', 'vomiting', 'diarrhea', 'stomach pain'],                 # food poisoning
    ['fever', 'nausea', 'vomiting', 'stomach pain'],                    # food poisoning (variant)
    ['headache', 'sensitivity to light', 'nausea'],                     # migraine (variant)
    ['sneezing', 'itchy eyes'],                                         # allergy (milder)
]
TRAIN_Y = [
    'flu', 'common cold', 'allergy', 'migraine', 'food poisoning', 'food poisoning', 'migraine', 'allergy'
]

# Binarize symptom lists into fixed feature vectors
mlb = MultiLabelBinarizer(classes=SYMPTOMS)
X_train = mlb.fit_transform(TRAIN_X)

# Train a Decision Tree classifier
clf = DecisionTreeClassifier(random_state=42)
clf.fit(X_train, TRAIN_Y)


def predict_disease(symptoms_list):
    """Predict disease from a list of symptom strings.

    Returns (predicted_label, probability)
    """
    # Normalize input
    processed = [s.strip().lower() for s in symptoms_list if s and s.strip()]
    # Transform to binary feature vector using the same MultiLabelBinarizer
    X_vec = mlb.transform([processed])

    # Get probabilities and prediction
    if hasattr(clf, 'predict_proba'):
        proba = clf.predict_proba(X_vec)[0]
        idx = int(np.argmax(proba))
        return clf.classes_[idx].capitalize(), float(proba[idx])
    else:
        pred = clf.predict(X_vec)[0]
        return pred.capitalize(), 1.0


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    # Read raw text and split into a list of symptoms (comma/semicolon/newline separated)
    symptoms_text = request.form.get('symptoms', '')
    symptoms_list = [s.strip() for s in re.split(r'[,;\n]+', symptoms_text) if s.strip()]

    disease, probability = predict_disease(symptoms_list)
    # Pass probability (0-1) to template; round for display
    return render_template('result.html', symptoms=symptoms_text, disease=disease, probability=round(probability, 3))


if __name__ == '__main__':
    app.run(debug=True)