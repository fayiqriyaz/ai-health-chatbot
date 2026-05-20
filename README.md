# AI Healthcare Chatbot

A machine learning-powered healthcare chatbot that predicts diseases based on user-reported symptoms and recommends appropriate medications. This application uses a Random Forest classifier trained on symptom-disease datasets with severity weighting for improved accuracy.

## ⚠️ Important Disclaimer

**This is an educational project only. The predictions and recommendations are not medical advice. Always consult a qualified healthcare professional for medical concerns. This tool should not be used for self-diagnosis or treatment decisions.**

## Features

- **Symptom-Based Disease Prediction**: Input symptoms to get disease predictions with confidence scores
- **Medication Recommendations**: Get suggested medications based on predicted diseases
- **Severity-Weighted Matching**: Incorporates symptom severity for more accurate predictions
- **Web Interface**: User-friendly Flask web application
- **Machine Learning Model**: Random Forest classifier trained on healthcare datasets

## Installation

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Setup

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd ai-health-chatbot
   ```

2. Create a virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Ensure data files are present:
   - `symptom_based_medicine_recommendation_dataset.csv`
   - `Symptom-severity.csv`

## Usage

### Running the Application

1. Activate the virtual environment:
   ```bash
   source venv/bin/activate
   ```

2. Run the Flask app:
   ```bash
   python app.py
   ```

3. Open your browser and navigate to `http://127.0.0.1:5000/`

4. Enter symptoms in the text area (comma-separated) and submit to get predictions.

### Example Usage

Input symptoms like: `fever, chills, cough`

Expected output: Disease prediction with probability and recommended medicine.

## Test Data

Here are verified test cases based on the training data. Use these to validate the model's predictions:

### Test Cases

1. **Symptoms:** `increased thirst, weight loss, blurred vision`  
   **Expected:** Diabetes  
   **Recommended Medicine:** Metformin (500 mg); Glimepiride (2 mg)

2. **Symptoms:** `itching, rash, swelling`  
   **Expected:** Asthma  
   **Recommended Medicine:** Salbutamol inhaler (100 mcg); Budesonide inhaler (200 mcg)

3. **Symptoms:** `blurred vision, dizziness, headache, chest pain`  
   **Expected:** Hypertension  
   **Recommended Medicine:** Amlodipine (5 mg); Losartan (50 mg)

4. **Symptoms:** `chills, fatigue, shortness of breath, fever, productive cough`  
   **Expected:** Pneumonia  
   **Recommended Medicine:** Amoxicillin-clavulanate (625 mg); Azithromycin (500 mg)

5. **Symptoms:** `nausea, vomiting, chills, sweating, fever`  
   **Expected:** Malaria  
   **Recommended Medicine:** Artesunate (50 mg); Sulfadoxine-pyrimethamine (500 mg)

6. **Symptoms:** `throbbing headache, nausea, blurred vision`  
   **Expected:** Migraine  
   **Recommended Medicine:** Sumatriptan (50 mg); Naproxen (250 mg)

7. **Symptoms:** `runny nose, mild fever, nasal congestion, headache`  
   **Expected:** Common Cold  
   **Recommended Medicine:** Cetirizine (10 mg); Paracetamol (500 mg); Phenylephrine (10 mg)

8. **Symptoms:** `nausea, vomiting, abdominal pain, diarrhea`  
   **Expected:** Food Poisoning  
   **Recommended Medicine:** Consult doctor (mapped from gastroenteritis)

9. **Symptoms:** `itching, rash, swelling`  
   **Expected:** Allergy  
   **Recommended Medicine:** Consult doctor

10. **Symptoms:** `fever, chills, body aches, fatigue, cough`  
    **Expected:** Influenza  
    **Recommended Medicine:** Consult doctor

## Model Details

- **Algorithm:** Random Forest Classifier
- **Training Data:** `symptom_based_medicine_recommendation_dataset.csv`
- **Severity Integration:** `Symptom-severity.csv` for weighted symptom matching
- **Supported Diseases:** Influenza, Common Cold, Migraine, Malaria, Pneumonia, Diabetes, Hypertension, Asthma, Food Poisoning, Allergy
- **Accuracy:** ~75-85% on test set (varies based on symptom quality)

## Project Structure

```
ai-health-chatbot/
├── app.py                 # Main Flask application
├── requirements.txt       # Python dependencies
├── README.md             # This file
├── templates/
│   └── index.html        # Web interface template
├── datasets/             # Data files (not included)
├── models/               # Model files (generated)
└── *.pkl                 # Pickled model components
```

## Dependencies

- Flask==3.1.3
- pandas==3.0.2
- numpy==2.4.4
- scikit-learn==1.8.0

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Support

For questions or issues, please open an issue on the GitHub repository.

---

**Remember: This tool is for educational purposes only. Seek professional medical advice for health concerns.**# ai-health-chatbot
# ai-health-chatbot
