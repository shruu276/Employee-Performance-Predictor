# Employee Performance Predictor using Data Analytics

![Banner Placeholder](https://via.placeholder.com/1000x300?text=Employee+Performance+Predictor+using+Data+Analytics)

**Level Up Your Data Analytics Portfolio with this Industry-Oriented Project!**

This comprehensive repository serves as a complete, end-to-end Machine Learning project mapping out exactly how corporate HR teams could approach an internal intelligence problem: predicting employee performance ratings based on behavioral, structural, and peer signals.

---

## 1️⃣ Project Explanation

### What is Employee Performance Prediction?
Employee Performance Prediction is an application of People Analytics and Machine Learning where past employee data (features) is used to predict future performance ratings or bands (High, Medium, Low). 

### Simple Explanation (For Beginners)
Imagine you are managing 1,000 employees. Some do well, some don't. Instead of guessing who needs help and who deserves a promotion, we build an AI that looks at their habits (like how many training videos they watch, how many projects they finish, or if they are often absent). The AI learns from past patterns and tells us, "Hey, Employee 423 is at risk of falling behind, you should offer them training!"

### Technical Explanation (For Interviews)
This project is formulated as a **Supervised Multi-class Classification Problem**. The objective is to build a high-performance classification pipeline that ingests tabular HR data (numeric and categorical feature vectors), applies transformations (Standard Scaling, One-Hot Encoding), and trains a `RandomForestClassifier`. The model handles class imbalance by leveraging cost-sensitive learning (`class_weight='balanced'`) to optimize macro-F1 score, returning probability distributions across performance classes.

### Why Companies Need It & How It's Used:
- **Identifying High Performers**: Fast-tracking promotions.
- **Predicting Low Performance**: Allowing early manager intervention to prevent failure.
- **Promotion Decisions**: Calibrating subjective manager feedback against data-driven metrics.
- **Training & Development**: Suggesting specific skill pathways for floundering employees.
- **Retention**: Providing support to stressed employees before they churn.

### Workflow:
`Data Generation (Synthetic)` → `Preprocessing (Scaling/Encoding)` → `Analysis (EDA/Modeling)` → `Model Training (Random Forest)` → `Prediction Engine` → `Actionable HR Insights`

---

## 2️⃣ Tech Stack 

We evaluated three potential tech stacks for this project:
- **Option A (Easy)**: Python, Pandas, Logistic Regression, basic Matplotlib.
- **Option B (Intermediate) [SELECTED]**: Python, Pandas/NumPy, Scikit-Learn Pipelines, Random Forest (handles non-linearity), Seaborn.
- **Option C (Advanced)**: Deep Learning (PyTorch), XGBoost, FastAPI deployment, Airflow.

**Why Option B?** It is the sweet spot for students. It proves strong Machine Learning competency without getting overly bogged down in software engineering complexities (like Airflow). Random Forest offers explicit feature importances—a critical necessity in HR decision-making.

---

## 3️⃣ Project Architecture

### Architecture Diagram
```text
[Synthetic Data Generator] 
       │ (1000+ Records Created)
       ▼
[Data Preprocessor] ───► Standard Scaler (Numerics)
       │            ───► One-Hot Encoder (Categoricals)
       ▼
[Random Forest Classifier] ◄─── (class_weight='balanced')
       │ 
   [Inference Engine] ───► New Employee Data
       │
       ▼
[HR Output Dashboard/Report] (Prediction Bands: Low, Med, High)
```

### Data Flow
1. `data_generator.py` acts as our pseudo-HR database dump.
2. `preprocess.py` cleans and unifies the data scale.
3. `train.py` builds the model and dumps metrics.
4. `inference.py` pulls the saved `model.pkl` to score new incoming employees.

---

## 4️⃣ Implementation Plan (Phase-Wise)

- **Phase 1: Setup**: Create environment, install requirements. *Why?* Reproducibility.
- **Phase 2: Data Creation**: Generate 1,200 synthetic rows with logical math correlations. *Why?* Real HR data is private.
- **Phase 3: Data Cleaning/EDA**: Drop IDs, separate features. Expected output: Clean target variable (y) and feature matrix (X).
- **Phase 4: Preprocessing**: Build Scikit-Learn `ColumnTransformer`. *Mistake to avoid:* Data leakage (fit transform on test set).
- **Phase 5: Model Building**: Train a Random Forest.
- **Phase 6: Evaluation**: Confusion matrix & Accuracy. Make sure to check F1 and not just accuracy on imbalanced bands.
- **Phase 7: Inference / Simulation**: Predict the band for 2 new dummy "employees."
- **Phase 8: GitHub Upload**: Create the perfect portfolio piece.

---

## 5️⃣ Folder Structure

```text
Employee-Performance-Predictor/
│
├── data/                  # Stores raw (employee_data.csv) and processed data (preprocessor.pkl)
├── src/                   # Core Python logic
│   ├── data_generator.py  # Generates our synthetic corporate data
│   ├── preprocess.py      # Scaling (Standard) and Encoding (OHE) logc
│   ├── train.py           # Random Forest training script
│   └── inference.py       # Script used by HR to predict a new employee's score
├── models/                # Saved Scikit-Learn model artifacts (.pkl)
├── images/                # Visual charts (e.g. confusion matrix) saved automatically
├── requirements.txt       # List of technical dependencies
├── README.md              # Project documentation
└── main.py                # Wrapper to run the entire simulation
```

---

## 6️⃣ Installation Guide

**1. Clone the repository:**
```bash
git clone https://github.com/YourUsername/Employee-Performance-Predictor.git
cd Employee-Performance-Predictor
```

**2. Set up a Virtual Environment:**
*Windows:*
```powershell
python -m venv venv
venv\Scripts\activate
```
*Mac/Linux:*
```bash
python3 -m venv venv
source venv/bin/activate
```

**3. Install Dependencies:**
```bash
pip install -r requirements.txt
```

---

## 8️⃣ Virtual Simulation

**How does this simulate reality?**
We generate synthetic data mimicking HR databases (Age, Dept, Sick Days, Projects). A simulated mathematical formula computes absolute performance logic (more bugs = bad, more training = good), and assigns bands. The model doesn't see the logic, just the raw variables. The HR user then runs `inference.py` to ask the model to look at Employee 9001 and output their probability of success.

**Proof to save for portfolio:**
- `data/employee_data.csv` (Show your dataset).
- `images/confusion_matrix.png` (Show your model works).
- Terminal output of your `precision`/`recall` scores.

---

## 9️⃣ How to Run the Project

Running the entire simulation is just ONE command:

```bash
python main.py
```

**Expected Results:**
- Terminal will stream through Phases 1-4.
- Print evaluating Accuracy (usually ~95-100% on this synthetically pure dataset).
- Print an HR inference report on two new candidate employees indicating their predictions and confidence intervals.
- Save a confusion matrix graphic.

---

## 🔟 GitHub Upload Steps

1. Create a Repository: Name it `Employee-Performance-Predictor`.
2. Connect Local: `git init`, `git remote add origin <link>`.
3. Commands:
   ```bash
   git add .
   git commit -m "Initial commit: End-to-end People Analytics Pipeline"
   git push -u origin main
   ```
4. **Description**: `An end-to-end Machine Learning pipeline utilizing Scikit-Learn to predict employee performance leveraging synthetic corporate HR data.`
5. **Tags**: `machine-learning`, `data-science`, `hr-analytics`, `random-forest`.

---

## 1️⃣2️⃣ Proof Building Strategy (For LinkedIn/Github)

- **Day 1**: Upload Project setup and `README.md`. Post on LinkedIn: "Starting my People Analytics ML project!"
- **Day 2**: Push `data_generator.py` and share an image of the dummy dataset logic.
- **Day 3**: Push the pipeline logic (`preprocess.py`, `train.py`) and share the Confusion Matrix.
- **Day 4**: Make a short loom video recording you running `python main.py` showing the inference script output.

---

## 1️⃣3️⃣ Screenshots to Capture

For maximum portfolio appeal, insert these images into this README (using standard Markdown `![Alt](path/to/image.png)`) after generating them:

1. **Dataset Snippet**: Screenshot of the CSV in Excel.
2. **Confusion Matrix**: `images/confusion_matrix.png`.
3. **Terminal Output**: Screenshot showing the F1-Scores and prediction outputs.

*(Note: Automatically generated by the script, place them here!)*

---

## 1️⃣4️⃣ Interview Preparation

### Top 10 Questions to Master
1. **Explain this project:** "I built an ML pipeline to predict employee performance using proxy HR data to empower managers."
2. **Why Random Forest?** "It handles non-linear relationships well (like 'too much training' vs 'too little') and is robust to outliers."
3. **How did you handle bias?** "I dropped `employee_id` and although I used `gender` in this simulation, in a real HR environment, we must execute fairness checks."
4. **What are the evaluation metrics?** "I relied on Accuracy, Precision, and Recall. Recall of Low Performers is critical so HR can act fast."
5. **What was your preprocessing strategy?** "I built a `ColumnTransformer` applying Standard Scaling to numericals so distance-metrics behave correctly, and One-Hot Encoding for categorical features."
6. **How do you prevent data leakage?** "I instantiated the `StandardScaler` only on the Training split, saving it to scale the Test split."
7. **How does this generate business value?** "Slight increases in human performance or retention scale exponentially to company bottom lines."
8. **What if the target classes were imbalanced?** "I utilized the `class_weight='balanced'` parameter to penalize minority misclassifications."
9. **Explain a Confusion Matrix.** "It shows True/False Positives/Negatives, visualizing where our model gets confused between High/Medium/Low bands."
10. **How would you deploy this?** "I'd wrap `inference.py` in a FastAPI endpoint and connect it to a React or Streamlit frontend for HR admins."

---

## 1️⃣5️⃣ Future Improvements

- **Real Data Migration**: Test this logic against the public IBM HR Attrition dataset.
- **Deep Learning**: Introduce a Neural Network for complex temporal relationship tracking.
- **Dashboarding**: Build a `Streamlit` app allowing managers to drag sliders for employee hours and watch performance predictions change live.
- **XAI (Explainable AI)**: Integrate `SHAP` values to explicitly tell HR exactly WHY an employee scored 'Low'.

---

## 1️⃣6️⃣ Troubleshooting 

- **Error: `FileNotFoundError` for data**: You ran `train.py` before `data_generator.py`. Just run `python main.py` or the generator first.
- **Error: `ModuleNotFoundError`**: Your virtual environment is not activated, or you didn't pip install `requirements.txt`.
- **Model predicts everything as one class**: Your synthetic data logic is too uniform, or you dropped the scaling mechanism. Ensure the pipeline scales properly!
