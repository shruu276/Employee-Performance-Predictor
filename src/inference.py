import pandas as pd
import joblib
import os

def load_models(model_dir='models', data_dir='data'):
    """Load the trained model and preprocessor."""
    try:
        model = joblib.load(os.path.join(model_dir, 'rf_performance_model.pkl'))
        preprocessor = joblib.load(os.path.join(data_dir, 'preprocessor.pkl'))
        return model, preprocessor
    except FileNotFoundError:
        print("❌ Error: Missing model or preprocessor. Ensure train.py has been run.")
        return None, None

def simulate_new_employees():
    """Returns a dummy dataframe of new employees to predict."""
    return pd.DataFrame({
        'employee_id': [9001, 9002],
        'age': [25, 40],
        'gender': ['Female', 'Male'],
        'department': ['Engineering', 'Sales'],
        'experience_years': [3, 15],
        'salary': [85000, 95000],
        'training_hours': [80, 10],   # Engineer trained heavily vs Sales low training
        'projects_completed': [12, 5], 
        'absent_days': [2, 10],       # Engineer rarely absent vs Sales often absent
        'bug_counts': [5, 0],
        'peer_feedback_score': [4.8, 2.5]
    })

def predict_performance(model_dir='models', data_dir='data'):
    """Runs inference on new dummy data."""
    print("🔮 Running Inference on new employee records...")
    
    model, preprocessor = load_models(model_dir, data_dir)
    if not model or not preprocessor:
        return

    # Load new fake candidates
    new_data = simulate_new_employees()
    print("\nInput Data:")
    print(new_data[['employee_id', 'department', 'experience_years', 'training_hours', 'peer_feedback_score']])

    # Preprocess
    X_new = new_data.drop(columns=['employee_id'])
    X_new_processed = preprocessor.transform(X_new)

    # Predict
    predictions = model.predict(X_new_processed)
    
    # Probabilities
    probabilities = model.predict_proba(X_new_processed)
    
    # Display Results
    print("\n🎯 Prediction Results:")
    for i, emp_id in enumerate(new_data['employee_id']):
        confidence = max(probabilities[i]) * 100
        print(f"Employee {emp_id} | Predicted Band: {predictions[i]} | Confidence: {confidence:.2f}%")

if __name__ == "__main__":
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    predict_performance(model_dir=os.path.join(base_dir, 'models'),
                        data_dir=os.path.join(base_dir, 'data'))
