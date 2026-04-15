import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib
import os

def load_and_preprocess_data(file_path='../data/employee_data.csv', output_dir='../data/'):
    """
    Loads raw data, performs preprocessing (encoding and scaling),
    and returns train/test splits.
    """
    print("🔄 Loading data...")
    df = pd.read_csv(file_path) if os.path.exists(file_path) else None
    if df is None:
        raise FileNotFoundError(f"Data file {file_path} not found. Run data_generator.py first.")

    # Drop employee ID as it's not a predictive feature
    X = df.drop(columns=['employee_id', 'performance_band'])
    y = df['performance_band']

    # Define categorical and numerical columns
    cat_columns = ['gender', 'department']
    num_columns = ['age', 'experience_years', 'salary', 'training_hours', 
                   'projects_completed', 'absent_days', 'bug_counts', 'peer_feedback_score']

    # Create preprocessing pipelines
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_columns),
            ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), cat_columns)
        ])

    print("✂️ Splitting data into train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    print("⚙️ Applying preprocessing transformations...")
    # Fit on training data and transform both train and test
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # Save the preprocessor to use later during inference
    os.makedirs(output_dir, exist_ok=True)
    joblib.dump(preprocessor, os.path.join(output_dir, 'preprocessor.pkl'))
    print("✅ Preprocessor saved to data/preprocessor.pkl")

    return X_train_processed, X_test_processed, y_train, y_test, preprocessor

if __name__ == "__main__":
    load_and_preprocess_data()
