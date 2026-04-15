import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

def train_model(X_train, X_test, y_train, y_test, model_dir='models', images_dir='images'):
    """
    Trains a Random Forest classifier and generates evaluation reports.
    """
    print("🚀 Training Random Forest model...")
    # class_weight='balanced' handles class imbalances perfectly
    model = RandomForestClassifier(n_estimators=100, max_depth=10, 
                                   class_weight='balanced', random_state=42)
    
    model.fit(X_train, y_train)
    
    print("🧪 Evaluating model on test data...")
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n📊 Model Accuracy: {accuracy * 100:.2f}%\n")
    print("📑 Classification Report:")
    print(classification_report(y_test, y_pred))

    # Save the trained model
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(model, os.path.join(model_dir, 'rf_performance_model.pkl'))
    print(f"✅ Model trained and saved to {os.path.join(model_dir, 'rf_performance_model.pkl')}")
    
    # Generate Confusion Matrix visualization
    generate_confusion_matrix(y_test, y_pred, images_dir)
    
    return model

def generate_confusion_matrix(y_test, y_pred, images_dir):
    print("📈 Generating Evaluation Visualizations...")
    os.makedirs(images_dir, exist_ok=True)
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred, labels=['Low', 'Medium', 'High'])
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Low', 'Medium', 'High'], 
                yticklabels=['Low', 'Medium', 'High'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix - Performance Prediction')
    plt.tight_layout()
    cm_path = os.path.join(images_dir, 'confusion_matrix.png')
    plt.savefig(cm_path)
    plt.close()
    print(f"✅ Confusion Matrix saved to {cm_path}")

if __name__ == "__main__":
    from preprocess import load_and_preprocess_data
    # Determine absolute path to repo root from this __file__
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    X_train, X_test, y_train, y_test, _ = load_and_preprocess_data(
        file_path=os.path.join(base_dir, 'data', 'employee_data.csv'),
        output_dir=os.path.join(base_dir, 'data')
    )
    train_model(X_train, X_test, y_train, y_test, 
                model_dir=os.path.join(base_dir, 'models'), 
                images_dir=os.path.join(base_dir, 'images'))
