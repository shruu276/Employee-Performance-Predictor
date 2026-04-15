import os
import sys

# Ensure src modules can be imported
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.data_generator import generate_employee_data
from src.preprocess import load_and_preprocess_data
from src.train import train_model
from src.inference import predict_performance

def main():
    print("="*50)
    print("EMPLOYEE PERFORMANCE PREDICTOR - FULL SIMULATION")
    print("="*50)
    
    # 1. Generate Synthetic Data
    print("\n[PHASE 1] Generating Synthetic Corporate Data...")
    generate_employee_data(num_samples=1200, output_path='data/employee_data.csv')
    
    # 2. Preprocess Data
    print("\n[PHASE 2] Loading & Preprocessing Data...")
    X_train, X_test, y_train, y_test, _ = load_and_preprocess_data(
        file_path='data/employee_data.csv', 
        output_dir='data/'
    )
    
    # 3. Model Training
    print("\n[PHASE 3] Training AI Model...")
    train_model(X_train, X_test, y_train, y_test, model_dir='models', images_dir='images')
    
    # 4. Inference / Simulation
    print("\n[PHASE 4] Running Active Inference...")
    predict_performance(model_dir='models', data_dir='data')
    
    print("\n" + "="*50)
    print("✅ FULL SIMULATION COMPLETE. Check /images and /models directories.")
    print("="*50)

if __name__ == '__main__':
    main()
