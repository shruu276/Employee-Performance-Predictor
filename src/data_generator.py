import pandas as pd
import numpy as np
import os

def generate_employee_data(num_samples=1000, output_path='../data/employee_data.csv'):
    np.random.seed(42)

    # Base features
    employee_ids = np.arange(1, num_samples + 1)
    ages = np.random.randint(22, 60, size=num_samples)
    experience_years = np.clip(ages - 21 + np.random.randint(-2, 3, size=num_samples), 0, 40)
    
    departments = np.random.choice(['Engineering', 'Sales', 'HR', 'Marketing', 'Finance'], size=num_samples)
    genders = np.random.choice(['Male', 'Female', 'Non-Binary'], p=[0.55, 0.40, 0.05], size=num_samples)
    
    # Salary roughly correlated with experience and department
    base_salaries = {'Engineering': 80000, 'Sales': 60000, 'HR': 55000, 'Marketing': 60000, 'Finance': 70000}
    salaries = np.array([base_salaries[dept] for dept in departments]) + (experience_years * 2000) + np.random.randint(-5000, 5000, size=num_samples)

    # Work activity features
    training_hours = np.random.randint(0, 100, size=num_samples)
    projects_completed = np.random.randint(1, 20, size=num_samples)
    absent_days = np.random.randint(0, 30, size=num_samples)
    
    # Quality / Peer metrics
    bug_counts = np.random.randint(0, 50, size=num_samples)
    peer_feedback_score = np.random.uniform(1.0, 5.0, size=num_samples)
    
    # Target Value Generation (Performance Score)
    # We create a logic where performance is a function of positive and negative traits
    performance_score = (
        (training_hours * 0.2) + 
        (projects_completed * 2.0) - 
        (absent_days * 1.5) - 
        (bug_counts * 1.0) + 
        (peer_feedback_score * 5.0)
    )

    # Adding some random noise
    performance_score += np.random.normal(0, 10, size=num_samples)

    # Categorize into bands
    percentiles = np.percentile(performance_score, [30, 75]) # Bottom 30% = Low, Top 25% = High, Rest = Medium
    
    perf_band = []
    for score in performance_score:
        if score < percentiles[0]:
            perf_band.append('Low')
        elif score > percentiles[1]:
            perf_band.append('High')
        else:
            perf_band.append('Medium')
            
    df = pd.DataFrame({
        'employee_id': employee_ids,
        'age': ages,
        'gender': genders,
        'department': departments,
        'experience_years': experience_years,
        'salary': salaries,
        'training_hours': training_hours,
        'projects_completed': projects_completed,
        'absent_days': absent_days,
        'bug_counts': bug_counts,
        'peer_feedback_score': np.round(peer_feedback_score, 1),
        'performance_band': perf_band
    })

    # Ensure output directory exists based on the file path
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    df.to_csv(output_path, index=False)
    print(f"✅ Generated {num_samples} employee records and saved to {output_path}")
    
    return df

if __name__ == "__main__":
    # If run standalone, execute in the data dir
    generate_employee_data(output_path='../data/employee_data.csv')
