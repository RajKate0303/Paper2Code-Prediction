# data/raw/generate_sample_data.py
import pandas as pd
import numpy as np
import random

def generate_student_data(n_students=5000):
    """Generate realistic student performance dataset"""
    
    np.random.seed(42)
    random.seed(42)
    
    print("📊 Generating student data...")
    
    # Student IDs
    student_ids = [f'STU{str(i).zfill(4)}' for i in range(1, n_students + 1)]
    
    # Demographics
    genders = np.random.choice(['Male', 'Female'], n_students, p=[0.48, 0.52])
    ages = np.random.randint(16, 22, n_students)
    
    # Academic factors
    previous_gpa = np.random.normal(2.8, 0.6, n_students).clip(0, 4)
    study_hours = np.random.normal(5, 2, n_students).clip(1, 12)
    attendance_rate = np.random.beta(8, 2, n_students) * 100
    
    # Socioeconomic factors
    family_income = np.random.choice(['Low', 'Medium', 'High'], 
                                     n_students, p=[0.30, 0.50, 0.20])
    parent_education = np.random.choice(['High School', 'College', 'Graduate'], 
                                        n_students, p=[0.30, 0.40, 0.30])
    
    # Behavioral factors
    sleep_hours = np.random.normal(7, 1.5, n_students).clip(4, 10)
    motivation_level = np.random.choice([1, 2, 3, 4, 5], n_students, 
                                       p=[0.10, 0.20, 0.30, 0.25, 0.15])
    
    # FIXED: Calculate performance score using vectorized operations
    # Create a boolean array for Graduate
    is_graduate = (parent_education == 'Graduate')
    
    performance_score = (
        previous_gpa * 0.30 +
        (study_hours / 12) * 0.20 +
        (attendance_rate / 100) * 0.20 +
        (motivation_level / 5) * 0.15 +
        (sleep_hours / 10) * 0.05 +
        (is_graduate.astype(int) * 0.10)  # Convert boolean to int (0 or 1)
    ) * 100
    
    performance_score = performance_score + np.random.normal(0, 5, n_students)
    performance_score = performance_score.clip(0, 100)
    
    # Categorize performance
    performance_category = pd.cut(
        performance_score,
        bins=[0, 40, 60, 75, 85, 100],
        labels=['Failing', 'Below Average', 'Average', 'Good', 'Excellent']
    )
    
    # Create DataFrame
    df = pd.DataFrame({
        'student_id': student_ids,
        'age': ages,
        'gender': genders,
        'family_income': family_income,
        'parent_education': parent_education,
        'previous_gpa': previous_gpa.round(2),
        'study_hours': study_hours.round(1),
        'attendance_rate': attendance_rate.round(1),
        'sleep_hours': sleep_hours.round(1),
        'motivation_level': motivation_level,
        'performance_score': performance_score.round(2),
        'performance_category': performance_category
    })
    
    # Add some missing values
    mask = np.random.random(df.shape) < 0.05
    df = df.mask(mask)
    
    return df

if __name__ == "__main__":
    df = generate_student_data(5000)
    df.to_csv('student_performance.csv', index=False)
    print(f"✅ Generated {len(df)} student records")
    print(f"📋 Columns: {list(df.columns)}")
    print("\n📈 Sample data:")
    print(df.head())
    print("\n🔍 Missing values:")
    print(df.isnull().sum())