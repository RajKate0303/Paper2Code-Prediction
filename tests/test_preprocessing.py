# tests/test_preprocessing.py
import pytest
import pandas as pd
import numpy as np
from src.data_preprocessing import StudentDataPreprocessor

def test_load_data():
    preprocessor = StudentDataPreprocessor()
    df = pd.DataFrame({'col1': [1, 2, 3]})
    df.to_csv('test.csv', index=False)
    loaded = preprocessor.load_data('test.csv')
    assert len(loaded) == 3
    import os
    os.remove('test.csv')

def test_clean_data():
    preprocessor = StudentDataPreprocessor()
    df = pd.DataFrame({
        'age': [18, -5, 25],
        'score': [85, None, 78]
    })
    cleaned = preprocessor.clean_data(df)
    assert cleaned.isnull().sum().sum() == 0
    assert cleaned['age'].min() >= 0

def test_quality_improvement():
    preprocessor = StudentDataPreprocessor()
    df = pd.DataFrame({
        'age': [18, -5, 25, 30],
        'score': [85, 92, None, 78],
        'gender': ['M', 'F', 'M', 'M']
    })
    cleaned = preprocessor.clean_data(df)
    initial = preprocessor.quality_history[0]['metrics']['overall']
    final = preprocessor.quality_history[-1]['metrics']['overall']
    assert final >= initial