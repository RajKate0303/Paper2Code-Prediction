# main.py
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from src.data_preprocessing import StudentDataPreprocessor
from src.feature_engineering import FeatureEngineer
from src.model_training import ModelTrainer
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def main():
    logger.info("="*60)
    logger.info("🚀 PAPER2CODE PREDICTION PIPELINE")
    logger.info("="*60)
    
    # Step 1: Load and preprocess data
    logger.info("\n📂 Step 1: Loading Data")
    preprocessor = StudentDataPreprocessor()
    
    # Generate data if it doesn't exist
    if not os.path.exists('data/raw/student_performance.csv'):
        logger.info("📊 Generating sample data...")
        from data.raw.generate_sample_data import generate_student_data
        os.makedirs('data/raw', exist_ok=True)
        df = generate_student_data(5000)
        df.to_csv('data/raw/student_performance.csv', index=False)
    
    df = preprocessor.load_data('data/raw/student_performance.csv')
    if df is None:
        logger.error("❌ Failed to load data")
        return
    
    # Step 2: Preprocess
    logger.info("\n🔧 Step 2: Preprocessing Data")
    X, y = preprocessor.preprocess(df, target_col='performance_category', fit=True)
    logger.info(f"✅ Preprocessed: {X.shape[0]} samples, {X.shape[1]} features")
    
    # Step 3: Feature Engineering
    logger.info("\n🔄 Step 3: Feature Engineering")
    engineer = FeatureEngineer()
    X = engineer.create_features(X)
    
    # Step 4: Feature Selection
    logger.info("\n🎯 Step 4: Feature Selection")
    selected, importance = engineer.select_features(X, y, top_k=12)
    X = X[selected]
    
    # Step 5: Split Data
    logger.info("\n📊 Step 5: Splitting Data")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )
    logger.info(f"✅ Train: {len(X_train)}, Validation: {len(X_val)}, Test: {len(X_test)}")
    
    # Step 6: Train Models
    logger.info("\n🤖 Step 6: Training Models")
    trainer = ModelTrainer()
    trainer.train_models(X_train, y_train, X_val, y_val)
    
    # Step 7: Hyperparameter Tuning (optional) - FIXED
    if trainer.best_model_name in ['xgboost', 'random_forest']:
        logger.info("\n🔧 Step 7: Hyperparameter Tuning")
        # Ensure y_train and y_val are pandas Series
        if not isinstance(y_train, pd.Series):
            y_train = pd.Series(y_train)
        if not isinstance(y_val, pd.Series):
            y_val = pd.Series(y_val)
        
        X_train_full = pd.concat([X_train, X_val])
        y_train_full = pd.concat([y_train, y_val])
        trainer.hyperparameter_tuning(X_train_full, y_train_full, trainer.best_model_name)
    
    # Step 8: Ensemble
    logger.info("\n🤝 Step 8: Creating Ensemble")
    # Ensure y_train and y_val are pandas Series
    if not isinstance(y_train, pd.Series):
        y_train = pd.Series(y_train)
    if not isinstance(y_val, pd.Series):
        y_val = pd.Series(y_val)
    
    X_train_full = pd.concat([X_train, X_val])
    y_train_full = pd.concat([y_train, y_val])
    trainer.create_ensemble(X_train_full, y_train_full)
    
    # Step 9: Evaluate
    logger.info("\n📊 Step 9: Model Evaluation")
    accuracy, report = trainer.evaluate(X_test, y_test)
    
    # Step 10: Save Model
    logger.info("\n💾 Step 10: Saving Model")
    os.makedirs('models', exist_ok=True)
    trainer.save_model('models/best_model.pkl')
    preprocessor.save('models/preprocessor.pkl')
    
    # Summary
    logger.info("\n" + "="*60)
    logger.info("✅ PIPELINE COMPLETED SUCCESSFULLY!")
    logger.info(f"📊 FINAL ACCURACY: {accuracy:.2%}")
    if hasattr(preprocessor, 'quality_history') and len(preprocessor.quality_history) >= 2:
        initial = preprocessor.quality_history[0]['metrics']['overall']
        final = preprocessor.quality_history[-1]['metrics']['overall']
        improvement = (final - initial) * 100
        logger.info(f"📈 Data Quality Improvement: {improvement:.1f}%")
    logger.info("="*60)
    
    return accuracy

if __name__ == "__main__":
    main()