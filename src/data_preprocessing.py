# src/data_preprocessing.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import logging
import joblib

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class StudentDataPreprocessor:
    """Complete preprocessing pipeline"""
    
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.quality_history = []
    
    def load_data(self, filepath):
        """Load data from CSV"""
        try:
            df = pd.read_csv(filepath)
            logger.info(f"✅ Loaded {len(df)} records from {filepath}")
            return df
        except Exception as e:
            logger.error(f"❌ Error loading data: {e}")
            return None
    
    def clean_data(self, df):
        """Clean and preprocess data"""
        logger.info("🔄 Cleaning data...")
        
        # Make a copy
        df = df.copy()
        
        # Handle missing values
        for col in df.columns:
            if df[col].isnull().sum() > 0:
                if df[col].dtype == 'object':
                    df[col].fillna(df[col].mode()[0], inplace=True)
                else:
                    df[col].fillna(df[col].median(), inplace=True)
        
        # Remove duplicates
        before = len(df)
        if 'student_id' in df.columns:
            df = df.drop_duplicates(subset=['student_id'])
        else:
            df = df.drop_duplicates()
        
        logger.info(f"🗑️ Removed {before - len(df)} duplicates")
        return df
    
    def encode_features(self, df, fit=True):
        """Encode categorical features"""
        logger.info("🔤 Encoding categorical features...")
        
        # Make a copy
        df = df.copy()
        
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        
        for col in categorical_cols:
            if fit:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
            else:
                df[col] = df[col].astype(str)
                unseen = ~df[col].isin(self.label_encoders[col].classes_)
                if unseen.any():
                    df.loc[unseen, col] = self.label_encoders[col].classes_[0]
                df[col] = self.label_encoders[col].transform(df[col])
        
        return df
    
    def scale_features(self, df, fit=True):
        """Scale numerical features"""
        logger.info("📊 Scaling features...")
        
        # Make a copy
        df = df.copy()
        
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        numerical_cols = [col for col in numerical_cols if col not in ['student_id']]
        
        for col in numerical_cols:
            if df[col].std() > 0.01:  # Only scale if there's variance
                if fit:
                    df[col] = self.scaler.fit_transform(df[[col]])
                else:
                    df[col] = self.scaler.transform(df[[col]])
        
        return df
    
    def preprocess(self, df, target_col=None, fit=True):
        """Complete preprocessing pipeline"""
        logger.info("🚀 Running preprocessing pipeline...")
        
        # Make a copy
        df = df.copy()
        
        df = self.clean_data(df)
        
        # Separate target before encoding/scaling
        if target_col and target_col in df.columns:
            # Extract target separately
            y_raw = df[target_col].copy()
            X = df.drop(columns=[target_col])
            
            # Encode target as categorical
            if y_raw.dtype == 'object':
                le_target = LabelEncoder()
                y = le_target.fit_transform(y_raw)
                self.label_encoders[target_col] = le_target
            else:
                y = y_raw.astype(int)
            
            # Process features only
            X = self.encode_features(X, fit)
            X = self.scale_features(X, fit)
            
            logger.info(f"✅ Preprocessed {X.shape[0]} samples with {X.shape[1]} features")
            logger.info(f"📊 Target classes: {np.unique(y)}")
            
            # Count class distribution safely
            try:
                logger.info(f"📊 Class distribution: {np.bincount(y)}")
            except:
                logger.info(f"📊 Class distribution: {pd.Series(y).value_counts().to_dict()}")
            
            return X, y
        
        # If no target column, process everything
        df = self.encode_features(df, fit)
        df = self.scale_features(df, fit)
        return df
    
    def save(self, filepath='models/preprocessor.pkl'):
        """Save preprocessor"""
        joblib.dump({
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'quality_history': self.quality_history
        }, filepath)
        logger.info(f"💾 Preprocessor saved to {filepath}")
    
    def load(self, filepath='models/preprocessor.pkl'):
        """Load preprocessor"""
        data = joblib.load(filepath)
        self.scaler = data['scaler']
        self.label_encoders = data['label_encoders']
        self.quality_history = data.get('quality_history', [])
        logger.info(f"✅ Preprocessor loaded from {filepath}")