# src/feature_engineering.py
import pandas as pd
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
import seaborn as sns
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FeatureEngineer:
    """Advanced feature engineering and selection"""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.feature_importances = None
        self.selected_features = None
    
    def create_features(self, df):
        """Create new features"""
        logger.info("🔄 Creating new features...")
        
        # Make a copy
        df = df.copy()
        original_cols = len(df.columns)
        
        # 1. Interaction Features
        if all(col in df.columns for col in ['study_hours', 'attendance_rate']):
            df['study_attendance'] = df['study_hours'] * df['attendance_rate']
            df['study_attendance_ratio'] = df['study_hours'] / (df['attendance_rate'] + 1)
        
        if all(col in df.columns for col in ['previous_gpa', 'study_hours']):
            df['gpa_study_product'] = df['previous_gpa'] * df['study_hours']
        
        if all(col in df.columns for col in ['sleep_hours', 'motivation_level']):
            df['sleep_motivation'] = df['sleep_hours'] * df['motivation_level']
        
        # 2. Polynomial Features
        for col in ['study_hours', 'previous_gpa', 'attendance_rate']:
            if col in df.columns:
                df[f'{col}_squared'] = df[col] ** 2
                df[f'{col}_sqrt'] = np.sqrt(df[col].clip(lower=0))
        
        # 3. Aggregate Features
        if 'previous_gpa' in df.columns and 'performance_score' in df.columns:
            df['gpa_performance_gap'] = df['performance_score'] - (df['previous_gpa'] * 25)
        
        # 4. Risk Indicators
        if 'attendance_rate' in df.columns:
            df['attendance_risk'] = (df['attendance_rate'] < 70).astype(int)
            df['attendance_excellent'] = (df['attendance_rate'] > 95).astype(int)
        
        if 'study_hours' in df.columns:
            df['study_risk'] = (df['study_hours'] < 3).astype(int)
            df['study_excellent'] = (df['study_hours'] > 8).astype(int)
        
        new_cols = len(df.columns) - original_cols
        logger.info(f"✅ Created {new_cols} new features")
        logger.info(f"📊 Total features: {len(df.columns)}")
        
        return df
    
    def select_features(self, X, y, top_k=12):
    """Select top features using multiple methods"""
    logger.info("🎯 Selecting top features...")
    
    # Ensure y is integer type
    y = y.astype(int)
    
    # Remove any negative values if they exist (shouldn't happen)
    if np.min(y) < 0:
        logger.warning(f"⚠️ Negative values found in y: {np.unique(y)}")
        y = y - np.min(y)  # Shift to make all positive
    
    # 1. Random Forest Importance
    rf = RandomForestClassifier(n_estimators=100, random_state=self.random_state)
    rf.fit(X, y)
    rf_importance = pd.DataFrame({
        'feature': X.columns,
        'rf_importance': rf.feature_importances_
    })
    
    # 2. Mutual Information
    mi = mutual_info_classif(X, y, random_state=self.random_state)
    mi_importance = pd.DataFrame({
        'feature': X.columns,
        'mi_importance': mi
    })
    
    # 3. ANOVA F-test
    selector = SelectKBest(score_func=f_classif, k='all')
    selector.fit(X, y)
    f_importance = pd.DataFrame({
        'feature': X.columns,
        'f_importance': selector.scores_
    })
    
    # Combine scores
    combined = rf_importance.merge(mi_importance, on='feature')
    combined = combined.merge(f_importance, on='feature')
    
    # Normalize and combine
    for col in ['rf_importance', 'mi_importance', 'f_importance']:
        if combined[col].max() > combined[col].min():
            combined[col] = (combined[col] - combined[col].min()) / (combined[col].max() - combined[col].min())
        else:
            combined[col] = 0
    
    combined['combined_score'] = combined[['rf_importance', 'mi_importance', 'f_importance']].mean(axis=1)
    combined = combined.sort_values('combined_score', ascending=False)
    
    self.feature_importances = combined
    self.selected_features = combined['feature'].head(top_k).tolist()
    
    logger.info(f"✅ Selected {len(self.selected_features)} features")
    logger.info(f"🏆 Top 5: {', '.join(self.selected_features[:5])}")
    
    return self.selected_features, combined
    
    def plot_feature_importance(self, save_path=None):
        """Plot feature importance"""
        if self.feature_importances is None:
            raise ValueError("Run select_features first!")
        
        plt.figure(figsize=(12, 8))
        top_features = self.feature_importances.head(15)
        
        plt.barh(top_features['feature'], top_features['combined_score'])
        plt.xlabel('Combined Importance Score')
        plt.title('Top 15 Feature Importance', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()