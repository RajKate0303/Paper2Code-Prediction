# src/model_training.py
import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import logging
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelTrainer:
    """Advanced model training and evaluation"""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.results = {}
    
    def initialize_models(self):
        """Initialize multiple models for comparison"""
        logger.info("🤖 Initializing models...")
        
        self.models = {
            'random_forest': RandomForestClassifier(
                n_estimators=200, 
                max_depth=15, 
                random_state=self.random_state, 
                n_jobs=-1
            ),
            'xgboost': XGBClassifier(
                n_estimators=200, 
                max_depth=6, 
                learning_rate=0.1,
                random_state=self.random_state, 
                eval_metric='logloss'
            ),
            'lightgbm': LGBMClassifier(
                n_estimators=200, 
                max_depth=8, 
                learning_rate=0.1,
                random_state=self.random_state, 
                n_jobs=-1
            ),
            'gradient_boosting': GradientBoostingClassifier(
                n_estimators=200, 
                max_depth=5, 
                learning_rate=0.1, 
                random_state=self.random_state
            ),
            'logistic_regression': LogisticRegression(
                max_iter=2000, 
                random_state=self.random_state,
                solver='lbfgs',
            )
        }
    
    def train_models(self, X_train, y_train, X_val=None, y_val=None):
        """Train all models and compare performance"""
        self.initialize_models()
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)
        
        # Ensure y is integer and positive
        y_train = y_train.astype(int)
        if np.min(y_train) < 0:
            y_train = y_train - np.min(y_train)
        
        for name, model in self.models.items():
            logger.info(f"📊 Training {name}...")
            start_time = datetime.now()
            
            cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')
            model.fit(X_train, y_train)
            
            if X_val is not None and y_val is not None:
                y_val = y_val.astype(int)
                if np.min(y_val) < 0:
                    y_val = y_val - np.min(y_val)
                val_accuracy = accuracy_score(y_val, model.predict(X_val))
            else:
                val_accuracy = cv_scores.mean()
            
            self.results[name] = {
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'val_accuracy': val_accuracy,
                'model': model,
                'training_time': (datetime.now() - start_time).total_seconds()
            }
            
            logger.info(f"   ✓ CV: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
            logger.info(f"   ✓ Validation: {val_accuracy:.4f}")
        
        # Select best model
        self.best_model_name = max(self.results, key=lambda x: self.results[x]['val_accuracy'])
        self.best_model = self.results[self.best_model_name]['model']
        logger.info(f"🏆 Best model: {self.best_model_name} with accuracy {self.results[self.best_model_name]['val_accuracy']:.4f}")
        
        return self.best_model
    
    def hyperparameter_tuning(self, X_train, y_train, model_name='xgboost'):
        """Hyperparameter tuning using GridSearchCV"""
        logger.info(f"🔧 Tuning {model_name}...")
        
        # Ensure y is integer
        y_train = y_train.astype(int)
        if np.min(y_train) < 0:
            y_train = y_train - np.min(y_train)
        
        if model_name == 'xgboost':
            param_grid = {
                'n_estimators': [100, 200, 300],
                'max_depth': [4, 6, 8],
                'learning_rate': [0.01, 0.1, 0.2],
                'subsample': [0.7, 0.8, 0.9]
            }
            model = XGBClassifier(random_state=self.random_state, use_label_encoder=False)
        elif model_name == 'random_forest':
            param_grid = {
                'n_estimators': [100, 200, 300],
                'max_depth': [10, 15, 20],
                'min_samples_split': [2, 5, 10]
            }
            model = RandomForestClassifier(random_state=self.random_state)
        else:
            logger.warning(f"Tuning not available for {model_name}")
            return self.best_model
        
        grid_search = GridSearchCV(
            model, param_grid,
            cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=self.random_state),
            scoring='accuracy', 
            n_jobs=-1, 
            verbose=0
        )
        grid_search.fit(X_train, y_train)
        
        logger.info(f"✅ Best parameters: {grid_search.best_params_}")
        logger.info(f"✅ Best score: {grid_search.best_score_:.4f}")
        
        self.best_model = grid_search.best_estimator_
        return self.best_model
    
    def create_ensemble(self, X_train, y_train):
        """Create ensemble of top models"""
        logger.info("🤝 Creating ensemble...")
        
        # Ensure y is integer
        y_train = y_train.astype(int)
        if np.min(y_train) < 0:
            y_train = y_train - np.min(y_train)
        
        top_models = sorted(self.results.items(), key=lambda x: x[1]['val_accuracy'], reverse=True)[:3]
        estimators = [(name, data['model']) for name, data in top_models]
        
        ensemble = VotingClassifier(
            estimators=estimators,
            voting='soft',
            weights=[data['val_accuracy'] for _, data in top_models]
        )
        ensemble.fit(X_train, y_train)
        
        self.best_model = ensemble
        self.best_model_name = 'ensemble'
        logger.info("✅ Ensemble created successfully")
        
        return ensemble
    
    def evaluate(self, X_test, y_test):
        """Evaluate model on test data"""
        logger.info("📊 Evaluating model...")
        
        # Ensure y is integer
        y_test = y_test.astype(int)
        if np.min(y_test) < 0:
            y_test = y_test - np.min(y_test)
        
        y_pred = self.best_model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        logger.info(f"✅ Test Accuracy: {accuracy:.4f}")
        logger.info(f"\n📋 Classification Report:\n{classification_report(y_test, y_pred)}")
        
        # Plot confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.tight_layout()
        plt.savefig('models/confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return accuracy, classification_report(y_test, y_pred)
    
    def save_model(self, filepath='models/best_model.pkl'):
        """Save best model"""
        joblib.dump(self.best_model, filepath)
        logger.info(f"💾 Model saved to {filepath}")
        
        # Save results
        results_df = pd.DataFrame(self.results).T
        results_df.to_csv('models/training_results.csv')
        logger.info(f"📊 Results saved to models/training_results.csv")