# api/routes.py
from flask import jsonify, request, render_template, send_file
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.database_manager import DatabaseManager
import pandas as pd
import joblib
from datetime import datetime

db = DatabaseManager()

# Load model and preprocessor
model_path = 'models/best_model.pkl'
preprocessor_path = 'models/preprocessor.pkl'

model = joblib.load(model_path) if os.path.exists(model_path) else None
preprocessor = joblib.load(preprocessor_path) if os.path.exists(preprocessor_path) else None

# Class names for prediction
CLASS_NAMES = ['Average', 'Excellent', 'Failing', 'Good', 'Below Average']

def register_routes(app):
    """Register all routes with the Flask app"""
    
    @app.route('/')
    def index():
        """Home page"""
        return render_template('index.html')
    
    @app.route('/predict')
    def predict_page():
        """Prediction form page"""
        return render_template('prediction.html')
    
    @app.route('/dashboard')
    def dashboard():
        """Dashboard page"""
        return render_template('dashboard.html')
    
    @app.route('/history')
    def history():
        """History page"""
        return render_template('history.html')
    
    @app.route('/api/predict', methods=['POST'])
    def make_prediction():
        """API endpoint for predictions"""
        try:
            data = request.json
            
            # Generate student ID if not provided
            if not data.get('student_id'):
                data['student_id'] = f"STU{datetime.now().strftime('%Y%m%d%H%M%S')}"
            
            # Add student to database
            db.add_student(data)
            
            # Prepare data for prediction
            df = pd.DataFrame([data])
            
            # Preprocess
            X, _ = preprocessor.preprocess(df, fit=False)
            
            # Predict
            prediction_idx = model.predict(X)[0]
            confidence = float(max(model.predict_proba(X)[0]))
            
            # Get class name
            predicted_class = CLASS_NAMES[prediction_idx] if prediction_idx < len(CLASS_NAMES) else str(prediction_idx)
            
            # Save prediction
            db.add_prediction(data['student_id'], predicted_class, confidence)
            
            # Check if intervention needed
            intervention_needed = predicted_class in ['Failing', 'Below Average']
            if intervention_needed:
                db.add_intervention(
                    data['student_id'],
                    'Academic Intervention',
                    f'Student predicted as {predicted_class} with {confidence:.2%} confidence.'
                )
            
            return jsonify({
                'success': True,
                'student_id': data['student_id'],
                'prediction': predicted_class,
                'confidence': confidence,
                'intervention_needed': intervention_needed
            })
            
        except Exception as e:
            return jsonify({'success': False, 'error': str(e)}), 400
    
    @app.route('/api/stats')
    def get_stats():
        """Get statistics"""
        stats = db.get_statistics()
        # Convert tuple to dict for JSON
        stats['class_distribution'] = [{'class': c, 'count': count} for c, count in stats.get('class_distribution', [])]
        return jsonify(stats)
    
    @app.route('/api/predictions/recent')
    def get_recent_predictions():
        """Get recent predictions"""
        df = db.get_predictions()
        if df.empty:
            return jsonify([])
        return jsonify(df.head(20).to_dict('records'))
    
    @app.route('/api/students/risk')
    def get_risk_students():
        """Get at-risk students"""
        df = db.get_risk_students()
        if df.empty:
            return jsonify([])
        return jsonify(df.to_dict('records'))
    
    @app.route('/api/predictions/history')
    def get_history():
        """Get full prediction history"""
        df = db.get_predictions()
        if df.empty:
            return jsonify([])
        return jsonify(df.to_dict('records'))
    
    @app.route('/api/export')
    def export_predictions():
        """Export predictions to CSV"""
        df = db.get_predictions()
        if not df.empty:
            os.makedirs('reports', exist_ok=True)
            filename = f'reports/predictions_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
            df.to_csv(filename, index=False)
            return send_file(filename, as_attachment=True)
        return jsonify({'error': 'No data to export'}), 404