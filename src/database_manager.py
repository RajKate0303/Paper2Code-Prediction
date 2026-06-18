# src/database_manager.py
import sqlite3
import pandas as pd
from datetime import datetime
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DatabaseManager:
    """Manage database operations for predictions and records"""
    
    def __init__(self, db_path='data/database/predictions.db'):
        # Ensure directory exists
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.db_path = db_path
        self._create_tables()
    
    def _create_tables(self):
        """Create database tables if they don't exist"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Students table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS students (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT UNIQUE,
                name TEXT,
                age INTEGER,
                gender TEXT,
                family_income TEXT,
                parent_education TEXT,
                previous_gpa REAL,
                study_hours REAL,
                attendance_rate REAL,
                sleep_hours REAL,
                motivation_level INTEGER,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Predictions table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT,
                prediction TEXT,
                confidence REAL,
                prediction_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                model_version TEXT,
                FOREIGN KEY (student_id) REFERENCES students(student_id)
            )
        ''')
        
        # Interventions table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS interventions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT,
                intervention_type TEXT,
                description TEXT,
                date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                status TEXT,
                FOREIGN KEY (student_id) REFERENCES students(student_id)
            )
        ''')
        
        conn.commit()
        conn.close()
        logger.info("✅ Database tables created successfully")
    
    def add_student(self, student_data):
        """Add a new student record"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            cursor.execute('''
                INSERT OR REPLACE INTO students (
                    student_id, name, age, gender, family_income, 
                    parent_education, previous_gpa, study_hours, 
                    attendance_rate, sleep_hours, motivation_level
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                student_data.get('student_id'),
                student_data.get('name'),
                student_data.get('age'),
                student_data.get('gender'),
                student_data.get('family_income', 'Medium'),
                student_data.get('parent_education', 'College'),
                student_data.get('previous_gpa'),
                student_data.get('study_hours'),
                student_data.get('attendance_rate', 90),
                student_data.get('sleep_hours', 7),
                student_data.get('motivation_level', 3)
            ))
            conn.commit()
            logger.info(f"✅ Student {student_data.get('student_id')} added")
            return True
        except Exception as e:
            logger.error(f"❌ Error adding student: {e}")
            return False
        finally:
            conn.close()
    
    def add_prediction(self, student_id, prediction, confidence, model_version='v1.0'):
        """Save a prediction record"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            cursor.execute('''
                INSERT INTO predictions (
                    student_id, prediction, confidence, model_version
                ) VALUES (?, ?, ?, ?)
            ''', (student_id, prediction, confidence, model_version))
            conn.commit()
            logger.info(f"✅ Prediction saved for {student_id}")
            return True
        except Exception as e:
            logger.error(f"❌ Error saving prediction: {e}")
            return False
        finally:
            conn.close()
    
    def add_intervention(self, student_id, intervention_type, description, status='Pending'):
        """Add an intervention record"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            cursor.execute('''
                INSERT INTO interventions (
                    student_id, intervention_type, description, status
                ) VALUES (?, ?, ?, ?)
            ''', (student_id, intervention_type, description, status))
            conn.commit()
            logger.info(f"✅ Intervention added for {student_id}")
            return True
        except Exception as e:
            logger.error(f"❌ Error adding intervention: {e}")
            return False
        finally:
            conn.close()
    
    def get_all_students(self):
        """Get all student records"""
        conn = sqlite3.connect(self.db_path)
        df = pd.read_sql_query("SELECT * FROM students", conn)
        conn.close()
        return df
    
    def get_predictions(self, student_id=None):
        """Get predictions for a specific student or all"""
        conn = sqlite3.connect(self.db_path)
        if student_id:
            df = pd.read_sql_query(
                "SELECT * FROM predictions WHERE student_id = ? ORDER BY prediction_date DESC", 
                conn, params=(student_id,)
            )
        else:
            df = pd.read_sql_query("SELECT * FROM predictions ORDER BY prediction_date DESC", conn)
        conn.close()
        return df
    
    def get_risk_students(self):
        """Get students at risk"""
        conn = sqlite3.connect(self.db_path)
        df = pd.read_sql_query('''
            SELECT s.*, p.prediction, p.confidence, p.prediction_date
            FROM students s 
            JOIN predictions p ON s.student_id = p.student_id 
            WHERE p.prediction IN ('Failing', 'Below Average')
            ORDER BY p.confidence DESC
        ''', conn)
        conn.close()
        return df
    
    def get_statistics(self):
        """Get database statistics"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        stats = {}
        
        cursor.execute("SELECT COUNT(*) FROM students")
        stats['total_students'] = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM predictions")
        stats['total_predictions'] = cursor.fetchone()[0]
        
        cursor.execute('''
            SELECT prediction, COUNT(*) 
            FROM predictions 
            GROUP BY prediction
        ''')
        stats['class_distribution'] = cursor.fetchall()
        
        cursor.execute('''
            SELECT COUNT(*) 
            FROM predictions 
            WHERE prediction IN ('Failing', 'Below Average')
        ''')
        stats['at_risk'] = cursor.fetchone()[0]
        
        conn.close()
        return stats
    
    def export_to_csv(self, table_name, filename):
        """Export table to CSV"""
        conn = sqlite3.connect(self.db_path)
        df = pd.read_sql_query(f"SELECT * FROM {table_name}", conn)
        df.to_csv(filename, index=False)
        conn.close()
        logger.info(f"✅ Exported {table_name} to {filename}")
        return filename