"""
Integration tests for the AI Exam Evaluation System
"""

import unittest
import os
import sys
import json
import tempfile
from unittest.mock import patch, MagicMock

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.app import app
from backend.models.handwriting_recognition import HandwritingRecognizer
from backend.models.nlp_evaluator import NLPEvaluator
from backend.models.answer_key import AnswerKeyManager
from backend.utils.scoring_engine import ScoringEngine

class TestIntegration(unittest.TestCase):
    def setUp(self):
        """Set up test fixtures"""
        self.app = app.test_client()
        self.app.testing = True
        
        # Create temporary directories
        self.temp_dir = tempfile.mkdtemp()
        self.uploads_dir = os.path.join(self.temp_dir, 'uploads')
        self.reports_dir = os.path.join(self.temp_dir, 'reports')
        os.makedirs(self.uploads_dir, exist_ok=True)
        os.makedirs(self.reports_dir, exist_ok=True)
        
        # Sample test data
        self.sample_answer_key = {
            "answers": {
                "q1": "Machine learning is a subset of AI that enables systems to learn from data."
            },
            "max_scores": {
                "q1": 10
            }
        }
        
    def test_full_evaluation_pipeline(self):
        """Test the complete evaluation pipeline"""
        # Create answer key
        answer_key_path = os.path.join(self.temp_dir, 'test_answer_key.json')
        with open(answer_key_path, 'w') as f:
            json.dump(self.sample_answer_key, f)
        
        # Initialize components
        recognizer = HandwritingRecognizer()
        evaluator = NLPEvaluator()
        answer_key_manager = AnswerKeyManager(answer_key_path)
        scoring_engine = ScoringEngine()
        
        # Mock image processing and text extraction
        with patch.object(recognizer, 'extract_text') as mock_extract:
            mock_extract.return_value = "Machine learning is AI that learns from data."
            
            # Extract text (mocked)
            extracted_text = recognizer.extract_text("fake_path.jpg")
            
            # Evaluate answer
            model_answer = answer_key_manager.get_model_answer('q1')
            max_score = answer_key_manager.get_max_score('q1')
            
            evaluation_result = evaluator.evaluate_answer(
                extracted_text, 
                model_answer, 
                max_score
            )
            
            # Generate report
            report = scoring_engine.generate_report(
                {'name': 'Test Student', 'id': '001'},
                {'q1': evaluation_result}
            )
            
            # Assertions
            self.assertIsNotNone(evaluation_result)
            self.assertIn('score', evaluation_result)
            self.assertIn('feedback', evaluation_result)
            self.assertIn('summary', report)
            
    def test_api_endpoints(self):
        """Test API endpoints"""
        # Test health check
        response = self.app.get('/health')
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertEqual(data['status'], 'healthy')
        
        # Test answer key creation
        response = self.app.post('/create-answer-key', 
                                 json=self.sample_answer_key,
                                 content_type='application/json')
        self.assertEqual(response.status_code, 200)
        
    def tearDown(self):
        """Clean up test fixtures"""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

if __name__ == '__main__':
    unittest.main()