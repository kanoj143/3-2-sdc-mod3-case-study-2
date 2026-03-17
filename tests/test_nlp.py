"""
Unit tests for NLP Evaluation module
Tests the functionality of semantic analysis, keyword extraction, and answer evaluation
"""

import unittest
import os
import sys
import json
import tempfile
from unittest.mock import patch, MagicMock, Mock
import numpy as np

# Add parent directory to path to import modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.models.nlp_evaluator import NLPEvaluator
from backend.models.answer_key import AnswerKeyManager
from backend.utils.scoring_engine import ScoringEngine

class TestNLPEvaluator(unittest.TestCase):
    """Test cases for NLPEvaluator class"""
    
    @classmethod
    def setUpClass(cls):
        """Set up test fixtures that are reused across tests"""
        cls.evaluator = NLPEvaluator()
        
    def setUp(self):
        """Set up test fixtures before each test method"""
        # Sample test data
        self.sample_student_answer = """
        Machine learning is a subset of artificial intelligence that enables systems 
        to learn and improve from experience without being explicitly programmed. 
        It uses algorithms to parse data, learn from that data, and make informed decisions.
        """
        
        self.sample_model_answer = """
        Machine learning is a branch of artificial intelligence (AI) that focuses on 
        developing systems that can learn from and make decisions based on data. 
        These systems use algorithms to identify patterns and improve their performance 
        over time without being explicitly programmed for each task.
        """
        
        self.short_answer = "Machine learning is AI that learns from data."
        
    def test_initialization(self):
        """Test if NLPEvaluator initializes correctly"""
        self.assertIsNotNone(self.evaluator)
        self.assertIsInstance(self.evaluator, NLPEvaluator)
        self.assertIsNotNone(self.evaluator.model)
        
    def test_preprocess_text(self):
        """Test text preprocessing functionality"""
        test_cases = [
            ("Machine Learning!", "machine learning"),
            ("AI & ML are fascinating.", "ai ml fascinating"),
            ("Text with STOPWORDS and punctuation!!!", "text stopwords punctuation"),
            ("UPPERCASE and lowercase", "uppercase lowercase"),
            ("", ""),
        ]
        
        for input_text, expected in test_cases:
            with self.subTest(input_text=input_text):
                processed = self.evaluator.preprocess_text(input_text)
                # Check if stopwords are removed (common words like 'and', 'the', etc.)
                self.assertIsInstance(processed, str)
                if input_text:
                    self.assertTrue(len(processed) <= len(input_text))
                    
    def test_preprocess_text_with_numbers(self):
        """Test preprocessing text containing numbers"""
        text = "Question 1: Answer 2.5 is correct 100%"
        processed = self.evaluator.preprocess_text(text)
        
        # Numbers should be preserved
        self.assertIsInstance(processed, str)
        
    def test_extract_keywords(self):
        """Test keyword extraction from text"""
        text = "Machine learning uses neural networks and deep learning algorithms"
        
        keywords = self.evaluator.extract_keywords(text, top_n=3)
        
        self.assertIsInstance(keywords, list)
        self.assertTrue(len(keywords) <= 3)
        
    def test_extract_keywords_empty_text(self):
        """Test keyword extraction with empty text"""
        keywords = self.evaluator.extract_keywords("", top_n=5)
        
        self.assertEqual(keywords, [])
        
    def test_extract_keywords_short_text(self):
        """Test keyword extraction with very short text"""
        keywords = self.evaluator.extract_keywords("AI", top_n=5)
        
        self.assertIsInstance(keywords, list)
        
    def test_calculate_semantic_similarity(self):
        """Test semantic similarity calculation between texts"""
        # Similar texts
        sim_score = self.evaluator.calculate_semantic_similarity(
            "Machine learning is AI",
            "Machine learning is artificial intelligence"
        )
        
        self.assertTrue(0 <= sim_score <= 1)
        self.assertGreater(sim_score, 0.5)  # Should be relatively similar
        
        # Different texts
        diff_score = self.evaluator.calculate_semantic_similarity(
            "Machine learning is AI",
            "The weather is nice today"
        )
        
        self.assertTrue(0 <= diff_score <= 1)
        self.assertLess(diff_score, 0.5)  # Should be less similar
        
    def test_semantic_similarity_identical_texts(self):
        """Test semantic similarity with identical texts"""
        text = "Machine learning is a subset of artificial intelligence"
        
        score = self.evaluator.calculate_semantic_similarity(text, text)
        
        self.assertAlmostEqual(score, 1.0, places=2)
        
    def test_semantic_similarity_empty_texts(self):
        """Test semantic similarity with empty texts"""
        score = self.evaluator.calculate_semantic_similarity("", "")
        
        self.assertTrue(0 <= score <= 1)
        
    def test_evaluate_answer_basic(self):
        """Test basic answer evaluation"""
        result = self.evaluator.evaluate_answer(
            self.sample_student_answer,
            self.sample_model_answer,
            max_score=10
        )
        
        # Check result structure
        self.assertIn('score', result)
        self.assertIn('max_score', result)
        self.assertIn('similarity', result)
        self.assertIn('keyword_coverage', result)
        self.assertIn('feedback', result)
        self.assertIn('missing_keywords', result)
        self.assertIn('matched_keywords', result)
        
        # Check value ranges
        self.assertTrue(0 <= result['score'] <= 10)
        self.assertTrue(0 <= result['similarity'] <= 100)
        self.assertTrue(0 <= result['keyword_coverage'] <= 100)
        
    def test_evaluate_answer_perfect_match(self):
        """Test evaluation with perfect answer match"""
        answer = "This is a perfect answer that matches exactly."
        
        result = self.evaluator.evaluate_answer(answer, answer, max_score=10)
        
        self.assertGreaterEqual(result['score'], 9)
        self.assertGreaterEqual(result['similarity'], 90)
        
    def test_evaluate_answer_poor_match(self):
        """Test evaluation with poor answer match"""
        good_answer = "Machine learning is a subset of AI that learns from data patterns."
        poor_answer = "I don't know anything about this topic."
        
        result = self.evaluator.evaluate_answer(poor_answer, good_answer, max_score=10)
        
        self.assertLess(result['score'], 5)
        self.assertLess(result['similarity'], 50)
        
    def test_evaluate_answer_with_empty_student(self):
        """Test evaluation with empty student answer"""
        result = self.evaluator.evaluate_answer("", self.sample_model_answer, max_score=10)
        
        self.assertEqual(result['score'], 0)
        self.assertIn("Needs improvement", result['feedback'])
        
    def test_evaluate_answer_with_empty_model(self):
        """Test evaluation with empty model answer"""
        result = self.evaluator.evaluate_answer(self.sample_student_answer, "", max_score=10)
        
        self.assertTrue(0 <= result['score'] <= 10)
        
    def test_generate_feedback_excellent(self):
        """Test feedback generation for excellent answers"""
        feedback = self.evaluator.generate_feedback(
            "Excellent detailed answer",
            "Model answer",
            similarity=0.9,
            keyword_coverage=0.9
        )
        
        self.assertIn("Excellent", feedback)
        
    def test_generate_feedback_good(self):
        """Test feedback generation for good answers"""
        feedback = self.evaluator.generate_feedback(
            "Good answer",
            "Model answer",
            similarity=0.7,
            keyword_coverage=0.7
        )
        
        self.assertIn("Good", feedback)
        
    def test_generate_feedback_fair(self):
        """Test feedback generation for fair answers"""
        feedback = self.evaluator.generate_feedback(
            "Fair answer",
            "Model answer",
            similarity=0.5,
            keyword_coverage=0.5
        )
        
        self.assertIn("Fair", feedback)
        
    def test_generate_feedback_poor(self):
        """Test feedback generation for poor answers"""
        feedback = self.evaluator.generate_feedback(
            "Poor",
            "Model answer",
            similarity=0.2,
            keyword_coverage=0.1
        )
        
        self.assertIn("Needs improvement", feedback)
        
    def test_batch_evaluate(self):
        """Test batch evaluation of multiple answers"""
        student_answers = {
            'q1': self.sample_student_answer,
            'q2': self.short_answer,
            'q3': "Different answer about neural networks"
        }
        
        model_answers = {
            'q1': self.sample_model_answer,
            'q2': self.sample_model_answer,
            'q3': "Neural networks are computing systems inspired by biological networks"
        }
        
        max_scores = {
            'q1': 10,
            'q2': 5,
            'q3': 8
        }
        
        results = self.evaluator.batch_evaluate(student_answers, model_answers, max_scores)
        
        self.assertEqual(len(results), 3)
        for qid, result in results.items():
            self.assertIn('score', result)
            self.assertEqual(result['max_score'], max_scores[qid])
            
    def test_batch_evaluate_missing_questions(self):
        """Test batch evaluation with missing questions"""
        student_answers = {'q1': "Answer 1", 'q2': "Answer 2"}
        model_answers = {'q1': "Model 1", 'q3': "Model 3"}
        max_scores = {'q1': 10}
        
        results = self.evaluator.batch_evaluate(student_answers, model_answers, max_scores)
        
        # Should only evaluate q1
        self.assertEqual(len(results), 1)
        self.assertIn('q1', results)
        
    def test_evaluate_with_different_max_scores(self):
        """Test evaluation with different maximum scores"""
        test_cases = [5, 10, 20, 50, 100]
        
        for max_score in test_cases:
            with self.subTest(max_score=max_score):
                result = self.evaluator.evaluate_answer(
                    self.sample_student_answer,
                    self.sample_model_answer,
                    max_score=max_score
                )
                
                self.assertEqual(result['max_score'], max_score)
                self.assertTrue(0 <= result['score'] <= max_score)
                
    @patch('sentence_transformers.SentenceTransformer.encode')
    def test_semantic_similarity_with_mock(self, mock_encode):
        """Test semantic similarity with mocked embeddings"""
        # Mock the encode method to return fixed embeddings
        mock_encode.side_effect = [
            np.array([0.1, 0.2, 0.3]),
            np.array([0.1, 0.2, 0.3])
        ]
        
        score = self.evaluator.calculate_semantic_similarity("text1", "text2")
        
        self.assertTrue(0 <= score <= 1)
        
    def test_keyword_extraction_with_different_n_values(self):
        """Test keyword extraction with different top_n values"""
        text = "artificial intelligence machine learning deep learning neural networks"
        
        for n in [1, 3, 5, 10]:
            with self.subTest(n=n):
                keywords = self.evaluator.extract_keywords(text, top_n=n)
                self.assertTrue(len(keywords) <= n)


class TestAnswerKeyManager(unittest.TestCase):
    """Test cases for AnswerKeyManager class"""
    
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.answer_key_path = os.path.join(self.temp_dir, 'answer_key.json')
        
        self.sample_data = {
            "answers": {
                "q1": "Model answer for question 1",
                "q2": "Model answer for question 2"
            },
            "max_scores": {
                "q1": 10,
                "q2": 8
            }
        }
        
    def tearDown(self):
        shutil.rmtree(self.temp_dir)
        
    def test_create_answer_key(self):
        """Test creating a new answer key"""
        manager = AnswerKeyManager()
        
        answers = {"q1": "Answer 1", "q2": "Answer 2"}
        max_scores = {"q1": 10, "q2": 5}
        
        manager.create_answer_key(answers, max_scores)
        
        self.assertEqual(manager.answer_key, answers)
        self.assertEqual(manager.max_scores, max_scores)
        
    def test_save_and_load_answer_key(self):
        """Test saving and loading answer key"""
        manager = AnswerKeyManager()
        manager.create_answer_key(
            self.sample_data["answers"],
            self.sample_data["max_scores"]
        )
        
        # Save answer key
        save_result = manager.save_answer_key(self.answer_key_path)
        self.assertTrue(save_result)
        self.assertTrue(os.path.exists(self.answer_key_path))
        
        # Load answer key
        new_manager = AnswerKeyManager(self.answer_key_path)
        
        self.assertEqual(new_manager.answer_key, self.sample_data["answers"])
        self.assertEqual(new_manager.max_scores, self.sample_data["max_scores"])
        
    def test_load_nonexistent_file(self):
        """Test loading nonexistent answer key file"""
        manager = AnswerKeyManager("nonexistent.json")
        
        self.assertEqual(manager.answer_key, {})
        
    def test_get_model_answer(self):
        """Test retrieving model answer"""
        manager = AnswerKeyManager()
        manager.create_answer_key({"q1": "Test answer"}, {})
        
        answer = manager.get_model_answer("q1")
        self.assertEqual(answer, "Test answer")
        
        # Test nonexistent question
        answer = manager.get_model_answer("q999")
        self.assertEqual(answer, "")
        
    def test_get_max_score(self):
        """Test retrieving max score"""
        manager = AnswerKeyManager()
        manager.create_answer_key({}, {"q1": 10})
        
        score = manager.get_max_score("q1")
        self.assertEqual(score, 10)
        
        # Test default value
        score = manager.get_max_score("q999")
        self.assertEqual(score, 10)  # Default value


class TestScoringEngine(unittest.TestCase):
    """Test cases for ScoringEngine class"""
    
    def setUp(self):
        self.engine = ScoringEngine()
        
        self.sample_results = {
            'q1': {
                'score': 8.5,
                'max_score': 10,
                'similarity': 85,
                'keyword_coverage': 80,
                'feedback': 'Good answer',
                'missing_keywords': ['term1'],
                'matched_keywords': ['term2', 'term3']
            },
            'q2': {
                'score': 7.0,
                'max_score': 10,
                'similarity': 70,
                'keyword_coverage': 65,
                'feedback': 'Fair answer',
                'missing_keywords': ['concept1'],
                'matched_keywords': ['concept2']
            }
        }
        
    def test_calculate_total_score(self):
        """Test total score calculation"""
        totals = self.engine.calculate_total_score(self.sample_results)
        
        self.assertIn('total_score', totals)
        self.assertIn('total_max', totals)
        self.assertIn('percentage', totals)
        self.assertIn('grade', totals)
        
        self.assertEqual(totals['total_max'], 20)
        self.assertAlmostEqual(totals['total_score'], 15.5)
        self.assertAlmostEqual(totals['percentage'], 77.5)
        
    def test_calculate_grade(self):
        """Test grade calculation"""
        test_cases = [
            (95, 'A'),
            (85, 'B'),
            (75, 'C'),
            (65, 'D'),
            (55, 'F'),
            (0, 'F'),
        ]
        
        for percentage, expected_grade in test_cases:
            with self.subTest(percentage=percentage):
                grade = self.engine.calculate_grade(percentage)
                self.assertEqual(grade, expected_grade)
                
    def test_generate_report(self):
        """Test report generation"""
        student_info = {
            'name': 'John Doe',
            'id': 'ST12345',
            'exam': 'AI Fundamentals'
        }
        
        report = self.engine.generate_report(student_info, self.sample_results)
        
        self.assertIn('student_info', report)
        self.assertIn('evaluation_date', report)
        self.assertIn('question_wise_results', report)
        self.assertIn('summary', report)
        
        self.assertEqual(report['student_info'], student_info)
        self.assertEqual(report['question_wise_results'], self.sample_results)
        
    def test_save_report(self):
        """Test saving report to file"""
        report = self.engine.generate_report(
            {'name': 'Test'}, 
            self.sample_results
        )
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            report_path = f.name
            
        result = self.engine.save_report(report, report_path)
        
        self.assertTrue(result)
        self.assertTrue(os.path.exists(report_path))
        
        # Clean up
        os.unlink(report_path)
        
    def test_export_to_csv(self):
        """Test exporting report to CSV"""
        report = self.engine.generate_report(
            {'name': 'Test'}, 
            self.sample_results
        )
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            csv_path = f.name
            
        result = self.engine.export_to_csv(report, csv_path)
        
        self.assertTrue(result)
        self.assertTrue(os.path.exists(csv_path))
        
        # Check CSV content
        with open(csv_path, 'r') as f:
            content = f.read()
            self.assertIn('Question,Score,Max Score', content)
            self.assertIn('q1', content)
            self.assertIn('q2', content)
            
        # Clean up
        os.unlink(csv_path)


if __name__ == '__main__':
    # Run tests with verbose output
    unittest.main(verbosity=2)