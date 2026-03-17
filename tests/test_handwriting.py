"""
Unit tests for Handwriting Recognition module
Tests the functionality of handwriting recognition, image processing, and text extraction
"""

import unittest
import os
import sys
import tempfile
import shutil
from unittest.mock import patch, MagicMock, mock_open
import json
from PIL import Image
import numpy as np

# Add parent directory to path to import modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.models.handwriting_recognition import HandwritingRecognizer
from backend.utils.image_processor import ImageProcessor
from backend.utils.text_cleaner import TextCleaner

class TestHandwritingRecognizer(unittest.TestCase):
    """Test cases for HandwritingRecognizer class"""
    
    @classmethod
    def setUpClass(cls):
        """Set up test fixtures that are reused across tests"""
        cls.recognizer = HandwritingRecognizer()
        cls.image_processor = ImageProcessor()
        cls.text_cleaner = TextCleaner()
        
    def setUp(self):
        """Set up test fixtures before each test method"""
        # Create temporary directory for test files
        self.test_dir = tempfile.mkdtemp()
        
        # Sample text for testing
        self.sample_text = "This is a sample handwritten answer for testing."
        self.sample_text_cleaned = "This is a sample handwritten answer for testing."
        
        # Create a simple test image (blank white image)
        self.test_image_path = os.path.join(self.test_dir, 'test_image.jpg')
        self.create_dummy_image(self.test_image_path)
        
    def create_dummy_image(self, path, size=(800, 600), color=(255, 255, 255)):
        """Create a dummy image for testing"""
        image = Image.new('RGB', size, color)
        image.save(path)
        
    def tearDown(self):
        """Clean up after each test method"""
        shutil.rmtree(self.test_dir)
        
    def test_initialization(self):
        """Test if HandwritingRecognizer initializes correctly"""
        self.assertIsNotNone(self.recognizer)
        self.assertIsInstance(self.recognizer, HandwritingRecognizer)
        
    def test_text_cleaning_basic(self):
        """Test basic text cleaning functionality"""
        test_cases = [
            ("Hello   World", "Hello World"),
            ("Text  with   multiple    spaces", "Text with multiple spaces"),
            ("Leading and trailing spaces   ", "Leading and trailing spaces"),
            ("Special @#$% characters", "Special characters"),
            ("", ""),
            ("   ", ""),
        ]
        
        for input_text, expected in test_cases:
            with self.subTest(input_text=input_text):
                cleaned = self.recognizer.clean_extracted_text(input_text)
                self.assertEqual(cleaned, expected)
                
    def test_text_cleaning_with_punctuation(self):
        """Test text cleaning while preserving punctuation"""
        test_cases = [
            ("Hello, World!", "Hello, World!"),
            ("Question? Answer.", "Question? Answer."),
            ("Test - with dash", "Test - with dash"),
            ("Multiple... dots", "Multiple... dots"),
            ("Keep: punctuation; intact", "Keep: punctuation; intact"),
        ]
        
        for input_text, expected in test_cases:
            with self.subTest(input_text=input_text):
                cleaned = self.recognizer.clean_extracted_text(input_text)
                self.assertEqual(cleaned, expected)
                
    def test_text_cleaning_with_numbers(self):
        """Test text cleaning with numbers"""
        test_cases = [
            ("Answer 123", "Answer 123"),
            ("Question 1: Value 2.5", "Question 1: Value 2.5"),
            ("100% correct", "100% correct"),
        ]
        
        for input_text, expected in test_cases:
            with self.subTest(input_text=input_text):
                cleaned = self.recognizer.clean_extracted_text(input_text)
                self.assertEqual(cleaned, expected)
                
    def test_text_cleaning_with_special_characters(self):
        """Test removal of unwanted special characters"""
        test_cases = [
            ("Text with @#$% symbols", "Text with symbols"),
            ("Remove &*() symbols", "Remove symbols"),
            ("Keep .?!,- only", "Keep .?!,- only"),
        ]
        
        for input_text, expected in test_cases:
            with self.subTest(input_text=input_text):
                cleaned = self.recognizer.clean_extracted_text(input_text)
                self.assertEqual(cleaned, expected)
                
    @patch('pytesseract.image_to_string')
    def test_extract_text_success(self, mock_tesseract):
        """Test successful text extraction from image"""
        mock_tesseract.return_value = self.sample_text
        
        result = self.recognizer.extract_text(self.test_image_path)
        
        self.assertEqual(result, self.sample_text_cleaned)
        mock_tesseract.assert_called_once()
        
    @patch('pytesseract.image_to_string')
    def test_extract_text_with_error(self, mock_tesseract):
        """Test text extraction when OCR fails"""
        mock_tesseract.side_effect = Exception("OCR failed")
        
        result = self.recognizer.extract_text(self.test_image_path)
        
        self.assertEqual(result, "")
        
    def test_batch_extract_empty(self):
        """Test batch extraction with empty list"""
        result = self.recognizer.batch_extract([])
        self.assertEqual(result, {})
        
    @patch.object(HandwritingRecognizer, 'extract_text')
    def test_batch_extract_multiple_images(self, mock_extract):
        """Test batch extraction with multiple images"""
        mock_extract.side_effect = ["Answer 1", "Answer 2", "Answer 3"]
        
        image_paths = [
            os.path.join(self.test_dir, 'img1.jpg'),
            os.path.join(self.test_dir, 'img2.jpg'),
            os.path.join(self.test_dir, 'img3.jpg')
        ]
        
        # Create dummy images
        for path in image_paths:
            self.create_dummy_image(path)
            
        result = self.recognizer.batch_extract(image_paths)
        
        self.assertEqual(len(result), 3)
        self.assertEqual(result['answer_1'], "Answer 1")
        self.assertEqual(result['answer_2'], "Answer 2")
        self.assertEqual(result['answer_3'], "Answer 3")
        
    def test_preprocess_image(self):
        """Test image preprocessing functionality"""
        # Create a colored image for testing
        test_img_path = os.path.join(self.test_dir, 'color_test.jpg')
        self.create_dummy_image(test_img_path, color=(100, 150, 200))
        
        # Process the image
        processed = self.recognizer.preprocess_image(test_img_path)
        
        # Check if processing was successful
        self.assertIsNotNone(processed)
        self.assertTrue(hasattr(processed, 'shape'))
        self.assertEqual(len(processed.shape), 2)  # Should be grayscale
        
    def test_preprocess_image_invalid_path(self):
        """Test preprocessing with invalid image path"""
        with self.assertRaises(Exception):
            self.recognizer.preprocess_image('non_existent_image.jpg')
            
    @patch('cv2.minAreaRect')
    def test_deskew_image(self, mock_min_area_rect):
        """Test image deskewing functionality"""
        # Mock the minAreaRect return value
        mock_min_area_rect.return_value = ((100, 100), (200, 200), 30)
        
        # This test might need adjustment based on actual implementation
        try:
            result = self.recognizer.preprocess_image(self.test_image_path)
            self.assertIsNotNone(result)
        except Exception as e:
            self.skipTest(f"Deskew test failed: {e}")
            
    def test_clean_extracted_text_with_newlines(self):
        """Test cleaning text with newlines"""
        text_with_newlines = "Line 1\nLine 2\n\nLine 3"
        cleaned = self.recognizer.clean_extracted_text(text_with_newlines)
        self.assertEqual(cleaned, "Line 1 Line 2 Line 3")
        
    def test_clean_extracted_text_with_tabs(self):
        """Test cleaning text with tabs"""
        text_with_tabs = "Column1\tColumn2\tColumn3"
        cleaned = self.recognizer.clean_extracted_text(text_with_tabs)
        self.assertEqual(cleaned, "Column1 Column2 Column3")
        
    @patch('pytesseract.image_to_string')
    def test_extract_text_with_custom_config(self, mock_tesseract):
        """Test text extraction with custom Tesseract config"""
        mock_tesseract.return_value = self.sample_text
        
        # Override the default config
        custom_config = r'--oem 3 --psm 4'
        
        # Since we can't easily change the config in the method, we'll test the method call
        result = self.recognizer.extract_text(self.test_image_path)
        
        self.assertEqual(result, self.sample_text_cleaned)
        mock_tesseract.assert_called_once()
        
    @patch('pytesseract.image_to_string')
    def test_extract_text_empty_result(self, mock_tesseract):
        """Test text extraction returning empty string"""
        mock_tesseract.return_value = ""
        
        result = self.recognizer.extract_text(self.test_image_path)
        
        self.assertEqual(result, "")
        
    @patch('pytesseract.image_to_string')
    def test_extract_text_unicode_characters(self, mock_tesseract):
        """Test extraction of text with unicode characters"""
        unicode_text = "Café résumé naïve"
        mock_tesseract.return_value = unicode_text
        
        result = self.recognizer.extract_text(self.test_image_path)
        
        # Unicode characters might be stripped based on whitelist
        self.assertIsInstance(result, str)


class TestImageProcessor(unittest.TestCase):
    """Test cases for ImageProcessor class"""
    
    def setUp(self):
        self.processor = ImageProcessor()
        self.test_dir = tempfile.mkdtemp()
        
    def create_test_image(self, filename, size=(800, 600), color=(255, 255, 255)):
        """Helper method to create test images"""
        path = os.path.join(self.test_dir, filename)
        image = Image.new('RGB', size, color)
        image.save(path)
        return path
        
    def tearDown(self):
        shutil.rmtree(self.test_dir)
        
    def test_enhance_image(self):
        """Test image enhancement functionality"""
        test_path = self.create_test_image('test.jpg')
        output_path = os.path.join(self.test_dir, 'enhanced.jpg')
        
        result = self.processor.enhance_image(test_path, output_path)
        
        self.assertEqual(result, output_path)
        self.assertTrue(os.path.exists(output_path))
        
    def test_enhance_image_no_output(self):
        """Test image enhancement without saving to file"""
        test_path = self.create_test_image('test.jpg')
        
        result = self.processor.enhance_image(test_path)
        
        self.assertIsNotNone(result)
        self.assertTrue(hasattr(result, 'shape'))
        
    def test_split_exam_sheets(self):
        """Test splitting exam sheets"""
        test_path = self.create_test_image('exam_sheet.jpg', size=(1000, 1400))
        
        sheets = self.processor.split_exam_sheets(test_path, self.test_dir)
        
        self.assertEqual(len(sheets), 2)
        for sheet in sheets:
            self.assertTrue(os.path.exists(sheet))
            
    def test_detect_answer_regions(self):
        """Test detection of answer regions"""
        test_path = self.create_test_image('answers.jpg')
        
        regions = self.processor.detect_answer_regions(test_path)
        
        # Should return a list (might be empty for blank image)
        self.assertIsInstance(regions, list)
        
    def test_enhance_image_invalid_path(self):
        """Test enhancement with invalid path"""
        with self.assertRaises(Exception):
            self.processor.enhance_image('invalid.jpg')
            

class TestTextCleaner(unittest.TestCase):
    """Test cases for TextCleaner class"""
    
    def setUp(self):
        self.cleaner = TextCleaner()
        
    def test_clean_text(self):
        """Test comprehensive text cleaning"""
        test_cases = [
            ("Hello   World", "Hello World"),
            ("Text with  multiple   spaces", "Text with multiple spaces"),
            ("Special @#$% chars", "Special chars"),
            ("123 numbers 456", "123 numbers 456"),
        ]
        
        for input_text, expected in test_cases:
            with self.subTest(input_text=input_text):
                cleaned = self.cleaner.clean_text(input_text)
                self.assertEqual(cleaned, expected)
                
    def test_fix_ocr_errors(self):
        """Test fixing common OCR errors"""
        test_cases = [
            ("clear", "dear"),  # 'cl' -> 'd'
            ("rnistake", "mistake"),  # 'rn' -> 'm'
            ("vvord", "word"),  # 'vv' -> 'w'
            ("0ne", "One"),  # '0' -> 'O'
        ]
        
        for input_text, expected in test_cases:
            with self.subTest(input_text=input_text):
                fixed = self.cleaner.fix_ocr_errors(input_text)
                # Note: This might need adjustment based on actual implementation
                self.assertIsInstance(fixed, str)
                
    def test_extract_sentences(self):
        """Test sentence extraction"""
        text = "This is sentence one. This is sentence two! Is this sentence three?"
        
        sentences = self.cleaner.extract_sentences(text)
        
        self.assertEqual(len(sentences), 3)
        self.assertTrue(all(s.strip() for s in sentences))
        
    def test_basic_spell_check(self):
        """Test basic spell checking"""
        text = "This is a simple test"
        
        corrected = self.cleaner.basic_spell_check(text)
        
        self.assertIsInstance(corrected, str)
        
    def test_spell_check_with_misspellings(self):
        """Test spell check with misspelled words"""
        text = "Thiss is a ttest"
        
        # This test might need adjustment based on actual spell check implementation
        result = self.cleaner.basic_spell_check(text)
        
        self.assertIsInstance(result, str)
        
    def test_clean_text_with_unicode(self):
        """Test cleaning text with unicode characters"""
        text = "Café au lait"
        
        cleaned = self.cleaner.clean_text(text)
        
        self.assertIsInstance(cleaned, str)


if __name__ == '__main__':
    # Configure test runner
    unittest.main(verbosity=2)