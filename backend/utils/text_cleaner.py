import re
import nltk
from nltk.corpus import words

class TextCleaner:
    def __init__(self):
        # Download words corpus if not available
        try:
            self.english_words = set(words.words())
        except:
            nltk.download('words')
            self.english_words = set(words.words())
    
    def clean_text(self, text):
        """
        Comprehensive text cleaning
        """
        # Remove extra whitespaces
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s.,!?-]', '', text)
        
        # Fix common OCR errors
        text = self.fix_ocr_errors(text)
        
        # Correct spelling (basic)
        text = self.basic_spell_check(text)
        
        return text.strip()
    
    def fix_ocr_errors(self, text):
        """
        Fix common OCR errors while preserving important characters
        """
        # Common structural OCR substitutions
        # We avoid '0'->'O', '1'->'I' etc. globally as it breaks numbers
        substitutions = {
            'cl': 'd',
            'rn': 'm',
            'vv': 'w',
            '|': 'I',
            'l1': 'll'
        }
        
        for wrong, correct in substitutions.items():
            text = text.replace(wrong, correct)
        
        return text

    
    def basic_spell_check(self, text):
        """
        Basic spell checking (simple version)
        """
        words_list = text.split()
        corrected_words = []
        
        for word in words_list:
            # Skip short words and numbers
            if len(word) <= 2 or word.isdigit():
                corrected_words.append(word)
                continue
            
            # Check if word is in dictionary
            if word.lower() not in self.english_words:
                # For simplicity, we'll keep the word as is
                # In production, you might want to use a proper spell checker
                pass
            
            corrected_words.append(word)
        
        return ' '.join(corrected_words)
    
    def extract_sentences(self, text):
        """
        Extract sentences from text
        """
        sentences = nltk.sent_tokenize(text)
        return [s.strip() for s in sentences if s.strip()]