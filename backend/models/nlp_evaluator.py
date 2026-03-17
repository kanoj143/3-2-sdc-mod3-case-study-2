import nltk
import re
import numpy as np

class NLPEvaluator:
    def __init__(self):
        # Lazy import of heavyweight dependencies
        try:
            from sentence_transformers import SentenceTransformer, util
            self.model = SentenceTransformer('all-MiniLM-L6-v2')
            self.util = util
        except ImportError:
            print("Error: sentence_transformers not installed. Semantic evaluation will fail.")
            self.model = None
            self.util = None
            
        try:
            from nltk.corpus import stopwords
            from nltk.tokenize import word_tokenize
            self.word_tokenize = word_tokenize
            
            # Download required NLTK data
            nltk.download('punkt', quiet=True)
            nltk.download('stopwords', quiet=True)
            nltk.download('averaged_perceptron_tagger', quiet=True)
            self.stop_words = set(stopwords.words('english'))
        except ImportError:
            print("Error: nltk not installed. Text processing will fail.")
            self.stop_words = set()
            self.word_tokenize = lambda x: x.split()

        
    def preprocess_text(self, text):
        """
        Preprocess text for evaluation
        """
        # Convert to lowercase
        text = text.lower()
        
        # Remove special characters
        text = re.sub(r'[^\w\s]', '', text)
        
        # Tokenize
        tokens = self.word_tokenize(text)
        
        # Remove stopwords
        tokens = [token for token in tokens if token not in self.stop_words]
        
        return ' '.join(tokens)
    
    def extract_keywords(self, text, top_n=5):
        """
        Extract key phrases from text
        """
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            vectorizer = TfidfVectorizer(max_features=top_n, stop_words='english')
            tfidf_matrix = vectorizer.fit_transform([text])
            feature_names = vectorizer.get_feature_names_out()
            
            # Get top keywords
            scores = tfidf_matrix.toarray()[0]
            top_indices = scores.argsort()[-top_n:][::-1]
            
            keywords = [feature_names[i] for i in top_indices if scores[i] > 0]
            return keywords
        except Exception as e:
            print(f"Keyword extraction error: {e}")
            return []
    
    def calculate_semantic_similarity(self, student_answer, model_answer):
        """
        Calculate semantic similarity between answers
        """
        if self.model is None or self.util is None:
            # Fallback if sentence_transformers is missing
            return 0.5
            
        # Encode answers
        student_embedding = self.model.encode(student_answer, convert_to_tensor=True)
        model_embedding = self.model.encode(model_answer, convert_to_tensor=True)
        
        # Calculate cosine similarity
        similarity_score = self.util.pytorch_cos_sim(student_embedding, model_embedding)
        
        return float(similarity_score[0][0])

    
    def evaluate_answer(self, student_answer, model_answer, max_score=10):
        """
        Evaluate student answer against model answer
        """
        # Preprocess texts
        student_processed = self.preprocess_text(student_answer)
        model_processed = self.preprocess_text(model_answer)
        
        # Calculate semantic similarity
        similarity = self.calculate_semantic_similarity(student_processed, model_processed)
        
        # Extract keywords from both answers
        student_keywords = set(self.extract_keywords(student_processed))
        model_keywords = set(self.extract_keywords(model_processed))
        
        # Calculate keyword coverage
        if model_keywords:
            keyword_coverage = len(student_keywords.intersection(model_keywords)) / len(model_keywords)
        else:
            keyword_coverage = 0
        
        # Calculate length ratio (penalize very short answers)
        student_len = len(student_processed.split())
        model_len = len(model_processed.split())
        length_ratio = min(student_len / max(model_len, 1), 1.5)  # Cap at 1.5
        
        # Combine scores (weighted average)
        semantic_weight = 0.6
        keyword_weight = 0.3
        length_weight = 0.1
        
        final_score = (similarity * semantic_weight + 
                      keyword_coverage * keyword_weight + 
                      min(length_ratio, 1.0) * length_weight)
        
        # Scale to max_score
        scaled_score = final_score * max_score
        
        # Prepare feedback
        feedback = self.generate_feedback(student_answer, model_answer, 
                                         similarity, keyword_coverage)
        
        return {
            'score': round(scaled_score, 2),
            'max_score': max_score,
            'similarity': round(similarity * 100, 2),
            'keyword_coverage': round(keyword_coverage * 100, 2),
            'feedback': feedback,
            'missing_keywords': list(model_keywords - student_keywords),
            'matched_keywords': list(student_keywords.intersection(model_keywords))
        }
    
    def generate_feedback(self, student_answer, model_answer, similarity, keyword_coverage):
        """
        Generate feedback based on evaluation
        """
        feedback = []
        
        if similarity > 0.8:
            feedback.append("Excellent understanding of the concept!")
        elif similarity > 0.6:
            feedback.append("Good understanding, but could be more precise.")
        elif similarity > 0.4:
            feedback.append("Fair attempt, but missing some key points.")
        else:
            feedback.append("Needs improvement. Review the core concepts.")
        
        if keyword_coverage < 0.5:
            feedback.append("Consider including more key terminology.")
        
        if len(student_answer.split()) < len(model_answer.split()) * 0.5:
            feedback.append("Your answer is quite brief. Elaborate more.")
        
        return ' '.join(feedback)
    
    def batch_evaluate(self, student_answers, model_answers, max_scores):
        """
        Evaluate multiple answers
        """
        results = {}
        for qid, student_answer in student_answers.items():
            if qid in model_answers:
                results[qid] = self.evaluate_answer(
                    student_answer, 
                    model_answers[qid], 
                    max_scores.get(qid, 10)
                )
        return results