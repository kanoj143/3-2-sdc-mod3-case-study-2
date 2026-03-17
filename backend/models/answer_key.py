import json
import os

class AnswerKeyManager:
    def __init__(self, answer_key_path=None):
        self.answer_key_path = answer_key_path
        self.answer_key = {}
        
        if answer_key_path and os.path.exists(answer_key_path):
            self.load_answer_key(answer_key_path)
    
    def load_answer_key(self, file_path):
        """
        Load answer key from JSON file
        """
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
                self.answer_key = data.get('answers', {})
                self.max_scores = data.get('max_scores', {})
            return True
        except Exception as e:
            print(f"Error loading answer key: {str(e)}")
            return False
    
    def create_answer_key(self, questions_answers, max_scores=None):
        """
        Create a new answer key
        """
        self.answer_key = questions_answers
        if max_scores:
            self.max_scores = max_scores
        else:
            self.max_scores = {qid: 10 for qid in questions_answers.keys()}
    
    def save_answer_key(self, file_path):
        """
        Save answer key to JSON file
        """
        try:
            data = {
                'answers': self.answer_key,
                'max_scores': self.max_scores
            }
            with open(file_path, 'w') as f:
                json.dump(data, f, indent=4)
            return True
        except Exception as e:
            print(f"Error saving answer key: {str(e)}")
            return False
    
    def get_model_answer(self, question_id):
        """
        Get model answer for a specific question
        """
        return self.answer_key.get(question_id, "")
    
    def get_max_score(self, question_id):
        """
        Get maximum score for a specific question
        """
        return self.max_scores.get(question_id, 10)