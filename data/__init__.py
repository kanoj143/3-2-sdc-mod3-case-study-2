# Data package initialization
import os

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_ANSWERS_DIR = os.path.join(DATA_DIR, 'sample_answers')
ANSWER_KEYS_DIR = os.path.join(DATA_DIR, 'answer_keys')

# Create directories if they don't exist
os.makedirs(SAMPLE_ANSWERS_DIR, exist_ok=True)
os.makedirs(ANSWER_KEYS_DIR, exist_ok=True)