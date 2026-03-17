import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    # Flask configuration
    SECRET_KEY = os.getenv('SECRET_KEY', 'dev-secret-key-change-in-production')
    DEBUG = os.getenv('DEBUG', 'True').lower() == 'true'
    
    # File upload configuration
    UPLOAD_FOLDER = 'backend/uploads'
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'pdf'}
    
    # Tesseract configuration (update this path)
    TESSERACT_CMD = os.getenv('TESSERACT_CMD', r'C:\Program Files\Tesseract-OCR\tesseract.exe')
    
    # Model configuration
    SEMANTIC_MODEL_NAME = 'all-MiniLM-L6-v2'
    
    # Scoring weights
    SEMANTIC_WEIGHT = 0.6
    KEYWORD_WEIGHT = 0.3
    LENGTH_WEIGHT = 0.1
    
class DevelopmentConfig(Config):
    DEBUG = True
    
class ProductionConfig(Config):
    DEBUG = False
    SECRET_KEY = os.getenv('SECRET_KEY', os.urandom(24).hex())
    
class TestingConfig(Config):
    TESTING = True
    DEBUG = True