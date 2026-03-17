#!/usr/bin/env python3
"""
AI-Powered Exam Paper Evaluation System
Main entry point for the application
"""

import os
import sys
import argparse
import logging
from backend import create_app
from config import DevelopmentConfig, ProductionConfig

def setup_logging(debug=False):
    """Setup logging configuration"""
    log_level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('exam_evaluation.log'),
            logging.StreamHandler()
        ]
    )

def create_directories():
    """Create necessary directories"""
    directories = [
        'backend/uploads',
        'reports',
        'data/answer_keys',
        'data/sample_answers',
        'logs'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✓ Created directory: {directory}")

def check_dependencies():
    """Check if required dependencies are installed"""
    try:
        import pytesseract
        import cv2
        import numpy
        import transformers
        import torch
        import nltk
        return True
    except ImportError as e:
        print(f"✗ Missing dependency: {e}")
        print("Please install required packages: pip install -r backend/requirements.txt")
        return False

def main():
    parser = argparse.ArgumentParser(description='AI Exam Evaluation System')
    parser.add_argument('--host', default='127.0.0.1', help='Host to run the server on')
    parser.add_argument('--port', type=int, default=5000, help='Port to run the server on')
    parser.add_argument('--debug', action='store_true', help='Run in debug mode')
    parser.add_argument('--no-browser', action='store_true', help='Don\'t open browser automatically')
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.debug)
    
    # Print banner
    print("=" * 60)
    print("🤖 AI-Powered Exam Paper Evaluation System")
    print("=" * 60)
    
    # Check dependencies
    if not check_dependencies():
        sys.exit(1)
    
    # Create directories
    create_directories()
    
    # Create app
    app = create_app()
    
    # Configure app
    if args.debug:
        app.config.from_object(DevelopmentConfig)
    else:
        app.config.from_object(ProductionConfig)
    
    print(f"\n🚀 Starting server on http://{args.host}:{args.port}")
    print("📝 Press Ctrl+C to stop the server")
    print("=" * 60)
    
    # Open browser automatically (optional)
    if not args.no_browser:
        import webbrowser
        webbrowser.open(f'http://{args.host}:{args.port}')
    
    try:
        # Run the Flask app
        app.run(host=args.host, port=args.port, debug=args.debug)

    except KeyboardInterrupt:
        print("\n\n👋 Server stopped by user")
    except Exception as e:
        print(f"\n❌ Error starting server: {e}")
        logging.error(f"Server error: {e}", exc_info=True)
        sys.exit(1)

if __name__ == '__main__':
    sys.exit(main())