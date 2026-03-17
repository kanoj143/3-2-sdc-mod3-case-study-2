from flask import Blueprint, request, jsonify, send_file
from flask_cors import CORS
import os
from werkzeug.utils import secure_filename
import json

from .models.handwriting_recognition import HandwritingRecognizer
from .models.nlp_evaluator import NLPEvaluator
from .models.answer_key import AnswerKeyManager
from .utils.image_processor import ImageProcessor
from .utils.scoring_engine import ScoringEngine

api_bp = Blueprint('api', __name__)

# Initialize components
# Note: In a production app, these might be initialized lazily or injected
handwriting_recognizer = HandwritingRecognizer()
# nlp_evaluator = NLPEvaluator() # Commenting out as it may fail if sentence_transformers is missing
nlp_evaluator = None

def get_nlp_evaluator():
    global nlp_evaluator
    if nlp_evaluator is None:
        try:
            from .models.nlp_evaluator import NLPEvaluator
            nlp_evaluator = NLPEvaluator()
        except ImportError:
            print("Warning: sentence_transformers not found. NLP evaluation will be limited.")
    return nlp_evaluator

image_processor = ImageProcessor()
scoring_engine = ScoringEngine()

def allowed_file(filename):
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'pdf'}
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@api_bp.route('/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'healthy', 'message': 'AI Exam Evaluation System API is running'})

@api_bp.route('/upload-exam', methods=['POST'])
def upload_exam():
    """
    Upload exam sheet images
    """
    if 'files' not in request.files:
        return jsonify({'error': 'No files provided'}), 400
    
    files = request.files.getlist('files')
    uploaded_files = []
    
    upload_folder = 'backend/uploads'
    os.makedirs(upload_folder, exist_ok=True)
    
    for file in files:
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(upload_folder, filename)
            file.save(filepath)
            uploaded_files.append(filepath)
    
    return jsonify({
        'message': f'Successfully uploaded {len(uploaded_files)} files',
        'files': uploaded_files
    })

@api_bp.route('/evaluate', methods=['POST'])
def evaluate_exam():
    """
    Evaluate exam answers
    """
    data = request.json
    image_paths = data.get('image_paths', [])
    answer_key_path = data.get('answer_key_path')
    student_info = data.get('student_info', {})
    
    if not image_paths:
        return jsonify({'error': 'No images provided'}), 400
    
    if not answer_key_path:
        return jsonify({'error': 'No answer key provided'}), 400
    
    try:
        # Load answer key
        answer_key_manager = AnswerKeyManager(answer_key_path)
        
        # Extract text from images
        extracted_answers = handwriting_recognizer.batch_extract(image_paths)
        
        # Get NLP evaluator
        evaluator = get_nlp_evaluator()
        if evaluator is None:
            return jsonify({'error': 'NLP Evaluator could not be initialized. Check dependencies.'}), 500
        
        # Evaluate answers
        evaluation_results = evaluator.batch_evaluate(
            extracted_answers,
            answer_key_manager.answer_key,
            answer_key_manager.max_scores
        )
        
        # Generate report
        report = scoring_engine.generate_report(student_info, evaluation_results)
        
        return jsonify({
            'success': True,
            'report': report,
            'extracted_text': extracted_answers
        })
        
    except Exception as e:
        import traceback
        print(traceback.format_exc())
        return jsonify({'error': str(e)}), 500

@api_bp.route('/create-answer-key', methods=['POST'])
def create_answer_key():
    """
    Create a new answer key
    """
    data = request.json
    questions_answers = data.get('answers', {})
    max_scores = data.get('max_scores', {})
    output_path = data.get('output_path', 'data/answer_keys/answer_key.json')
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    answer_key_manager = AnswerKeyManager()
    answer_key_manager.create_answer_key(questions_answers, max_scores)
    
    if answer_key_manager.save_answer_key(output_path):
        return jsonify({
            'success': True,
            'message': 'Answer key created successfully',
            'path': output_path
        })
    else:
        return jsonify({'error': 'Failed to create answer key'}), 500

@api_bp.route('/download-report/<filename>', methods=['GET'])
def download_report(filename):
    """
    Download evaluation report
    """
    report_path = os.path.join('reports', filename)
    if os.path.exists(report_path):
        return send_file(report_path, as_attachment=True)
    else:
        return jsonify({'error': 'Report not found'}), 404
