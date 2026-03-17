# Backend package initialization
from flask import Flask
from flask_cors import CORS
import os

def create_app():
    app = Flask(__name__, 
                static_folder='../frontend/static',
                template_folder='../frontend/templates')
    CORS(app)
    
    # Import blueprints
    from backend.app import api_bp
    from frontend import frontend_bp
    
    # Register blueprints
    app.register_blueprint(api_bp, url_prefix='/api')
    app.register_blueprint(frontend_bp)
    
    return app
