"""
Clara AI Backend - Flask API Server
"""
from flask import Flask, request, jsonify
from flask_cors import CORS
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from dotenv import load_dotenv
import os
import logging
from datetime import datetime

# Sentry error logging - import early to catch initialization errors
try:
    import sentry_sdk
    from sentry_sdk.integrations.flask import FlaskIntegration
    from sentry_sdk.integrations.logging import LoggingIntegration
except ImportError:
    sentry_sdk = None
    FlaskIntegration = None
    LoggingIntegration = None

# Configuration - import config values directly
try:
    import config
    # Create a simple config object with the values we need
    class AppConfig:
        RATELIMIT_DEFAULT_LIMITS = getattr(config, 'RATELIMIT_DEFAULT_LIMITS', ['100 per hour', '20 per minute'])
        RATELIMIT_HEALTH_CHECK = getattr(config, 'RATELIMIT_HEALTH_CHECK', '10 per minute')
        RATELIMIT_REGISTER = getattr(config, 'RATELIMIT_REGISTER', '5 per hour')
        RATELIMIT_LOGIN = getattr(config, 'RATELIMIT_LOGIN', '10 per minute')
        RATELIMIT_CHAT = getattr(config, 'RATELIMIT_CHAT', ['60 per hour', '10 per minute'])
        RATELIMIT_EXPORT = getattr(config, 'RATELIMIT_EXPORT', '5 per hour')
        RATELIMIT_REPORT = getattr(config, 'RATELIMIT_REPORT', ['10 per hour', '5 per minute'])
    config = AppConfig()
except ImportError:
    # Define basic config with default values if config module not available
    class DefaultConfig:
        RATELIMIT_DEFAULT_LIMITS = ['100 per hour', '20 per minute']
        RATELIMIT_HEALTH_CHECK = '10 per minute'
        RATELIMIT_REGISTER = '5 per hour'
        RATELIMIT_LOGIN = '10 per minute'
        RATELIMIT_CHAT = ['60 per hour', '10 per minute']
        RATELIMIT_EXPORT = '5 per hour'
        RATELIMIT_REPORT = ['10 per hour', '5 per minute']
    config = DefaultConfig()


# Import Clara's modules
from safety import check_safety, get_safety_response, validate_response, ConversationLogger
from ai_handler import get_clara_response
from auth import (
    register_user, authenticate_user, get_user_by_id,
    token_required, token_optional, parent_required
)
from sanitizer import (
    InputSanitizer, sanitize_chat_request, 
    sanitize_auth_request, sanitize_report_request
)
from database import db, DatabaseOperations, User, Conversation, Message, SafetyFlag

# Load environment variables
load_dotenv()

# Initialize Flask app
app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": ["http://localhost:5173", "http://localhost:3000"]}})

# Initialize Sentry error logging if configured
if sentry_sdk and os.getenv('SENTRY_DSN'):
    try:
        from config import get_config
        config_obj = get_config()
        
        sentry_logging = LoggingIntegration(
            level=logging.INFO,        # Capture info and above as breadcrumbs
            event_level=logging.ERROR  # Send errors as events
        )
        
        sentry_sdk.init(
            dsn=os.getenv('SENTRY_DSN'),
            integrations=[
                FlaskIntegration(),
                sentry_logging
            ],
            traces_sample_rate=1.0,
            environment=config_obj.SENTRY_ENVIRONMENT,
            release=config_obj.SENTRY_RELEASE,
            # Set traces_sample_rate to 1.0 to capture 100%
            # of transactions for performance monitoring.
            # We can adjust this later for production to reduce overhead.
        )
        logging.info("Sentry initialized successfully")
    except Exception as e:
        logging.error(f"Failed to initialize Sentry: {e}")

# Initialize database
DatabaseOperations.init_app(app)

# Initialize rate limiter
limiter = Limiter(
    app=app,
    key_func=get_remote_address,
    default_limits=["100 per hour", "20 per minute"],
    storage_uri=os.getenv('RATELIMIT_STORAGE_URL', 'memory://'),
    strategy=os.getenv('RATELIMIT_STRATEGY', 'fixed-window')
)

# Rate limit error handler
@app.errorhandler(429)
def ratelimit_handler(e):
    # Capture rate limit errors with Sentry if available
    if sentry_sdk:
        sentry_sdk.capture_exception(e)
    
    return jsonify({
        'error': 'Rate limit exceeded',
        'message': 'Too many requests. Please slow down and try again later.',
        'retry_after': e.description
    }), 429


@app.errorhandler(Exception)
def handle_exception(e):
    # Capture all unhandled exceptions with Sentry
    if sentry_sdk:
        sentry_sdk.capture_exception(e)
    
    logger.error(f"Unhandled exception: {e}", exc_info=True)
    return jsonify({'error': 'Internal server error'}), 500

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('clara_backend')

@app.route('/api/health', methods=['GET'])
@limiter.limit(config.RATELIMIT_HEALTH_CHECK)
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'service': 'Clara AI Backend',
        'timestamp': datetime.now().isoformat()
    })

# ==================== TTS Audio Endpoint ====================

@app.route('/api/tts/audio', methods=['POST'])
@limiter.limit('30 per minute')
def generate_tts_audio():
    """
    Generate TTS audio for Clara's responses
    
    Request body:
    {
        "text": "Text to convert to speech"
    }
    
    Returns:
        MP3 audio file
    """
    try:
        from tts_audio import generate_audio_bytes
        
        data = request.json
        text = data.get('text', '')
        
        if not text:
            return jsonify({'error': 'Text is required'}), 400
        
        # Limit text length for performance
        if len(text) > 500:
            text = text[:500]
        
        # Generate audio
        audio_bytes = generate_audio_bytes(text)
        
        if not audio_bytes:
            return jsonify({'error': 'Failed to generate audio'}), 500
        
        # Return audio file
        from flask import send_file
        import io
        
        return send_file(
            io.BytesIO(audio_bytes),
            mimetype='audio/mpeg',
            as_attachment=False,
            download_name='clara_voice.mp3'
        )
    
    except Exception as e:
        if sentry_sdk:
            sentry_sdk.capture_exception(e)
        logger.error(f"TTS audio error: {e}")
        return jsonify({'error': 'Audio generation failed'}), 500

# ==================== Authentication Endpoints ====================

@app.route('/api/auth/register', methods=['POST'])
@limiter.limit(config.RATELIMIT_REGISTER)
def register():
    """
    Register a new user
    
    Request body:
    {
        "username": "username",
        "password": "password (min 8 chars)",
        "email": "user@example.com",
        "role": "user" or "parent",
        "parentEmail": "parent@example.com" (optional, for teen users)
    }
    """
    try:
        data = request.json
        # Sanitize input
        sanitized = sanitize_auth_request(data)
        
        username = sanitized.get('username', '')
        password = sanitized.get('password', '')
        email = sanitized.get('email', '')
        role = sanitized.get('role', 'user')
        parent_email = sanitized.get('parentEmail')
        
        if not username or not password or not email:
            return jsonify({'error': 'Username, password, and email are required'}), 400
        
        success, result = register_user(username, password, email, role, parent_email)
        
        if success:
            return jsonify({
                'message': 'Registration successful',
                'userId': result
            }), 201
        else:
            return jsonify({'error': result}), 400
    
    except Exception as e:
        # Capture the exception with Sentry for better error tracking
        if sentry_sdk:
            sentry_sdk.capture_exception(e)
        
        logger.error(f"Error in registration: {e}", exc_info=True)
        return jsonify({'error': 'Internal server error'}), 500

@app.route('/api/auth/login', methods=['POST'])
@limiter.limit(config.RATELIMIT_LOGIN)
def login():
    """
    Login and get JWT token
    
    Request body:
    {
        "username": "username",
        "password": "password"
    }
    
    Response:
    {
        "token": "jwt_token",
        "expiresIn": "24h"
    }
    """
    try:
        data = request.json
        # Sanitize username only (password should not be modified)
        username = InputSanitizer.sanitize_username(data.get('username', ''))
        password = data.get('password', '')
        
        if not username or not password:
            return jsonify({'error': 'Username and password are required'}), 400
        
        token, error = authenticate_user(username, password)
        
        if token:
            return jsonify({
                'token': token,
                'expiresIn': '24h',
                'message': 'Login successful'
            })
        else:
            return jsonify({'error': error}), 401
    
    except Exception as e:
        # Capture the exception with Sentry for better error tracking
        if sentry_sdk:
            sentry_sdk.capture_exception(e)
        
        logger.error(f"Error in login: {e}", exc_info=True)
        return jsonify({'error': 'Internal server error'}), 500

@app.route('/api/auth/me', methods=['GET'])
@token_required
def get_current_user():
    """Get current user info (requires authentication)"""
    try:
        user_id = request.current_user.get('user_id')
        user = get_user_by_id(user_id)
        
        if user:
            return jsonify(user)
        else:
            return jsonify({'error': 'User not found'}), 404
    
    except Exception as e:
        # Capture the exception with Sentry for better error tracking
        if sentry_sdk:
            sentry_sdk.capture_exception(e)
        
        logger.error(f"Error getting user: {e}", exc_info=True)
        return jsonify({'error': 'Internal server error'}), 500

# ==================== Chat Endpoints ====================

@app.route('/api/chat', methods=['POST'])
@limiter.limit(config.RATELIMIT_CHAT[0])
@limiter.limit(config.RATELIMIT_CHAT[1])
@token_optional
def chat():
    """
    Main chat endpoint
    
    Request body:
    {
        "message": "user message",
        "userId": "unique user id",
        "history": [{"role": "user/assistant", "content": "..."}]
    }
    
    Response:
    {
        "message": "Clara's response",
        "emotion": "happy/sad/stressed/confused/neutral",
        "safetyStatus": "pass/block/crisis"
    }
    """
    try:
        data = request.json
        # Sanitize all input
        sanitized = sanitize_chat_request(data)
        
        user_message = sanitized.get('message', '')
        # Use authenticated user ID if available, otherwise fall back to sanitized ID
        user_id = (request.current_user.get('user_id') if request.current_user 
                   else sanitized.get('userId', 'anonymous'))
        history = sanitized.get('history', [])
        
        if not user_message:
            return jsonify({'error': 'Message is required'}), 400
        
        # Get or create conversation for database persistence
        conversation = None
        try:
            if user_id != 'anonymous':
                conversation = DatabaseOperations.get_or_create_active_conversation(user_id)
        except Exception as db_err:
            logger.warning(f"Database error (non-fatal): {db_err}")
        
        # SAFETY CHECK #1: Check user input
        safety_status, reason, matched = check_safety(user_message)
        
        # Log the message
        ConversationLogger.log_message(user_id, 'user', user_message, safety_status)
        
        # Save user message to database
        if conversation:
            try:
                DatabaseOperations.add_message(
                    conversation.id, 'user', user_message, safety_status
                )
            except Exception as db_err:
                logger.warning(f"Failed to save user message: {db_err}")
        
        # Handle crisis situations
        if safety_status == 'crisis':
            ConversationLogger.flag_conversation(user_id, f'CRISIS: {reason}')
            response = get_safety_response('crisis', reason)
            
            # Flag in database
            if conversation:
                try:
                    DatabaseOperations.flag_conversation(conversation.id, f'CRISIS: {reason}')
                    DatabaseOperations.create_safety_flag(
                        user_id, 'crisis', reason, conversation.id
                    )
                except Exception as db_err:
                    logger.warning(f"Failed to create safety flag: {db_err}")
            
            return jsonify({
                'message': response,
                'emotion': 'concerned',
                'safetyStatus': 'crisis'
            })
        
        # Handle blocked content
        if safety_status == 'block':
            ConversationLogger.flag_conversation(user_id, f'BLOCKED: {reason}')
            response = get_safety_response('block', reason)
            
            # Flag in database
            if conversation:
                try:
                    DatabaseOperations.create_safety_flag(
                        user_id, 'block', reason, conversation.id
                    )
                except Exception as db_err:
                    logger.warning(f"Failed to create safety flag: {db_err}")
            
            return jsonify({
                'message': response,
                'emotion': 'neutral',
                'safetyStatus': 'block'
            })
        
        # Content is safe - generate AI response
        clara_response, emotion = get_clara_response(user_message, history)
        
        # SAFETY CHECK #2: Validate AI response
        if not validate_response(clara_response):
            logger.error("AI generated inappropriate response - using fallback")
            clara_response = "I need to rethink my response. Let's talk about something else! What can I help you with?"
            emotion = 'neutral'
        
        # Log Clara's response
        ConversationLogger.log_message(user_id, 'clara', clara_response, 'pass')
        
        # Save Clara's response to database
        if conversation:
            try:
                DatabaseOperations.add_message(
                    conversation.id, 'clara', clara_response, 'pass', emotion
                )
            except Exception as db_err:
                logger.warning(f"Failed to save Clara message: {db_err}")
        
        # Speak response with female voice
        try:
            from tts_engine import speak_text
            logger.info(f"🎤 Speaking response with female voice...")
            speak_text(clara_response, blocking=False)
            logger.info("✅ Female voice TTS triggered")
        except ImportError as e:
            logger.warning(f"TTS module not found: {e}")
        except Exception as e:
            logger.warning(f"TTS error: {e}")
        
        # Include offline mode status in the response
        from ai_handler import is_offline_mode
        is_offline = is_offline_mode()
        
        return jsonify({
            'message': clara_response,
            'emotion': emotion,
            'safetyStatus': 'pass',
            'offlineMode': is_offline
        })
    
    except Exception as e:
        # Capture the exception with Sentry for better error tracking
        if sentry_sdk:
            sentry_sdk.capture_exception(e)
        
        logger.error(f"Error in chat endpoint: {e}", exc_info=True)
        return jsonify({'error': 'Internal server error'}), 500


@app.route('/api/ai-status', methods=['GET'])
def ai_status():
    """Get current AI provider status"""
    try:
        from ai_handler import get_ai
        ai = get_ai()
        status = ai.get_status()
        
        # Add offline mode info
        from ai_handler import is_offline_mode
        status['offlineMode'] = is_offline_mode()
        
        return jsonify(status)
    except Exception as e:
        # Capture the exception with Sentry for better error tracking
        if sentry_sdk:
            sentry_sdk.capture_exception(e)
        
        logger.error(f"AI status error: {e}", exc_info=True)
        return jsonify({'error': 'Could not retrieve AI status'}), 500

@app.route('/api/conversation/export', methods=['POST'])
@limiter.limit(config.RATELIMIT_EXPORT)
@parent_required
def export_conversation():
    """
    Export conversation for parent review
    
    Request body:
    {
        "userId": "unique user id"
    }
    """
    try:
        data = request.json
        # Sanitize user ID
        user_id = InputSanitizer.sanitize_user_id(data.get('userId', 'anonymous'))
        
        # Export from database
        export_data = DatabaseOperations.export_user_conversations(user_id)
        
        if 'error' in export_data:
            return jsonify({'error': export_data['error']}), 404
        
        return jsonify(export_data)
    
    except Exception as e:
        # Capture the exception with Sentry for better error tracking
        if sentry_sdk:
            sentry_sdk.capture_exception(e)
        
        logger.error(f"Error exporting conversation: {e}", exc_info=True)
        return jsonify({'error': 'Internal server error'}), 500


@app.route('/api/parent/dashboard', methods=['GET'])
@limiter.limit("10 per hour")
@parent_required
def parent_dashboard():
    """
    Parent dashboard - Overview of child's activity and flagged conversations
    """
    try:
        parent_email = request.current_user.get('email')
        
        # Get comprehensive dashboard data for parent
        dashboard_data = DatabaseOperations.get_parent_dashboard_data(parent_email)
        
        return jsonify(dashboard_data)
    
    except Exception as e:
        # Capture the exception with Sentry for better error tracking
        if sentry_sdk:
            sentry_sdk.capture_exception(e)
        
        logger.error(f"Error in parent dashboard: {e}", exc_info=True)
        return jsonify({'error': 'Internal server error'}), 500


@app.route('/api/parent/review-flag', methods=['POST'])
@limiter.limit("20 per hour")
@parent_required
def review_flag():
    """
    Review and resolve a safety flag
    
    Request body:
    {
        "flagId": "flag id"
    }
    """
    try:
        data = request.json
        flag_id = data.get('flagId')
        
        if not flag_id:
            return jsonify({'error': 'flagId is required'}), 400
        
        user_id = request.current_user.get('user_id')
        
        # Update the flag status
        success = DatabaseOperations.mark_flag_reviewed(flag_id, user_id)
        
        if not success:
            return jsonify({'error': 'Flag not found'}), 404
        
        return jsonify({'success': True})
        
        return jsonify({
            'status': 'success',
            'message': f'Flag {action} successfully'
        })
    
    except Exception as e:
        # Capture the exception with Sentry for better error tracking
        if sentry_sdk:
            sentry_sdk.capture_exception(e)
        
        logger.error(f"Error reviewing flag: {e}", exc_info=True)
        return jsonify({'error': 'Internal server error'}), 500

@app.route('/api/safety/report', methods=['POST'])
@limiter.limit(config.RATELIMIT_REPORT[0])
@limiter.limit(config.RATELIMIT_REPORT[1])
@token_optional
def report_issue():
    """
    Report a safety concern
    
    Request body:
    {
        "userId": "unique user id",
        "issue": "description of issue"
    }
    """
    try:
        data = request.json
        # Sanitize input
        sanitized = sanitize_report_request(data)
        
        user_id = (request.current_user.get('user_id') if request.current_user 
                   else sanitized.get('userId', 'anonymous'))
        issue = sanitized.get('issue', '')
        
        logger.warning(f"SAFETY REPORT from {user_id}: {issue}")
        ConversationLogger.flag_conversation(user_id, f'USER REPORT: {issue}')
        
        # Save to database
        try:
            DatabaseOperations.create_safety_flag(
                user_id, 'user_report', issue
            )
        except Exception as db_err:
            logger.warning(f"Failed to save safety report: {db_err}")
        
        return jsonify({
            'status': 'reported',
            'message': 'Thank you for reporting. This has been logged for review.'
        })
    
    except Exception as e:
        # Capture the exception with Sentry for better error tracking
        if sentry_sdk:
            sentry_sdk.capture_exception(e)
        
        logger.error(f"Error reporting issue: {e}", exc_info=True)
        return jsonify({'error': 'Internal server error'}), 500

@app.errorhandler(404)
def not_found(e):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(e):
    return jsonify({'error': 'Internal server error'}), 500

# For production deployment with WSGI server
application = app  # gunicorn expects 'application' by default

if __name__ == '__main__':
    # Development mode only
    import os
    port = int(os.getenv('FLASK_PORT', 5000))
    debug = os.getenv('FLASK_ENV', 'development') == 'development'
    
    logger.info(f"Starting Clara AI Backend on port {port}")
    logger.info(f"Safety mode: {os.getenv('SAFETY_MODE', 'strict')}")
    logger.info(f"Conversation logging: {os.getenv('LOG_CONVERSATIONS', 'true')}")
    
    app.run(host='0.0.0.0', port=port, debug=debug)
