# Production configuration for Clara AI Backend
import os

class Config:
    # Secret key for sessions and CSRF protection
    SECRET_KEY = os.getenv('SECRET_KEY', 'your-secret-key-here-change-this-in-production')
    
    # Database configuration
    DATABASE_URL = os.getenv('DATABASE_URL', 'sqlite:///clara.db')
    
    # Rate limiting
    RATELIMIT_STORAGE_URL = os.getenv('RATELIMIT_STORAGE_URL', 'memory://')
    RATELIMIT_STRATEGY = os.getenv('RATELIMIT_STRATEGY', 'fixed-window')
    
    # Security settings
    SECURITY_PASSWORD_SALT = os.getenv('SECURITY_PASSWORD_SALT', 'change-this-salt-in-production')
    
    # CORS settings
    CORS_ORIGINS = os.getenv('CORS_ORIGINS', 'http://localhost:5173,http://localhost:3000').split(',')
    
    # Logging
    LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO')
    LOG_FILE = os.getenv('LOG_FILE', 'clara_backend.log')
    
    # Sentry error logging
    SENTRY_DSN = os.getenv('SENTRY_DSN', '')  # Leave empty to disable Sentry
    SENTRY_ENVIRONMENT = os.getenv('SENTRY_ENVIRONMENT', 'development')
    SENTRY_RELEASE = os.getenv('SENTRY_RELEASE', 'clara-ai-v1.0.0')
    
    # Cache configuration
    CACHE_MAX_SIZE = int(os.getenv('CACHE_MAX_SIZE', '100'))
    CACHE_TTL = int(os.getenv('CACHE_TTL', '3600'))  # 1 hour in seconds
    CACHE_SIMILARITY_THRESHOLD = float(os.getenv('CACHE_SIMILARITY_THRESHOLD', '0.85'))
    
    # AI Configuration
    OLLAMA_MODEL = os.getenv('OLLAMA_MODEL', 'gemma3:1b')
    OLLAMA_BASE_URL = os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434')
    OPENAI_MODEL = os.getenv('OPENAI_MODEL', 'gpt-3.5-turbo')
    API_TIMEOUT = int(os.getenv('API_TIMEOUT', '60'))
    MAX_RESPONSE_LENGTH = int(os.getenv('MAX_RESPONSE_LENGTH', '150'))
    
    # Language Configuration
    LANGUAGE_PROMPTS = {
        'en': "Respond in a friendly, supportive tone as Alexia, an AI study buddy for teenagers...",
        'es': "Responde en un tono amigable y solidario como Alexia, una compañera de estudio de IA para adolescentes...",
        'fr': "Répondez dans un ton amical et encourageant en tant que Alexia, une compagne d'étude IA pour les adolescents...",
    }
    
    # Database Configuration
    DB_USER_ID_LENGTH = int(os.getenv('DB_USER_ID_LENGTH', '36'))
    DB_USERNAME_LENGTH = int(os.getenv('DB_USERNAME_LENGTH', '50'))
    DB_EMAIL_LENGTH = int(os.getenv('DB_EMAIL_LENGTH', '254'))
    DB_MESSAGE_CONTENT_LENGTH = int(os.getenv('DB_MESSAGE_CONTENT_LENGTH', '2000'))
    MAX_USERNAME_LENGTH = int(os.getenv('MAX_USERNAME_LENGTH', '50'))
    MAX_EMAIL_LENGTH = int(os.getenv('MAX_EMAIL_LENGTH', '254'))
    DB_PASSWORD_HASH_LENGTH = int(os.getenv('DB_PASSWORD_HASH_LENGTH', '128'))
    DB_FLAG_REASON_LENGTH = int(os.getenv('DB_FLAG_REASON_LENGTH', '500'))
    MAX_USER_ID_LENGTH = int(os.getenv('MAX_USER_ID_LENGTH', '36'))
    DB_POOL_RECYCLE = int(os.getenv('DB_POOL_RECYCLE', '3600'))
    
    # Production settings
    DEBUG = os.getenv('FLASK_DEBUG', 'False').lower() == 'true'
    TESTING = os.getenv('FLASK_TESTING', 'False').lower() == 'true'
    
    # Rate limiting defaults
    RATELIMIT_DEFAULT_LIMITS = os.getenv('RATELIMIT_DEFAULT_LIMITS', '100 per hour;20 per minute').split(';')
    RATELIMIT_HEALTH_CHECK = os.getenv('RATELIMIT_HEALTH_CHECK', '10 per minute')
    RATELIMIT_REGISTER = os.getenv('RATELIMIT_REGISTER', '5 per hour')
    RATELIMIT_LOGIN = os.getenv('RATELIMIT_LOGIN', '10 per minute')
    RATELIMIT_CHAT = os.getenv('RATELIMIT_CHAT', '60 per hour;10 per minute').split(';')
    RATELIMIT_EXPORT = os.getenv('RATELIMIT_EXPORT', '5 per hour')
    RATELIMIT_REPORT = os.getenv('RATELIMIT_REPORT', '10 per hour;5 per minute').split(';')


class ProductionConfig(Config):
    """Production-specific settings"""
    DEBUG = False
    TESTING = False
    
    # Force HTTPS in production
    PREFERRED_URL_SCHEME = 'https'
    
    # Additional production security settings
    SESSION_COOKIE_SECURE = True  # Only send cookies over HTTPS
    SESSION_COOKIE_HTTPONLY = True  # Prevent XSS attacks
    SESSION_COOKIE_SAMESITE = 'Lax'  # CSRF protection


class DevelopmentConfig(Config):
    """Development-specific settings"""
    DEBUG = True
    TESTING = False
    
    # Development-specific settings
    SESSION_COOKIE_SECURE = False  # Not required for localhost


class TestingConfig(Config):
    """Testing-specific settings"""
    DEBUG = True
    TESTING = True
    SERVER_NAME = 'localhost.localdomain'  # Required for Flask testing


def get_config():
    """Get configuration based on environment"""
    env = os.getenv('FLASK_ENV', 'development').lower()
    
    if env == 'production':
        return ProductionConfig
    elif env == 'testing':
        return TestingConfig
    else:
        return DevelopmentConfig