"""
Authentication module for Clara AI - JWT-based authentication with database support
"""
import jwt
import bcrypt
import os
from datetime import datetime, timedelta
from functools import wraps
from flask import request, jsonify
from typing import Optional, Dict, Any, Tuple
import logging
from sqlalchemy.exc import IntegrityError, OperationalError, SQLAlchemyError

logger = logging.getLogger('clara_auth')

# Configuration
JWT_SECRET = os.getenv('JWT_SECRET', 'clara-secret-key-change-in-production')
JWT_ALGORITHM = 'HS256'
JWT_EXPIRY_HOURS = int(os.getenv('JWT_EXPIRY_HOURS', '24'))


def hash_password(password: str) -> str:
    """Hash a password using bcrypt"""
    salt = bcrypt.gensalt()
    return bcrypt.hashpw(password.encode('utf-8'), salt).decode('utf-8')


def verify_password(password: str, hashed: str) -> bool:
    """Verify a password against its hash"""
    return bcrypt.checkpw(password.encode('utf-8'), hashed.encode('utf-8'))


def generate_token(user_id: str, role: str = 'user') -> str:
    """Generate a JWT token for a user"""
    payload = {
        'user_id': user_id,
        'role': role,
        'iat': datetime.utcnow(),
        'exp': datetime.utcnow() + timedelta(hours=JWT_EXPIRY_HOURS)
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def decode_token(token: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Decode and verify a JWT token
    
    Returns:
        Tuple of (payload, error_message)
    """
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        return payload, None
    except jwt.ExpiredSignatureError:
        return None, 'Token has expired'
    except jwt.InvalidTokenError as e:
        return None, f'Invalid token: {str(e)}'


def register_user(username: str, password: str, email: str, 
                  role: str = 'user', parent_email: Optional[str] = None) -> Tuple[bool, str]:
    """
    Register a new user
    
    Returns:
        Tuple of (success, message_or_user_id)
    """
    from database import DatabaseOperations, db
    
    if not username or not password or not email:
        return False, 'Username, password, and email are required'
    
    if len(password) < 8:
        return False, 'Password must be at least 8 characters'
    
    # Check if username exists
    existing_user = DatabaseOperations.get_user_by_username(username)
    if existing_user:
        return False, 'Username already exists'
    
    # Check if email already registered
    existing_email = DatabaseOperations.get_user_by_email(email)
    if existing_email:
        return False, 'Email already registered'
    
    # Generate user ID
    user_id = f"user_{datetime.now().strftime('%Y%m%d%H%M%S')}_{username[:10]}"
    
    try:
        # Create user in database
        DatabaseOperations.create_user(
            user_id=user_id,
            username=username,
            email=email,
            password_hash=hash_password(password),
            role=role,
            parent_email=parent_email
        )
        
        logger.info(f"New user registered: {username}")
        return True, user_id
    except IntegrityError as e:
        logger.error(f"Database integrity error during registration: {e}")
        db.session.rollback()
        return False, 'Username or email already exists'
    except OperationalError as e:
        logger.error(f"Database connection error during registration: {e}")
        db.session.rollback()
        return False, 'Database temporarily unavailable. Please try again.'
    except SQLAlchemyError as e:
        logger.error(f"Database error during registration: {e}")
        db.session.rollback()
        return False, 'Registration failed. Please try again.'


def authenticate_user(username: str, password: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Authenticate a user and return a JWT token
    
    Returns:
        Tuple of (token, error_message)
    """
    from database import DatabaseOperations
    
    user = DatabaseOperations.get_user_by_username(username)
    
    if not user:
        return None, 'Invalid username or password'
    
    if not user.is_active:
        return None, 'Account is deactivated'
    
    if not verify_password(password, user.password_hash):
        return None, 'Invalid username or password'
    
    token = generate_token(user.id, user.role)
    logger.info(f"User authenticated: {username}")
    return token, None


def get_user_by_id(user_id: str) -> Optional[Dict[str, Any]]:
    """Get user data by user ID"""
    from database import DatabaseOperations
    
    user = DatabaseOperations.get_user_by_id(user_id)
    if user:
        return user.to_dict()
    return None


def token_required(f):
    """Decorator to require valid JWT token for endpoint"""
    @wraps(f)
    def decorated(*args, **kwargs):
        token = None
        
        # Get token from header
        auth_header = request.headers.get('Authorization')
        if auth_header:
            parts = auth_header.split()
            if len(parts) == 2 and parts[0].lower() == 'bearer':
                token = parts[1]
        
        if not token:
            return jsonify({
                'error': 'Authentication required',
                'message': 'Please provide a valid token'
            }), 401
        
        payload, error = decode_token(token)
        if error:
            return jsonify({
                'error': 'Authentication failed',
                'message': error
            }), 401
        
        # Add user info to request context
        request.current_user = payload
        return f(*args, **kwargs)
    
    return decorated


def token_optional(f):
    """Decorator to optionally parse JWT token (for endpoints that work with or without auth)"""
    @wraps(f)
    def decorated(*args, **kwargs):
        token = None
        request.current_user = None
        
        auth_header = request.headers.get('Authorization')
        if auth_header:
            parts = auth_header.split()
            if len(parts) == 2 and parts[0].lower() == 'bearer':
                token = parts[1]
        
        if token:
            payload, _ = decode_token(token)
            if payload:
                request.current_user = payload
        
        return f(*args, **kwargs)
    
    return decorated


def parent_required(f):
    """Decorator to require parent role"""
    @wraps(f)
    @token_required
    def decorated(*args, **kwargs):
        if request.current_user.get('role') != 'parent':
            return jsonify({
                'error': 'Access denied',
                'message': 'Parent access required'
            }), 403
        return f(*args, **kwargs)
    
    return decorated
