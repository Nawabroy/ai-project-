"""
Input sanitization module for Clara AI
Prevents XSS, injection attacks, and malformed input
"""
import re
import html
from typing import Any, Dict, Optional
import bleach
from markupsafe import escape


class InputSanitizer:
    """Sanitize user input to prevent security vulnerabilities"""
    
    # Allowed HTML tags for rich text (minimal)
    ALLOWED_TAGS = ['b', 'i', 'em', 'strong']
    
    # Allowed HTML attributes
    ALLOWED_ATTRIBUTES = {}
    
    # Maximum input lengths
    MAX_MESSAGE_LENGTH = 2000
    MAX_USERNAME_LENGTH = 50
    MAX_EMAIL_LENGTH = 254
    MAX_ISSUE_LENGTH = 1000
    
    # Dangerous patterns to remove
    DANGEROUS_PATTERNS = [
        r'<script[^>]*>.*?</script>',  # Script tags
        r'javascript:',  # JavaScript protocol
        r'on\w+\s*=',  # Event handlers
        r'data:text/html',  # Data URLs with HTML
        r'vbscript:',  # VBScript protocol
        r'expression\s*\(',  # CSS expressions
        r'url\s*\(\s*["\']?\s*data:',  # Data URLs in CSS
    ]
    
    @classmethod
    def sanitize_html(cls, text: str) -> str:
        """Remove dangerous HTML while preserving safe formatting"""
        if not text:
            return ''
        
        # Use bleach to clean HTML
        cleaned = bleach.clean(
            text,
            tags=cls.ALLOWED_TAGS,
            attributes=cls.ALLOWED_ATTRIBUTES,
            strip=True
        )
        
        return cleaned
    
    @classmethod
    def escape_html(cls, text: str) -> str:
        """Escape all HTML entities"""
        if not text:
            return ''
        return html.escape(text, quote=True)
    
    @classmethod
    def sanitize_message(cls, message: str) -> str:
        """
        Sanitize a chat message
        - Escapes HTML
        - Removes dangerous patterns
        - Enforces length limit
        """
        if not message:
            return ''
        
        # Convert to string if not already
        message = str(message)
        
        # Remove dangerous patterns
        for pattern in cls.DANGEROUS_PATTERNS:
            message = re.sub(pattern, '', message, flags=re.IGNORECASE | re.DOTALL)
        
        # Escape HTML entities
        message = cls.escape_html(message)
        
        # Enforce length limit
        if len(message) > cls.MAX_MESSAGE_LENGTH:
            message = message[:cls.MAX_MESSAGE_LENGTH]
        
        # Remove null bytes and control characters (except newlines, tabs)
        message = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', message)
        
        return message.strip()
    
    @classmethod
    def sanitize_username(cls, username: str) -> str:
        """
        Sanitize a username
        - Only allows alphanumeric, underscore, hyphen
        - Enforces length limit
        """
        if not username:
            return ''
        
        username = str(username)
        
        # Remove all non-allowed characters
        username = re.sub(r'[^a-zA-Z0-9_-]', '', username)
        
        # Enforce length limit
        if len(username) > cls.MAX_USERNAME_LENGTH:
            username = username[:cls.MAX_USERNAME_LENGTH]
        
        return username.strip()
    
    @classmethod
    def sanitize_email(cls, email: str) -> str:
        """
        Sanitize an email address
        - Basic format validation
        - Removes dangerous characters
        """
        if not email:
            return ''
        
        email = str(email).lower().strip()
        
        # Remove dangerous characters
        email = re.sub(r'[<>"\'\\\x00-\x1f]', '', email)
        
        # Basic email format check
        if not re.match(r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$', email):
            return ''
        
        # Enforce length limit
        if len(email) > cls.MAX_EMAIL_LENGTH:
            return ''
        
        return email
    
    @classmethod
    def sanitize_user_id(cls, user_id: str) -> str:
        """
        Sanitize a user ID
        - Only allows alphanumeric, underscore, hyphen
        """
        if not user_id:
            return 'anonymous'
        
        user_id = str(user_id)
        
        # Remove all non-allowed characters
        user_id = re.sub(r'[^a-zA-Z0-9_-]', '', user_id)
        
        if not user_id:
            return 'anonymous'
        
        return user_id[:100]  # Limit length
    
    @classmethod
    def sanitize_dict(cls, data: Dict[str, Any], schema: Dict[str, str]) -> Dict[str, Any]:
        """
        Sanitize a dictionary based on a schema
        
        Schema format:
        {
            'field_name': 'sanitizer_type',  # message, username, email, user_id, text
        }
        """
        if not data or not isinstance(data, dict):
            return {}
        
        sanitized = {}
        
        for field, sanitizer_type in schema.items():
            value = data.get(field)
            
            if value is None:
                continue
            
            if sanitizer_type == 'message':
                sanitized[field] = cls.sanitize_message(value)
            elif sanitizer_type == 'username':
                sanitized[field] = cls.sanitize_username(value)
            elif sanitizer_type == 'email':
                sanitized[field] = cls.sanitize_email(value)
            elif sanitizer_type == 'user_id':
                sanitized[field] = cls.sanitize_user_id(value)
            elif sanitizer_type == 'text':
                sanitized[field] = cls.escape_html(str(value))[:1000]
            elif sanitizer_type == 'list':
                if isinstance(value, list):
                    sanitized[field] = value  # Lists handled separately
            else:
                # Default: escape HTML
                sanitized[field] = cls.escape_html(str(value))
        
        return sanitized


def sanitize_chat_request(data: Dict[str, Any]) -> Dict[str, Any]:
    """Sanitize a chat request"""
    schema = {
        'message': 'message',
        'userId': 'user_id',
    }
    
    sanitized = InputSanitizer.sanitize_dict(data, schema)
    
    # Handle history separately (list of messages)
    history = data.get('history', [])
    if isinstance(history, list):
        sanitized_history = []
        for msg in history[:50]:  # Limit history length
            if isinstance(msg, dict):
                sanitized_history.append({
                    'role': InputSanitizer.escape_html(str(msg.get('role', ''))),
                    'content': InputSanitizer.sanitize_message(msg.get('content', ''))
                })
        sanitized['history'] = sanitized_history
    else:
        sanitized['history'] = []
    
    return sanitized


def sanitize_auth_request(data: Dict[str, Any]) -> Dict[str, Any]:
    """Sanitize an authentication request"""
    schema = {
        'username': 'username',
        'email': 'email',
        'parentEmail': 'email',
    }
    
    sanitized = InputSanitizer.sanitize_dict(data, schema)
    
    # Password is handled separately (don't modify)
    if 'password' in data:
        sanitized['password'] = data['password']
    
    # Role validation
    role = data.get('role', 'user')
    if role not in ['user', 'parent']:
        role = 'user'
    sanitized['role'] = role
    
    return sanitized


def sanitize_report_request(data: Dict[str, Any]) -> Dict[str, Any]:
    """Sanitize a safety report request"""
    schema = {
        'userId': 'user_id',
        'issue': 'message',  # Use message sanitizer for issue text
    }
    
    return InputSanitizer.sanitize_dict(data, schema)
