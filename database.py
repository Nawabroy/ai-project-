"""
Database module for Clara AI - SQLAlchemy models and operations
Supports SQLite (dev) and PostgreSQL (production)
"""
import os
import sys
from datetime import datetime
from typing import List, Optional, Dict, Any
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import desc

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import get_config
config = get_config()

# Initialize SQLAlchemy (will be configured with app)
db = SQLAlchemy()


class User(db.Model):
    """User model for authentication"""
    __tablename__ = 'users'
    
    id = db.Column(db.String(config.DB_USER_ID_LENGTH), primary_key=True)
    username = db.Column(db.String(config.MAX_USERNAME_LENGTH), unique=True, nullable=False, index=True)
    email = db.Column(db.String(config.MAX_EMAIL_LENGTH), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(config.DB_PASSWORD_HASH_LENGTH), nullable=False)
    role = db.Column(db.String(20), default='user')  # 'user' or 'parent'
    parent_email = db.Column(db.String(config.MAX_EMAIL_LENGTH), nullable=True)
    is_active = db.Column(db.Boolean, default=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    conversations = db.relationship('Conversation', backref='user', lazy='dynamic')
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'id': self.id,
            'username': self.username,
            'email': self.email,
            'role': self.role,
            'parent_email': self.parent_email,
            'is_active': self.is_active,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class Conversation(db.Model):
    """Conversation session model"""
    __tablename__ = 'conversations'
    
    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    user_id = db.Column(db.String(100), db.ForeignKey('users.id'), nullable=False, index=True)
    started_at = db.Column(db.DateTime, default=datetime.utcnow)
    ended_at = db.Column(db.DateTime, nullable=True)
    is_flagged = db.Column(db.Boolean, default=False)
    flag_reason = db.Column(db.String(config.DB_FLAG_REASON_LENGTH), nullable=True)
    
    # Relationships
    messages = db.relationship('Message', backref='conversation', lazy='dynamic', 
                              order_by='Message.timestamp')
    
    def to_dict(self, include_messages: bool = False) -> Dict[str, Any]:
        data = {
            'id': self.id,
            'user_id': self.user_id,
            'started_at': self.started_at.isoformat() if self.started_at else None,
            'ended_at': self.ended_at.isoformat() if self.ended_at else None,
            'is_flagged': self.is_flagged,
            'flag_reason': self.flag_reason,
            'message_count': self.messages.count()
        }
        
        if include_messages:
            data['messages'] = [msg.to_dict() for msg in self.messages.all()]
        
        return data


class Message(db.Model):
    """Individual message model"""
    __tablename__ = 'messages'
    
    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    conversation_id = db.Column(db.Integer, db.ForeignKey('conversations.id'), 
                                nullable=False, index=True)
    sender = db.Column(db.String(20), nullable=False)  # 'user' or 'clara'
    content = db.Column(db.Text, nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    safety_status = db.Column(db.String(20), default='pass')  # 'pass', 'block', 'crisis'
    emotion = db.Column(db.String(20), nullable=True)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'id': self.id,
            'conversation_id': self.conversation_id,
            'sender': self.sender,
            'content': self.content,
            'timestamp': self.timestamp.isoformat() if self.timestamp else None,
            'safety_status': self.safety_status,
            'emotion': self.emotion
        }


class SafetyFlag(db.Model):
    """Safety flags for review"""
    __tablename__ = 'safety_flags'
    
    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    user_id = db.Column(db.String(config.MAX_USER_ID_LENGTH), db.ForeignKey('users.id'), nullable=False, index=True)
    conversation_id = db.Column(db.Integer, db.ForeignKey('conversations.id'), nullable=True)
    message_id = db.Column(db.Integer, db.ForeignKey('messages.id'), nullable=True)
    flag_type = db.Column(db.String(50), nullable=False)  # 'crisis', 'block', 'user_report'
    reason = db.Column(db.String(config.DB_FLAG_REASON_LENGTH), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    reviewed = db.Column(db.Boolean, default=False)
    reviewed_at = db.Column(db.DateTime, nullable=True)
    reviewed_by = db.Column(db.String(config.MAX_USER_ID_LENGTH), nullable=True)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'id': self.id,
            'user_id': self.user_id,
            'conversation_id': self.conversation_id,
            'message_id': self.message_id,
            'flag_type': self.flag_type,
            'reason': self.reason,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'reviewed': self.reviewed
        }


# ==================== Database Operations ====================

class DatabaseOperations:
    """Database CRUD operations"""
    
    @staticmethod
    def init_app(app):
        """Initialize database with Flask app"""
        # Configure database URL
        database_url = os.getenv('DATABASE_URL', 'sqlite:///clara.db')
        
        # Handle Heroku-style postgres URLs
        if database_url.startswith('postgres://'):
            database_url = database_url.replace('postgres://', 'postgresql://', 1)
        
        app.config['SQLALCHEMY_DATABASE_URI'] = database_url
        app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
        app.config['SQLALCHEMY_ENGINE_OPTIONS'] = {
            'pool_pre_ping': True,
            'pool_recycle': config.DB_POOL_RECYCLE,
        }
        
        db.init_app(app)
        
        with app.app_context():
            db.create_all()
    
    # User operations
    @staticmethod
    def create_user(user_id: str, username: str, email: str, 
                    password_hash: str, role: str = 'user',
                    parent_email: Optional[str] = None) -> User:
        """Create a new user"""
        user = User(
            id=user_id,
            username=username,
            email=email,
            password_hash=password_hash,
            role=role,
            parent_email=parent_email
        )
        db.session.add(user)
        db.session.commit()
        return user
    
    @staticmethod
    def get_user_by_username(username: str) -> Optional[User]:
        """Get user by username"""
        return User.query.filter_by(username=username).first()
    
    @staticmethod
    def get_user_by_id(user_id: str) -> Optional[User]:
        """Get user by ID"""
        return User.query.get(user_id)
    
    @staticmethod
    def get_user_by_email(email: str) -> Optional[User]:
        """Get user by email"""
        return User.query.filter_by(email=email).first()
    
    # Conversation operations
    @staticmethod
    def create_conversation(user_id: str) -> Conversation:
        """Create a new conversation"""
        conv = Conversation(user_id=user_id)
        db.session.add(conv)
        db.session.commit()
        return conv
    
    @staticmethod
    def get_conversation(conversation_id: int) -> Optional[Conversation]:
        """Get conversation by ID"""
        return Conversation.query.get(conversation_id)
    
    @staticmethod
    def get_user_conversations(user_id: str, limit: int = 50) -> List[Conversation]:
        """Get all conversations for a user"""
        return Conversation.query.filter_by(user_id=user_id)\
            .order_by(desc(Conversation.started_at))\
            .limit(limit).all()
    
    @staticmethod
    def get_or_create_active_conversation(user_id: str) -> Conversation:
        """Get active conversation or create new one"""
        # Find most recent conversation that's less than 1 hour old
        recent = Conversation.query.filter_by(user_id=user_id, ended_at=None)\
            .order_by(desc(Conversation.started_at)).first()
        
        if recent:
            return recent
        
        return DatabaseOperations.create_conversation(user_id)
    
    @staticmethod
    def flag_conversation(conversation_id: int, reason: str):
        """Flag a conversation for review"""
        conv = Conversation.query.get(conversation_id)
        if conv:
            conv.is_flagged = True
            conv.flag_reason = reason
            db.session.commit()
    
    # Message operations
    @staticmethod
    def add_message(conversation_id: int, sender: str, content: str,
                    safety_status: str = 'pass', emotion: Optional[str] = None) -> Message:
        """Add a message to a conversation"""
        msg = Message(
            conversation_id=conversation_id,
            sender=sender,
            content=content,
            safety_status=safety_status,
            emotion=emotion
        )
        db.session.add(msg)
        db.session.commit()
        return msg
    
    @staticmethod
    def get_conversation_messages(conversation_id: int, limit: int = 100) -> List[Message]:
        """Get messages from a conversation"""
        return Message.query.filter_by(conversation_id=conversation_id)\
            .order_by(Message.timestamp).limit(limit).all()
    
    @staticmethod
    def get_recent_messages(user_id: str, limit: int = 20) -> List[Dict[str, str]]:
        """Get recent messages for context (formatted for AI)"""
        conversations = Conversation.query.filter_by(user_id=user_id)\
            .order_by(desc(Conversation.started_at)).limit(5).all()
        
        messages = []
        for conv in conversations:
            for msg in conv.messages.order_by(desc(Message.timestamp)).limit(limit).all():
                messages.append({
                    'role': 'user' if msg.sender == 'user' else 'assistant',
                    'content': msg.content
                })
        
        return messages[:limit][::-1]  # Reverse to chronological order
    
    # Safety flag operations
    @staticmethod
    def create_safety_flag(user_id: str, flag_type: str, reason: str,
                          conversation_id: Optional[int] = None,
                          message_id: Optional[int] = None) -> SafetyFlag:
        """Create a safety flag"""
        flag = SafetyFlag(
            user_id=user_id,
            conversation_id=conversation_id,
            message_id=message_id,
            flag_type=flag_type,
            reason=reason
        )
        db.session.add(flag)
        db.session.commit()
        return flag
    
    @staticmethod
    def get_unreviewed_flags(limit: int = 100) -> List[SafetyFlag]:
        """Get unreviewed safety flags"""
        return SafetyFlag.query.filter_by(reviewed=False)\
            .order_by(desc(SafetyFlag.created_at)).limit(limit).all()
    
    @staticmethod
    def mark_flag_reviewed(flag_id: int, reviewer_id: str):
        """Mark a flag as reviewed"""
        flag = SafetyFlag.query.get(flag_id)
        if flag:
            flag.reviewed = True
            flag.reviewed_at = datetime.utcnow()
            flag.reviewed_by = reviewer_id
            db.session.commit()
    
    # Export operations
    @staticmethod
    def export_user_conversations(user_id: str) -> Dict[str, Any]:
        """Export all conversations for a user (for parent review)"""
        user = User.query.get(user_id)
        if not user:
            return {'error': 'User not found'}
        
        conversations = Conversation.query.filter_by(user_id=user_id)\
            .order_by(Conversation.started_at).all()
        
        return {
            'user': user.to_dict(),
            'conversations': [conv.to_dict(include_messages=True) for conv in conversations],
            'exported_at': datetime.utcnow().isoformat(),
            'total_conversations': len(conversations),
            'flagged_conversations': sum(1 for c in conversations if c.is_flagged)
        }
    
    # Parental dashboard operations
    @staticmethod
    def get_user_flags(user_id: str, limit: int = 50) -> List[SafetyFlag]:
        """Get all safety flags for a user (child)"""
        return SafetyFlag.query.filter_by(user_id=user_id)\
            .order_by(desc(SafetyFlag.created_at)).limit(limit).all()
    
    @staticmethod
    def get_recent_conversations(child_user_id: str, limit: int = 20) -> List[Conversation]:
        """Get recent conversations for a child user"""
        return Conversation.query.filter_by(user_id=child_user_id)\
            .order_by(desc(Conversation.started_at)).limit(limit).all()
    
    @staticmethod
    def get_safety_statistics(child_user_id: str) -> Dict[str, Any]:
        """Get safety statistics for a child user"""
        total_conversations = Conversation.query.filter_by(user_id=child_user_id).count()
        flagged_conversations = Conversation.query.filter_by(user_id=child_user_id, is_flagged=True).count()
        total_messages = Message.query.join(Conversation).filter(Conversation.user_id==child_user_id).count()
        flagged_messages = Message.query.join(Conversation).filter(
            Conversation.user_id==child_user_id, 
            Message.safety_status.in_(['block', 'crisis'])
        ).count()
        
        # Get recent activity
        recent_activity = Message.query.join(Conversation)\
            .filter(Conversation.user_id==child_user_id)\
            .order_by(desc(Message.timestamp))\
            .limit(10).all()
        
        return {
            'total_conversations': total_conversations,
            'flagged_conversations': flagged_conversations,
            'total_messages': total_messages,
            'flagged_messages': flagged_messages,
            'flagging_ratio': flagged_messages / total_messages if total_messages > 0 else 0,
            'recent_activity': [msg.to_dict() for msg in recent_activity]
        }
    
    @staticmethod
    def mark_flag_reviewed(flag_id: int, reviewer_id: str):
        """Mark a flag as reviewed by parent"""
        flag = SafetyFlag.query.get(flag_id)
        if flag:
            flag.reviewed = True
            flag.reviewed_at = datetime.utcnow()
            flag.reviewed_by = reviewer_id
            db.session.commit()
            return True
        return False
    
    @staticmethod
    def get_child_users(parent_email: str) -> List[User]:
        """Get all child users associated with a parent email"""
        return User.query.filter_by(parent_email=parent_email, role='user').all()
    
    @staticmethod
    def get_parent_dashboard_data(parent_email: str) -> Dict[str, Any]:
        """Get comprehensive dashboard data for a parent"""
        child_users = DatabaseOperations.get_child_users(parent_email)
        children_data = []
        
        for child in child_users:
            safety_stats = DatabaseOperations.get_safety_statistics(child.id)
            recent_convs = DatabaseOperations.get_recent_conversations(child.id, limit=5)
            
            children_data.append({
                'child': child.to_dict(),
                'safety_stats': safety_stats,
                'recent_conversations': [conv.to_dict() for conv in recent_convs]
            })
        
        # Get all unreviewed flags for parent's children
        child_user_ids = [child.id for child in child_users]
        unreviewed_flags = []
        if child_user_ids:
            unreviewed_flags = SafetyFlag.query.filter(
                SafetyFlag.user_id.in_(child_user_ids),
                SafetyFlag.reviewed == False
            ).order_by(desc(SafetyFlag.created_at)).all()
        
        return {
            'children': children_data,
            'unreviewed_flags': [flag.to_dict() for flag in unreviewed_flags],
            'total_children': len(child_users),
            'total_unreviewed_flags': len(unreviewed_flags)
        }
