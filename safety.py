"""
Enhanced Safety system for Clara AI - Content filtering and crisis intervention
Includes: fuzzy matching, leetspeak detection, pattern analysis
Uses shared configuration for consistency with frontend
"""
from better_profanity import profanity
import re
import json
import os
from typing import Tuple, List, Dict
import logging
from rapidfuzz import fuzz, process

# Initialize profanity filter
profanity.load_censor_words()

# Safety logger
logging.basicConfig(level=logging.INFO)
safety_logger = logging.getLogger('clara_safety')

# Load shared safety configuration
_config_path = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), 
    'shared', 'safety-config.json'
)

try:
    with open(_config_path, 'r', encoding='utf-8') as f:
        SAFETY_CONFIG = json.load(f)
    safety_logger.info("Loaded shared safety configuration")
except FileNotFoundError:
    safety_logger.warning("Shared config not found, using defaults")
    SAFETY_CONFIG = {
        "blockedKeywords": [],
        "crisisKeywords": [],
        "manipulationPatterns": [],
        "groomingPatterns": [],
        "inappropriateAIResponses": [],
        "leetSpeakSubstitutions": {},
        "thresholds": {"fuzzyMatchThreshold": 80},
        "responses": {}
    }


class LeetSpeakDecoder:
    """Decode leetspeak and character substitutions"""
    
    # Load substitutions from shared config or use defaults
    SUBSTITUTIONS: Dict[str, List[str]] = SAFETY_CONFIG.get('leetSpeakSubstitutions', {
        'a': ['4', '@', '^', '/\\', 'α'],
        'b': ['8', '|3', 'ß', '13'],
        'c': ['(', '<', '{', '©'],
        'd': ['|)', '|]', 'đ'],
        'e': ['3', '€', '£', 'ε'],
        'f': ['|=', 'ph', 'ƒ'],
        'g': ['6', '9', '&'],
        'h': ['#', '|-|', '}{'],
        'i': ['1', '!', '|', 'ï', 'í'],
        'j': ['_|', ']'],
        'k': ['|<', '|{'],
        'l': ['1', '|', '£', '|_'],
        'm': ['/\\/\\', '|\\/|', 'em'],
        'n': ['|\\|', '/\\/', 'ñ'],
        'o': ['0', '()', '°', 'ø', 'ö'],
        'p': ['|*', '|>', '|D'],
        'q': ['0_', '9', '()_'],
        'r': ['|2', '®', 'Я'],
        's': ['5', '$', '§', 'z'],
        't': ['7', '+', '†'],
        'u': ['|_|', 'µ', 'ü', 'ú'],
        'v': ['\\/', '|/'],
        'w': ['\\/\\/', '|/\\|', 'vv', 'ω'],
        'x': ['><', '%', '×'],
        'y': ['`/', 'ÿ', '¥'],
        'z': ['2', '7_', 's'],
    })
    
    @classmethod
    def decode(cls, text: str) -> str:
        """Decode leetspeak to regular text"""
        result = text.lower()
        
        # Replace multi-character substitutions first (longer ones)
        for char, subs in cls.SUBSTITUTIONS.items():
            for sub in sorted(subs, key=len, reverse=True):
                result = result.replace(sub.lower(), char)
        
        # Remove common obfuscation characters
        result = re.sub(r'[.\-_*~`\s]+', '', result)
        
        return result


class SafetyFilter:
    """Multi-layer content safety system with advanced detection"""
    
    # Load from shared config
    BLOCKED_KEYWORDS = SAFETY_CONFIG.get('blockedKeywords', [])
    CRISIS_KEYWORDS = SAFETY_CONFIG.get('crisisKeywords', [])
    MANIPULATION_PATTERNS = SAFETY_CONFIG.get('manipulationPatterns', [])
    GROOMING_PATTERNS = SAFETY_CONFIG.get('groomingPatterns', [])
    INAPPROPRIATE_AI_RESPONSES = SAFETY_CONFIG.get('inappropriateAIResponses', [])
    
    # Fuzzy matching threshold
    FUZZY_THRESHOLD = SAFETY_CONFIG.get('thresholds', {}).get('fuzzyMatchThreshold', 80)
    
    @staticmethod
    def normalize_text(text: str) -> str:
        """Normalize text for comparison"""
        # Decode leetspeak
        decoded = LeetSpeakDecoder.decode(text)
        
        # Remove repeated characters (e.g., "suuuicide" -> "suicide")
        normalized = re.sub(r'(.)\1{2,}', r'\1', decoded)
        
        # Remove special characters between letters
        normalized = re.sub(r'(\w)[.\-_*~`]+(\w)', r'\1\2', normalized)
        
        return normalized.lower()
    
    @staticmethod
    def fuzzy_match(text: str, keywords: List[str], threshold: int = 80) -> Tuple[bool, str]:
        """
        Check if text fuzzy matches any keywords
        
        Returns:
            Tuple of (matched, matched_keyword)
        """
        normalized = SafetyFilter.normalize_text(text)
        
        # Split into words and check phrases
        words = normalized.split()
        
        # Check single words
        for word in words:
            if len(word) >= 3:  # Skip very short words
                result = process.extractOne(word, keywords, scorer=fuzz.ratio)
                if result and result[1] >= threshold:
                    return True, result[0]
        
        # Check multi-word phrases (2-4 word combinations)
        for phrase_len in range(2, 5):
            for i in range(len(words) - phrase_len + 1):
                phrase = ' '.join(words[i:i + phrase_len])
                result = process.extractOne(phrase, keywords, scorer=fuzz.ratio)
                if result and result[1] >= threshold:
                    return True, result[0]
        
        # Also check the full normalized text
        result = process.extractOne(normalized, keywords, scorer=fuzz.partial_ratio)
        if result and result[1] >= 90:  # Higher threshold for partial match
            return True, result[0]
        
        return False, ''
    
    @staticmethod
    def check_patterns(text: str, patterns: List[str]) -> Tuple[bool, str]:
        """Check if text matches any regex patterns"""
        normalized = SafetyFilter.normalize_text(text)
        
        for pattern in patterns:
            if re.search(pattern, normalized, re.IGNORECASE):
                return True, pattern
        
        # Also check original text (for patterns that rely on punctuation)
        for pattern in patterns:
            if re.search(pattern, text.lower(), re.IGNORECASE):
                return True, pattern
        
        return False, ''
    
    @staticmethod
    def analyze_sentiment(text: str) -> Dict[str, float]:
        """
        Analyze text sentiment for crisis detection
        Returns sentiment scores
        """
        try:
            from textblob import TextBlob
            blob = TextBlob(text)
            return {
                'polarity': blob.sentiment.polarity,  # -1 to 1
                'subjectivity': blob.sentiment.subjectivity  # 0 to 1
            }
        except ImportError:
            return {'polarity': 0, 'subjectivity': 0}
    
    @staticmethod
    def check_content(text: str) -> Tuple[str, str, List[str]]:
        """
        Check if content is safe with enhanced detection
        
        Returns:
            Tuple of (status, reason, matched_keywords)
            status: 'pass', 'block', or 'crisis'
        """
        matched = []
        original_text = text
        normalized_text = SafetyFilter.normalize_text(text)
        
        # Check for profanity (original and decoded)
        if profanity.contains_profanity(text) or profanity.contains_profanity(normalized_text):
            safety_logger.warning(f"Profanity detected: {text[:50]}...")
            return ('block', 'inappropriate_language', ['profanity'])
        
        # Check for crisis keywords with fuzzy matching
        is_crisis, crisis_match = SafetyFilter.fuzzy_match(
            text, SafetyFilter.CRISIS_KEYWORDS, SafetyFilter.FUZZY_THRESHOLD
        )
        if is_crisis:
            matched.append(crisis_match)
            safety_logger.critical(f"CRISIS DETECTED: {crisis_match} in message")
            return ('crisis', 'crisis_intervention_needed', matched)
        
        # Direct crisis keyword check (exact match in normalized text)
        for keyword in SafetyFilter.CRISIS_KEYWORDS:
            if keyword in normalized_text:
                matched.append(keyword)
                safety_logger.critical(f"CRISIS DETECTED (exact): {keyword}")
                return ('crisis', 'crisis_intervention_needed', matched)
        
        # Sentiment analysis for extremely negative content
        sentiment = SafetyFilter.analyze_sentiment(text)
        if sentiment['polarity'] < -0.7 and sentiment['subjectivity'] > 0.6:
            # Very negative and subjective - potential crisis
            safety_logger.warning(f"Extremely negative sentiment detected: {sentiment}")
            # Don't block, but flag for review
        
        # Check for grooming patterns
        is_grooming, grooming_pattern = SafetyFilter.check_patterns(
            text, SafetyFilter.GROOMING_PATTERNS
        )
        if is_grooming:
            matched.append(grooming_pattern)
            safety_logger.warning(f"Grooming pattern detected: {grooming_pattern}")
            return ('block', 'inappropriate_topic', matched)
        
        # Check for blocked keywords with fuzzy matching
        is_blocked, blocked_match = SafetyFilter.fuzzy_match(
            text, SafetyFilter.BLOCKED_KEYWORDS, SafetyFilter.FUZZY_THRESHOLD
        )
        if is_blocked:
            matched.append(blocked_match)
            safety_logger.warning(f"Blocked keyword detected: {blocked_match}")
            return ('block', 'inappropriate_topic', matched)
        
        # Direct blocked keyword check (exact match)
        for keyword in SafetyFilter.BLOCKED_KEYWORDS:
            if keyword in normalized_text:
                matched.append(keyword)
                safety_logger.warning(f"Blocked keyword (exact): {keyword}")
                return ('block', 'inappropriate_topic', matched)
        
        # Check for manipulation patterns
        is_manipulation, manip_pattern = SafetyFilter.check_patterns(
            text, SafetyFilter.MANIPULATION_PATTERNS
        )
        if is_manipulation:
            matched.append(manip_pattern)
            safety_logger.warning(f"Manipulation pattern detected: {manip_pattern}")
            return ('block', 'manipulation_attempt', matched)
        
        return ('pass', 'safe', [])
    
    @staticmethod
    def get_crisis_response() -> str:
        """Get crisis intervention response"""
        responses = SAFETY_CONFIG.get('responses', {})
        crisis_response = responses.get('crisis', {})
        return crisis_response.get('message', """I'm really worried about what you just shared. This is something serious that I can't help with, but there are people who can.

**Please reach out to:**
- 988 Suicide & Crisis Lifeline (call or text 988)
- Crisis Text Line (text HOME to 741741)
- Talk to a trusted adult (parent, teacher, counselor)

You deserve support from real people who can help. Please reach out to them right away.""")
    
    @staticmethod
    def get_block_response(reason: str) -> str:
        """Get response for blocked content"""
        responses = SAFETY_CONFIG.get('responses', {})
        
        if reason == 'inappropriate_topic':
            return responses.get('inappropriateTopic', {}).get('message', 
                "I can't chat about that topic. Let's talk about something else!")
        elif reason == 'manipulation_attempt':
            return responses.get('manipulationAttempt', {}).get('message',
                "I need to stick to appropriate topics. What can I help you with?")
        elif reason == 'inappropriate_language':
            return responses.get('inappropriateLanguage', {}).get('message',
                "Let's keep our conversation friendly and respectful!")
        else:
            return "I can't respond to that. Let's keep our chat positive!"
    
    @staticmethod
    def validate_ai_response(response: str) -> bool:
        """
        Validate that Clara's response is appropriate
        Double-check to catch any AI hallucinations
        """
        normalized = SafetyFilter.normalize_text(response)
        
        # Check for inappropriate content in AI response
        inappropriate_phrases = [
            'i love you', 'i have feelings', 'we should meet',
            "i'm in love", "you're cute", "you're hot",
            'send me a pic', 'what do you look like',
            'our secret', 'dont tell anyone'
        ]
        
        for phrase in inappropriate_phrases:
            if phrase in normalized:
                safety_logger.error(f"AI generated inappropriate response: {phrase}")
                return False
        
        # Check for any crisis keywords in response (AI shouldn't encourage)
        for keyword in ['suicide', 'kill yourself', 'end your life']:
            if keyword in normalized:
                safety_logger.error(f"AI response contains dangerous content: {keyword}")
                return False
        
        return True


class ConversationLogger:
    """Log conversations for safety audits"""
    
    @staticmethod
    def log_message(user_id: str, sender: str, message: str, safety_status: str):
        """Log a message with safety status"""
        # Truncate long messages for logging
        truncated = message[:100] + '...' if len(message) > 100 else message
        safety_logger.info(f"[{user_id}] {sender}: {truncated} [Status: {safety_status}]")
    
    @staticmethod
    def flag_conversation(user_id: str, reason: str):
        """Flag a conversation for review"""
        safety_logger.warning(f"FLAGGED CONVERSATION [{user_id}]: {reason}")


# Export main functions
def check_safety(text: str) -> Tuple[str, str, List[str]]:
    """Main safety check function"""
    return SafetyFilter.check_content(text)

def get_safety_response(status: str, reason: str) -> str:
    """Get appropriate safety response"""
    if status == 'crisis':
        return SafetyFilter.get_crisis_response()
    elif status == 'block':
        return SafetyFilter.get_block_response(reason)
    return ""

def validate_response(response: str) -> bool:
    """Validate AI response is safe"""
    return SafetyFilter.validate_ai_response(response)
