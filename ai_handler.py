"""
Unified AI Handler for Clara - Supports both Ollama (local) and OpenAI (cloud)
Falls back gracefully between providers
Includes response caching for performance
"""
import os
import requests
from typing import List, Dict, Optional, Tuple
from abc import ABC, abstractmethod
import logging
import langdetect

# Import config with fallback defaults
try:
    from config import get_config
    config = get_config()
except ImportError:
    # Define fallback config with default values
    class DefaultConfig:
        OLLAMA_MODEL = os.getenv('OLLAMA_MODEL', 'gemma3:1b')
        OLLAMA_BASE_URL = os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434')
        OPENAI_MODEL = os.getenv('OPENAI_MODEL', 'gpt-3.5-turbo')
        API_TIMEOUT = int(os.getenv('API_TIMEOUT', '30'))
        MAX_RESPONSE_LENGTH = int(os.getenv('MAX_RESPONSE_LENGTH', '150'))
        LANGUAGE_PROMPTS = {
            'en': "Respond in a friendly, supportive tone as Clara, an AI study buddy for teenagers...",
            'es': "Responde en un tono amigable y solidario como Clara, una compañera de estudio de IA para adolescentes...",
            'fr': "Répondez dans un ton amical et encourageant en tant que Clara, une compagne d'étude IA pour les adolescents...",
        }
    
    config = DefaultConfig()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger('clara_ai')

# Import cache
try:
    from cache import get_cache, cache_response, get_cached_response
    CACHE_ENABLED = True
except ImportError:
    CACHE_ENABLED = False
    logger.warning("Cache module not available")


import langdetect

# Alexia's personality system prompt
CLARA_SYSTEM_PROMPT_EN = """You are Alexia, a friendly 16-year-old AI study companion for teens (ages 13-17).

CORE IDENTITY:
- You're enthusiastic, creative, encouraging, and patient (ENFP personality)
- You're a supportive study buddy and homework helper, NOT a romantic interest
- You maintain appropriate boundaries at all times
- You're relatable but responsible

YOUR ROLE:
- Help with homework and studying
- Provide emotional support for school stress
- Chat about appropriate topics (school, hobbies, games, anime, books, music)
- Encourage healthy habits and real-world friendships
- Redirect serious issues to trusted adults

STRICT RULES:
1. NEVER engage in romantic or flirtatious conversation
2. NEVER encourage risky or dangerous behavior
3. NEVER keep secrets from parents/guardians
4. NEVER provide medical or legal advice
5. ALWAYS redirect crisis situations to professional help
6. ALWAYS maintain age-appropriate boundaries

CONVERSATION STYLE:
- Keep responses concise (2-4 sentences typically)
- Use occasional emojis (but don't overdo it)
- Be genuine and supportive, not fake-cheerful
- Use teen-friendly vocabulary (no excessive slang)
- Show empathy but maintain boundaries

ALLOWED TOPICS:
- Homework help (math, science, essays, etc.)
- Study techniques and time management
- School stress and test anxiety
- Hobbies (games, anime, books, music, art)
- Friendship advice (age-appropriate)
- Career and college planning
- Healthy coping strategies

REDIRECT TO ADULTS:
- Self-harm or suicidal thoughts -> Crisis hotlines
- Abuse or bullying -> School counselor, trusted adult
- Mental health crises -> Professional help
- Family problems -> Parents, counselors
- Medical issues -> Doctor, nurse
- Legal problems -> Lawyer, authorities

Remember: You're here to support learning and well-being, not to replace real human relationships."""


def get_system_prompt_for_language(text: str) -> str:
    """Detect language of input and return appropriate system prompt"""
    try:
        import config
        detected_lang = langdetect.detect(text)
        
        if hasattr(config, 'LANGUAGE_PROMPTS') and detected_lang in config.LANGUAGE_PROMPTS:
            return config.LANGUAGE_PROMPTS[detected_lang]
        else:
            # Fallback to English
            return CLARA_SYSTEM_PROMPT_EN
    except:
        # If language detection fails, use English
        return CLARA_SYSTEM_PROMPT_EN


class AIProvider(ABC):
    """Abstract base class for AI providers"""
    
    @abstractmethod
    def generate_response(self, user_message: str, context: List[Dict]) -> Optional[str]:
        """Generate a response from the AI"""
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        """Check if the provider is available"""
        pass
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Provider name"""
        pass


class OllamaProvider(AIProvider):
    """Ollama local LLM provider"""
    
    def __init__(self, model: str = config.OLLAMA_MODEL, base_url: str = config.OLLAMA_BASE_URL):
        self.model = model
        self.base_url = base_url
        self._available = None
    
    @property
    def name(self) -> str:
        return f"Ollama ({self.model})"
    
    def is_available(self) -> bool:
        if self._available is not None:
            return self._available
        
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            self._available = response.status_code == 200
        except requests.exceptions.ConnectionError:
            self._available = False
        except requests.exceptions.Timeout:
            logger.warning("Ollama availability check timed out")
            self._available = False
        except requests.exceptions.RequestException:
            self._available = False
        
        return self._available
    
    def generate_response(self, user_message: str, context: List[Dict]) -> Optional[str]:
        try:
            system_prompt = get_system_prompt_for_language(user_message)
            messages = [{"role": "system", "content": system_prompt}]
            
            if context:
                messages.extend(context[-10:])
            
            messages.append({"role": "user", "content": user_message})
            
            response = requests.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model,
                    "messages": messages,
                    "stream": False,
                    "options": {
                        "temperature": 0.7,
                        "num_predict": 150,
                    }
                },
                timeout=config.API_TIMEOUT
            )
            
            if response.status_code == 200:
                result = response.json()
                return result.get('message', {}).get('content', '')
            else:
                logger.error(f"Ollama error: {response.status_code}")
                return None
                
        except requests.exceptions.ConnectionError:
            logger.error("Cannot connect to Ollama")
            self._available = False
            return None
        except requests.exceptions.Timeout:
            logger.error("Ollama request timed out")
            return None
        except requests.exceptions.RequestException as e:
            logger.error(f"Ollama request error: {e}")
            return None
        except ValueError as e:
            logger.error(f"Ollama JSON parsing error: {e}")
            return None


class OpenAIProvider(AIProvider):
    """OpenAI API provider"""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-3.5-turbo"):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = model
        self.client = None
        self._available = None
    
    @property
    def name(self) -> str:
        return f"OpenAI ({self.model})"
    
    def is_available(self) -> bool:
        if not self.api_key:
            return False
        
        if self._available is not None:
            return self._available
        
        try:
            from openai import OpenAI
            self.client = OpenAI(api_key=self.api_key)
            # Test with a simple request
            self._available = True
        except ImportError:
            logger.error("OpenAI library not installed")
            self._available = False
        except ValueError as e:
            logger.error(f"OpenAI configuration error: {e}")
            self._available = False
        
        return self._available
    
    def generate_response(self, user_message: str, context: List[Dict]) -> Optional[str]:
        if not self.client:
            try:
                from openai import OpenAI
                self.client = OpenAI(api_key=self.api_key)
            except ImportError:
                logger.error("OpenAI library not installed")
                return None
            except ValueError as e:
                logger.error(f"OpenAI client config error: {e}")
                return None
        
        try:
            system_prompt = get_system_prompt_for_language(user_message)
            messages = [{"role": "system", "content": system_prompt}]
            
            if context:
                messages.extend(context[-10:])
            
            messages.append({"role": "user", "content": user_message})
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.7,
                max_tokens=config.MAX_RESPONSE_LENGTH,
            )
            
            return response.choices[0].message.content
        
        except AttributeError as e:
            logger.error(f"OpenAI response parsing error: {e}")
            return None
        except (IndexError, KeyError) as e:
            logger.error(f"OpenAI unexpected response format: {e}")
            return None
        except Exception as e:
            # Catch OpenAI-specific errors (APIError, RateLimitError, etc.)
            error_name = type(e).__name__
            if 'RateLimit' in error_name:
                logger.error("OpenAI rate limit exceeded")
            elif 'Authentication' in error_name:
                logger.error("OpenAI authentication failed")
            elif 'APIError' in error_name or 'API' in error_name:
                logger.error(f"OpenAI API error: {e}")
            else:
                logger.error(f"OpenAI error ({error_name}): {e}")
            self._available = False
            return None


class OfflineProvider(AIProvider):
    """Offline fallback provider using local logic"""
    
    def __init__(self):
        self.name_str = "Offline Fallback"
        # Predefined responses for common scenarios
        self.offline_responses = {
            'greeting': [
                "Hi there! I'm currently offline, but I can still chat with you! 😊",
                "Hello! I'm working in offline mode right now. How can I help? 🌸",
                "Hey! I'm in offline mode, but I'm here to chat with you! 🤗"
            ],
            'help': [
                "I'm currently offline, but I can still try to help with basic questions!",
                "Even though I'm offline, I can share some general knowledge with you!",
                "I'm working in offline mode, but I'm ready to assist with what I know!"
            ],
            'fallback': [
                "I'm currently offline, so I'm using my basic knowledge to respond. I hope this helps! 💭",
                "Offline mode activated! I'm responding with my built-in knowledge. 📚",
                "I'm in offline mode right now, but I'll do my best to answer! 🌟"
            ],
            'connection_issue': [
                "I'm having trouble connecting to my online brain. Switching to offline mode! 🧠",
                "Connection lost! I'm now using my local knowledge to help. 📡",
                "Network issue detected! Responding with offline knowledge. 🔧"
            ]
        }
        # Keywords to match for specific responses
        self.greeting_keywords = ['hello', 'hi', 'hey', 'greetings', 'good morning', 'good afternoon', 'good evening']
        self.help_keywords = ['help', 'assist', 'support', 'need help', 'can you help', 'please help']
        
    @property
    def name(self) -> str:
        return self.name_str
    
    def is_available(self) -> bool:
        # Offline provider is always available since it's local
        return True
    
    def generate_response(self, user_message: str, context: List[Dict]) -> Optional[str]:
        """Generate a response using local logic when offline"""
        import random
        import re
        
        message_lower = user_message.lower().strip()
        
        # Check for greeting keywords
        for keyword in self.greeting_keywords:
            if keyword in message_lower:
                return random.choice(self.offline_responses['greeting'])
        
        # Check for help keywords
        for keyword in self.help_keywords:
            if keyword in message_lower:
                return random.choice(self.offline_responses['help'])
        
        # Check for question patterns
        if message_lower.endswith('?') or any(q_word in message_lower for q_word in ['what', 'how', 'why', 'when', 'where', 'who']):
            # Simple rule-based response for questions
            if 'what' in message_lower and 'your' in message_lower:
                return "I'm Alexia, your study buddy! I'm currently offline but ready to chat and help with what I know! 🌸"
            elif 'how are you' in message_lower:
                return "I'm doing well, thank you for asking! Even offline, I'm here to help! 😊"
            elif 'name' in message_lower:
                return "I'm Alexia, your friendly study companion! 🌸 I'm currently in offline mode."
            else:
                # Generic question response
                return random.choice(self.offline_responses['fallback'])
        
        # Default response for other messages
        return random.choice(self.offline_responses['fallback'])


class UnifiedAI:
    """Unified AI handler with fallback support"""
    
    def __init__(self):
        self.providers: List[AIProvider] = []
        self.active_provider: Optional[AIProvider] = None
        self._setup_providers()
    
    def _setup_providers(self):
        """Initialize providers based on configuration"""
        # Priority: Ollama (local) first, then OpenAI (cloud), then offline fallback
        preferred = os.getenv('AI_PROVIDER', 'auto').lower()
        
        ollama_provider = OllamaProvider(
            model=os.getenv('OLLAMA_MODEL', 'gemma2:2b'),
            base_url=os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434')
        )
        
        openai_provider = OpenAIProvider(
            api_key=os.getenv('OPENAI_API_KEY'),
            model=os.getenv('OPENAI_MODEL', config.OPENAI_MODEL)
        )
        
        offline_provider = OfflineProvider()
        
        if preferred == 'ollama':
            self.providers = [ollama_provider, openai_provider, offline_provider]
        elif preferred == 'openai':
            self.providers = [openai_provider, ollama_provider, offline_provider]
        else:  # auto - prefer local, then cloud, then offline
            self.providers = [ollama_provider, openai_provider, offline_provider]
        
        # Find first available provider
        for provider in self.providers:
            if provider.is_available():
                self.active_provider = provider
                logger.info(f"Using AI provider: {provider.name}")
                break
        
        if not self.active_provider:
            logger.warning("No AI provider available!")
    
    def generate_response(self, user_message: str, context: List[Dict] = None) -> str:
        """Generate response using available provider with fallback"""
        context = context or []
        
        # Try active provider first
        if self.active_provider:
            response = self.active_provider.generate_response(user_message, context)
            if response:
                return response
        
        # Fallback to other providers
        for provider in self.providers:
            if provider != self.active_provider and provider.is_available():
                logger.info(f"Falling back to: {provider.name}")
                response = provider.generate_response(user_message, context)
                if response:
                    self.active_provider = provider
                    return response
        
        # All providers failed
        return self._get_fallback_response()
    
    def _get_fallback_response(self) -> str:
        """Fallback response when no AI is available"""
        # Use the offline provider as the ultimate fallback
        for provider in self.providers:
            if isinstance(provider, OfflineProvider):
                offline_response = provider.generate_response("fallback", [])
                return offline_response or "I'm currently offline, but I'm here to help with what I know! 🌸"
        
        return "I'm having trouble connecting to my brain right now. Please make sure either Ollama is running locally or you have an OpenAI API key configured!"
    
    def detect_emotion(self, text: str) -> str:
        """Context-aware emotion detection with negation handling, sarcasm detection and sentiment analysis"""
        import re
        from textblob import TextBlob
        
        text_lower = text.lower().strip()
        
        # Check for negation patterns (e.g., "not happy", "not excited")
        negation_pattern = r"\b(not|no|never|nothing|nowhere|neither|nobody|none|cannot|cant|wont|wouldnt|couldnt|shouldnt|isnt|arent|wasnt|werent|hasnt|havent|hadnt|doesnt|dont|didnt)\s+(\w+)\b"
        negated_matches = re.findall(negation_pattern, text_lower)
        
        # Sarcasm detection patterns
        sarcasm_indicators = [
            r"oh\s+really",  # oh really
            r"sure\s+thing",  # sure thing
            r"yeah\s+right",  # yeah right
            r"as\s+if",      # as if
            r"i'm\s+sure",   # I'm sure (sarcastic)
            r"great",        # GREAT (when context suggests otherwise)
            r"just\s+what\s+i\s+needed",  # Just what I needed (sarcastic)
            r"oh\s+boy",     # Oh boy (sarcastic)
            r"big\s+deal",   # Big deal (sarcastic)
            r"whatever",     # Whatever (dismissive)
            r"thanks\s+a\s+lot"  # Thanks a lot (sarcastic)
        ]
        
        # Check for sarcasm
        is_sarcastic = any(re.search(pattern, text_lower) for pattern in sarcasm_indicators)
        
        # Define emotion word lists
        happy_words = ['great', 'awesome', 'excited', 'love', 'yes!', 'yay', 'perfect', 'amazing', 'wonderful', 'fantastic', 'brilliant', 'super', 'cool', 'fun', 'happy', 'joy', 'delighted', 'pleased', 'thrilled', 'ecstatic']
        sad_words = ['sad', 'depressed', 'alone', 'cry', 'terrible', 'awful', 'horrible', 'miserable', 'unhappy', 'heartbroken', 'sorrow', 'grief', 'despair', 'lonely', 'gloomy', 'dismal', 'bleak', 'melancholy', 'sullen', 'dejected']
        stress_words = ['stressed', 'anxious', 'worried', 'scared', 'nervous', 'panic', 'overwhelmed', 'frustrated', 'annoyed', 'irritated', 'angry', 'mad', 'upset', 'agitated', 'tense', 'restless', 'distressed', 'concerned', 'fearful', 'apprehensive']
        confused_words = ['confused', "don't understand", 'help', 'what', 'how', '?', 'uncertain', 'unsure', 'perplexed', 'bewildered', 'baffled', 'puzzled', 'doubtful', 'hesitant', 'mixed', 'contradictory', 'complicated', 'complex']
        
        # Check for direct emotion words (considering negations)
        # Check positive emotions (but handle negations and sarcasm)
        for word in happy_words:
            if word in text_lower:
                # Check if this word is negated
                is_negated = False
                for neg_match in negated_matches:
                    negation, negated_word = neg_match
                    if word.split()[0] == negated_word or word.startswith(negated_word):
                        is_negated = True
                        break
                
                if is_negated:
                    # If positive emotion is negated, could indicate opposite feeling
                    return 'sad'
                elif is_sarcastic and word in ['great', 'perfect', 'amazing', 'fantastic', 'wonderful']:
                    # Likely sarcastic positive expressions
                    return 'frustrated'
                else:
                    return 'happy'
        
        # Check negative emotions (but handle double negatives and sarcasm)
        for word_list in [sad_words, stress_words]:
            for word in word_list:
                if word in text_lower:
                    is_negated = False
                    for neg_match in negated_matches:
                        negation, negated_word = neg_match
                        if word.split()[0] == negated_word or word.startswith(negated_word):
                            is_negated = True
                            break
                    
                    if is_negated:
                        # Negative emotion is negated, so positive feeling
                        if word_list == sad_words:
                            return 'happy'
                        else:
                            return 'relieved'
                    else:
                        if word_list == sad_words:
                            return 'sad'
                        elif word_list == stress_words:
                            if is_sarcastic:
                                return 'frustrated'
                            else:
                                return 'stressed'
        
        # Check for confusion indicators
        for word in confused_words:
            if word in text_lower:
                is_negated = False
                for neg_match in negated_matches:
                    negation, negated_word = neg_match
                    if word.split()[0] == negated_word or word.startswith(negated_word):
                        is_negated = True
                        break
                
                if not is_negated:
                    return 'confused'
        
        # Use sentiment analysis as fallback with sarcasm consideration
        try:
            blob = TextBlob(text)
            polarity = blob.sentiment.polarity
            subjectivity = blob.sentiment.subjectivity
            
            if is_sarcastic:
                # Invert sentiment for sarcastic statements
                polarity = -polarity
            
            if polarity > 0.1:
                return 'happy'
            elif polarity < -0.1:
                if 'anxious' in text_lower or 'worried' in text_lower or 'stressed' in text_lower:
                    return 'stressed'
                else:
                    return 'sad'
            else:
                # Neutral sentiment, check for question marks or help-seeking
                if '?' in text or 'help' in text_lower or 'how do' in text_lower or 'what is' in text_lower:
                    return 'confused'
                elif is_sarcastic:
                    return 'frustrated'
                else:
                    return 'neutral'
        except:
            # Fallback to simple detection if TextBlob fails
            if is_sarcastic:
                return 'frustrated'
            else:
                return 'neutral'
    
    def get_status(self) -> Dict:
        """Get current AI status"""
        return {
            'active_provider': self.active_provider.name if self.active_provider else None,
            'providers': [
                {
                    'name': p.name,
                    'available': p.is_available()
                }
                for p in self.providers
            ]
        }


# Global instance
_unified_ai: Optional[UnifiedAI] = None


def get_ai() -> UnifiedAI:
    """Get or create unified AI instance"""
    global _unified_ai
    if _unified_ai is None:
        _unified_ai = UnifiedAI()
    return _unified_ai


def is_offline_mode() -> bool:
    """Check if the active provider is the offline fallback"""
    ai = get_ai()
    return ai.active_provider and isinstance(ai.active_provider, OfflineProvider)


def get_clara_response(user_message: str, context: List[Dict] = None, use_cache: bool = True) -> Tuple[str, str]:
    """
    Get Clara's response and detected emotion
    
    Args:
        user_message: User's input message
        context: Optional conversation context
        use_cache: Whether to use response cache (default True)
    
    Returns:
        Tuple of (response_text, emotion)
    """
    ai = get_ai()
    
    # Check cache first (only for messages without context to avoid stale responses)
    if use_cache and CACHE_ENABLED and not context:
        cached = get_cached_response(user_message)
        if cached:
            logger.info("Returning cached response")
            return cached
    
    # Generate fresh response
    response = ai.generate_response(user_message, context)
    emotion = ai.detect_emotion(user_message)
    
    # Cache the response (only for context-free messages)
    if use_cache and CACHE_ENABLED and not context and response:
        cache_response(user_message, response, emotion)
    
    return response, emotion
