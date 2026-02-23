"""
Backend TTS Module - Uses unified TTS engine
Provides speak_text function for Flask API
"""

import os
import sys

# Add modules path for unified TTS
modules_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'modules')
if modules_path not in sys.path:
    sys.path.insert(0, modules_path)

try:
    from tts_unified import (
        UnifiedTTSEngine, TTSConfig, 
        get_tts_engine, speak_text, stop_speech, is_speaking
    )
    TTS_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Unified TTS not available: {e}")
    TTS_AVAILABLE = False


class TTSEngine:
    """
    TTS Engine wrapper for backend
    Uses unified TTS engine internally
    """
    
    def __init__(self):
        if TTS_AVAILABLE:
            self._engine = get_tts_engine()
        else:
            self._engine = None
            self._fallback_init()
    
    def _fallback_init(self):
        """Fallback initialization if unified TTS is not available"""
        try:
            import pyttsx3
            self._pyttsx_engine = pyttsx3.init()
            self._setup_fallback_voice()
        except Exception as e:
            print(f"TTS fallback init failed: {e}")
            self._pyttsx_engine = None
    
    def _setup_fallback_voice(self):
        """Setup female voice for fallback engine"""
        if not self._pyttsx_engine:
            return
        
        voices = self._pyttsx_engine.getProperty('voices')
        female_keywords = ['zira', 'hazel', 'susan', 'samantha', 'female']
        
        for keyword in female_keywords:
            for voice in voices:
                if keyword in voice.name.lower():
                    self._pyttsx_engine.setProperty('voice', voice.id)
                    return
        
        self._pyttsx_engine.setProperty('rate', 175)
        self._pyttsx_engine.setProperty('volume', 0.9)
    
    def speak(self, text: str, blocking: bool = False):
        """Speak text"""
        if self._engine:
            self._engine.speak(text, blocking)
        elif hasattr(self, '_pyttsx_engine') and self._pyttsx_engine:
            if blocking:
                self._pyttsx_engine.say(text)
                self._pyttsx_engine.runAndWait()
            else:
                import threading
                thread = threading.Thread(
                    target=self._fallback_speak,
                    args=(text,),
                    daemon=True
                )
                thread.start()
    
    def _fallback_speak(self, text: str):
        """Fallback async speak"""
        try:
            self._pyttsx_engine.say(text)
            self._pyttsx_engine.runAndWait()
        except Exception as e:
            print(f"TTS error: {e}")
    
    def stop(self):
        """Stop speech"""
        if self._engine:
            self._engine.stop()
        elif hasattr(self, '_pyttsx_engine') and self._pyttsx_engine:
            try:
                self._pyttsx_engine.stop()
            except Exception:
                pass
    
    @property
    def is_speaking(self) -> bool:
        if self._engine:
            return self._engine.is_speaking
        return False


# Global instance
_tts_engine = None


def get_tts() -> TTSEngine:
    """Get or create TTS engine"""
    global _tts_engine
    if _tts_engine is None:
        _tts_engine = TTSEngine()
    return _tts_engine


# Re-export unified functions if available
if TTS_AVAILABLE:
    __all__ = ['TTSEngine', 'get_tts', 'speak_text', 'stop_speech', 'is_speaking']
else:
    # Provide fallback speak_text
    def speak_text(text: str, blocking: bool = False):
        """Speak text using TTS engine"""
        engine = get_tts()
        engine.speak(text, blocking)
    
    def stop_speech():
        """Stop current speech"""
        if _tts_engine:
            _tts_engine.stop()
    
    def is_speaking() -> bool:
        """Check if speaking"""
        if _tts_engine:
            return _tts_engine.is_speaking
        return False
    
    __all__ = ['TTSEngine', 'get_tts', 'speak_text', 'stop_speech', 'is_speaking']
