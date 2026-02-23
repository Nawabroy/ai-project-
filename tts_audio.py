"""
TTS Audio Generator for Frontend
Generates audio files from text for browser playback
"""

import os
import io
import tempfile
import logging
from pathlib import Path

logger = logging.getLogger('clara_tts_audio')

# Try to use gTTS for web-friendly audio generation
try:
    from gtts import gTTS
    GTTS_AVAILABLE = True
except ImportError:
    GTTS_AVAILABLE = False
    logger.warning("gTTS not available - install with: pip install gtts")

# Fallback to pyttsx3 with file export
try:
    import pyttsx3
    PYTTSX3_AVAILABLE = True
except ImportError:
    PYTTSX3_AVAILABLE = False


def generate_audio_file(text: str, output_path: str = None) -> str:
    """
    Generate audio file from text
    
    Args:
        text: Text to convert to speech
        output_path: Output file path (if None, creates temp file)
    
    Returns:
        Path to generated audio file
    """
    if not output_path:
        # Create temp file
        temp_dir = tempfile.gettempdir()
        output_path = os.path.join(temp_dir, f"clara_tts_{hash(text)}.mp3")
    
    try:
        if GTTS_AVAILABLE:
            # Use gTTS (generates MP3, works in all browsers)
            tts = gTTS(text=text, lang='en', slow=False)
            tts.save(output_path)
            logger.info(f"Generated audio with gTTS: {output_path}")
            return output_path
        
        elif PYTTSX3_AVAILABLE:
            # Fallback to pyttsx3 (limited format support)
            engine = pyttsx3.init()
            
            # Try to set female voice
            voices = engine.getProperty('voices')
            for voice in voices:
                if 'zira' in voice.name.lower() or 'female' in voice.name.lower():
                    engine.setProperty('voice', voice.id)
                    break
            
            engine.save_to_file(text, output_path)
            engine.runAndWait()
            logger.info(f"Generated audio with pyttsx3: {output_path}")
            return output_path
        
        else:
            logger.error("No TTS engine available for audio generation")
            return None
            
    except Exception as e:
        logger.error(f"Error generating audio: {e}")
        return None


def generate_audio_bytes(text: str) -> bytes:
    """
    Generate audio as bytes (for direct HTTP response)
    
    Args:
        text: Text to convert to speech
    
    Returns:
        Audio file bytes
    """
    try:
        if GTTS_AVAILABLE:
            tts = gTTS(text=text, lang='en', slow=False)
            audio_bytes = io.BytesIO()
            tts.write_to_fp(audio_bytes)
            audio_bytes.seek(0)
            return audio_bytes.read()
        else:
            # Fallback: generate temp file and read it
            temp_file = generate_audio_file(text)
            if temp_file and os.path.exists(temp_file):
                with open(temp_file, 'rb') as f:
                    audio_data = f.read()
                os.remove(temp_file)  # Clean up
                return audio_data
            return None
            
    except Exception as e:
        logger.error(f"Error generating audio bytes: {e}")
        return None
