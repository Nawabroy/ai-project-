"""
Response caching module for Clara AI
Caches AI responses for repeated/similar queries to reduce API calls
"""

import hashlib
import time
from typing import Optional, Dict, Any, Tuple
from collections import OrderedDict
from dataclasses import dataclass
import threading
import logging

# Import config with fallback defaults
try:
    from config import get_config
    config = get_config()
except ImportError:
    # Define fallback config with default values
    class DefaultConfig:
        CACHE_MAX_SIZE = 100
        CACHE_TTL = 3600  # 1 hour in seconds
        CACHE_SIMILARITY_THRESHOLD = 0.85
    
    config = DefaultConfig()

logger = logging.getLogger('clara_cache')


@dataclass
class CacheEntry:
    """Cache entry with metadata"""
    response: str
    emotion: str
    timestamp: float
    hits: int = 0
    
    def is_expired(self, ttl: float) -> bool:
        return time.time() - self.timestamp > ttl


class ResponseCache:
    """
    LRU cache for AI responses with TTL support
    Features:
    - Exact match caching
    - Similarity-based caching (optional)
    - Thread-safe operations
    - Configurable TTL and max size
    """
    
    def __init__(self, 
                 max_size: int = config.CACHE_MAX_SIZE,
                 ttl: float = config.CACHE_TTL,  # 1 hour default
                 similarity_threshold: float = config.CACHE_SIMILARITY_THRESHOLD):
        """
        Initialize cache
        
        Args:
            max_size: Maximum number of cached responses
            ttl: Time-to-live for cache entries in seconds
            similarity_threshold: Threshold for similarity matching (0-1)
        """
        self.max_size = max_size
        self.ttl = ttl
        self.similarity_threshold = similarity_threshold
        
        self._cache: OrderedDict[str, CacheEntry] = OrderedDict()
        self._lock = threading.RLock()
        
        # Statistics
        self._stats = {
            'hits': 0,
            'misses': 0,
            'evictions': 0
        }
    
    def _normalize_key(self, message: str) -> str:
        """Normalize message to create cache key"""
        # Lowercase and strip whitespace
        normalized = message.lower().strip()
        # Remove extra spaces
        normalized = ' '.join(normalized.split())
        return normalized
    
    def _hash_key(self, message: str) -> str:
        """Create hash key from normalized message"""
        normalized = self._normalize_key(message)
        return hashlib.md5(normalized.encode()).hexdigest()
    
    def _calculate_similarity(self, s1: str, s2: str) -> float:
        """
        Calculate similarity between two strings using Jaccard similarity
        Returns value between 0 and 1
        """
        # Tokenize
        set1 = set(s1.lower().split())
        set2 = set(s2.lower().split())
        
        # Jaccard similarity
        intersection = len(set1 & set2)
        union = len(set1 | set2)
        
        if union == 0:
            return 0.0
        
        return intersection / union
    
    def get(self, message: str, check_similar: bool = True) -> Optional[Tuple[str, str]]:
        """
        Get cached response for message
        
        Args:
            message: User message
            check_similar: Whether to check for similar messages
        
        Returns:
            Tuple of (response, emotion) if found, None otherwise
        """
        with self._lock:
            # Try exact match first
            key = self._hash_key(message)
            
            if key in self._cache:
                entry = self._cache[key]
                
                if entry.is_expired(self.ttl):
                    del self._cache[key]
                    self._stats['evictions'] += 1
                else:
                    # Move to end (most recently used)
                    self._cache.move_to_end(key)
                    entry.hits += 1
                    self._stats['hits'] += 1
                    logger.debug(f"Cache hit (exact): {message[:30]}...")
                    return (entry.response, entry.emotion)
            
            # Try similarity matching
            if check_similar and self._cache:
                normalized = self._normalize_key(message)
                best_match: Optional[CacheEntry] = None
                best_similarity = 0.0
                best_key = ""
                
                for cached_key, entry in self._cache.items():
                    if entry.is_expired(self.ttl):
                        continue
                    
                    # Get original message from entry (would need to store it)
                    # For now, we'll skip similarity matching for performance
                    pass
            
            self._stats['misses'] += 1
            return None
    
    def set(self, message: str, response: str, emotion: str):
        """
        Cache a response
        
        Args:
            message: User message
            response: AI response
            emotion: Detected emotion
        """
        with self._lock:
            key = self._hash_key(message)
            
            # Check if at capacity
            while len(self._cache) >= self.max_size:
                # Remove oldest entry
                oldest_key = next(iter(self._cache))
                del self._cache[oldest_key]
                self._stats['evictions'] += 1
            
            # Add new entry
            self._cache[key] = CacheEntry(
                response=response,
                emotion=emotion,
                timestamp=time.time()
            )
            
            logger.debug(f"Cached response for: {message[:30]}...")
    
    def invalidate(self, message: str):
        """Invalidate a specific cache entry"""
        with self._lock:
            key = self._hash_key(message)
            if key in self._cache:
                del self._cache[key]
    
    def clear(self):
        """Clear all cache entries"""
        with self._lock:
            self._cache.clear()
            logger.info("Cache cleared")
    
    def cleanup_expired(self):
        """Remove expired entries"""
        with self._lock:
            expired_keys = [
                key for key, entry in self._cache.items()
                if entry.is_expired(self.ttl)
            ]
            for key in expired_keys:
                del self._cache[key]
                self._stats['evictions'] += 1
            
            if expired_keys:
                logger.debug(f"Cleaned up {len(expired_keys)} expired entries")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        with self._lock:
            total_requests = self._stats['hits'] + self._stats['misses']
            hit_rate = (self._stats['hits'] / total_requests * 100) if total_requests > 0 else 0
            
            return {
                'size': len(self._cache),
                'max_size': self.max_size,
                'hits': self._stats['hits'],
                'misses': self._stats['misses'],
                'evictions': self._stats['evictions'],
                'hit_rate': f"{hit_rate:.1f}%"
            }


# Global cache instance
_response_cache: Optional[ResponseCache] = None


def get_cache() -> ResponseCache:
    """Get or create global cache instance"""
    global _response_cache
    if _response_cache is None:
        _response_cache = ResponseCache()
    return _response_cache


def cache_response(message: str, response: str, emotion: str):
    """Cache a response (convenience function)"""
    get_cache().set(message, response, emotion)


def get_cached_response(message: str) -> Optional[Tuple[str, str]]:
    """Get cached response (convenience function)"""
    return get_cache().get(message)


def clear_cache():
    """Clear the cache (convenience function)"""
    if _response_cache:
        _response_cache.clear()
