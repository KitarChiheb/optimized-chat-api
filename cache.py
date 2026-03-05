"""Utilities for caching complete LLM responses with a simple TTL mechanism."""

from __future__ import annotations

import time
from typing import Dict, Tuple


class InMemoryCache:
    """Simple cache that stores full LLM responses alongside timestamps."""

    def __init__(self, ttl_seconds: int = 3600) -> None:
        """Initialize the cache store.

        Args:
            ttl_seconds: Number of seconds a cached response stays valid.

        Returns:
            None. The constructor only prepares in-memory structures for later use.
        """
        self._ttl_seconds: int = ttl_seconds
        self._store: Dict[str, Tuple[str, float]] = {}

    def _build_key(self, model: str, temperature: float, prompt: str) -> str:
        """Create a reproducible key from the identifying prompt attributes.

        Args:
            model: Model identifier so each configuration has an isolated cache line.
            temperature: Temperature so deterministic and creative runs do not mix.
            prompt: The user's raw prompt string.

        Returns:
            Deterministic key string that uniquely represents this cacheable request.
        """
        return f"{model}|{temperature}|{prompt}"

    def get(self, model: str, temperature: float, prompt: str) -> str | None:
        """Return a cached response if it exists and is still fresh.

        Args:
            model: Name of the model used to generate the response.
            temperature: Temperature value so cache respects generation randomness.
            prompt: User prompt whose response may be cached.

        Returns:
            The cached response string if present and not expired, otherwise None.
        """
        key = self._build_key(model, temperature, prompt)
        entry = self._store.get(key)

        if entry is None:
            return None

        response_text, timestamp = entry
        current_time = time.time()

        if current_time - timestamp > self._ttl_seconds:
            # Entry is stale, so remove it to avoid returning outdated knowledge.
            del self._store[key]
            return None

        return response_text

    def set(self, model: str, temperature: float, prompt: str, response_text: str) -> None:
        """Store a freshly generated response for future reuse within the TTL window.

        Args:
            model: Name of the model used to generate the response.
            temperature: Temperature value tied to the response for correctness.
            prompt: Prompt that produced the response.
            response_text: Full response text to reuse later when the cache hits.

        Returns:
            None. The method performs an in-place update of the cache dictionary.
        """
        key = self._build_key(model, temperature, prompt)
        # Store the exact time now so TTL comparisons remain accurate.
        self._store[key] = (response_text, time.time())
