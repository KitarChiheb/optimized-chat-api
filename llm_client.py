"""LLM client that streams tokens from OpenRouter using the OpenAI SDK."""

from __future__ import annotations

import os
from typing import Any, Generator

from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables once so API keys stored in .env become available.
load_dotenv()


class LLMClient:
    """Wraps the OpenAI SDK to stream responses from OpenRouter."""

    def __init__(
        self,
        model: str = "arcee-ai/trinity-large-preview:free",
        temperature: float = 0.2,
    ) -> None:
        """Configure the client with sane defaults for the learning demo.

        Args:
            model: Model identifier understood by OpenRouter.
            temperature: Sampling temperature that controls creativity.

        Returns:
            None. The constructor simply stores configuration for later requests.
        """
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError(
                "OPENROUTER_API_KEY is missing. Create a .env file with this key "
                "so the SDK can authenticate."
            )

        # Explicit base_url ensures we talk to OpenRouter instead of the default OpenAI endpoint.
        self._client: OpenAI = OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")
        self._model: str = model
        self._temperature: float = temperature

    @property
    def model(self) -> str:
        """Return the currently configured model name.

        Returns:
            The model identifier string used for all requests.
        """
        return self._model

    @property
    def temperature(self) -> float:
        """Return the currently configured temperature.

        Returns:
            Floating point value that controls randomness for this client.
        """
        return self._temperature

    def stream_prompt(self, prompt: str) -> Generator[str, None, None]:
        """Stream a response token-by-token for the provided prompt.

        Args:
            prompt: Natural language instruction to send to the LLM.

        Yields:
            Individual text chunks as soon as the API returns them.

        Raises:
            RuntimeError: If the OpenAI SDK fails to start or continue the stream.
        """
        try:
            stream = self._client.chat.completions.create(
                model=self._model,
                temperature=self._temperature,
                messages=[{"role": "user", "content": prompt}],
                stream=True,
            )
        except Exception as error:  # pragma: no cover - defensive layer for beginners
            raise RuntimeError(
                "Failed to start streaming completion: "
                f"{error}"
            ) from error

        for chunk in stream:
            text_piece = self._extract_text(chunk)
            if text_piece:
                yield text_piece

    def _extract_text(self, chunk: Any) -> str:
        """Convert the SDK's chunk object into plain text.

        Args:
            chunk: Streaming chunk from the SDK, whose structure differs by version.

        Returns:
            The chunk's textual payload, or an empty string when no new text arrived.
        """
        choices = getattr(chunk, "choices", None)
        if choices is None and isinstance(chunk, dict):
            # Some clients return raw dictionaries, so we fall back to key lookups.
            choices = chunk.get("choices")

        if not choices:
            # When the API sends heartbeat packets without text, choices can be empty.
            return ""

        choice = choices[0]

        delta = getattr(choice, "delta", None)
        if delta is None and isinstance(choice, dict):
            delta = choice.get("delta")
        if delta is None:
            return ""

        content = getattr(delta, "content", None)
        if content is None and isinstance(delta, dict):
            content = delta.get("content")
        if not content:
            return ""

        if isinstance(content, list):
            # Some SDK versions return structured segments, so we stitch them together.
            return "".join(self._extract_text_segment(part) for part in content)

        return str(content)

    @staticmethod
    def _extract_text_segment(segment: Any) -> str:
        """Handle nested content returned by some streaming payloads.

        Args:
            segment: Either a dict with a "text" key or a simple string.

        Returns:
            The text contained within the segment so callers always get plain strings.
        """
        if isinstance(segment, dict):
            return segment.get("text", "")
        return str(segment)
