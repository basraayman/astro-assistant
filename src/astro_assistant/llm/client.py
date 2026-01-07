"""LM Studio API client for vision and text models."""

import base64
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from openai import OpenAI


def _get_default_host() -> str:
    """Get default host from environment or use localhost."""
    return os.environ.get("ASTRO_LM_HOST", "localhost")


def _get_default_port() -> int:
    """Get default port from environment or use 1234."""
    port_str = os.environ.get("ASTRO_LM_PORT", "1234")
    try:
        return int(port_str)
    except ValueError:
        return 1234


@dataclass
class LMStudioConfig:
    """Configuration for LM Studio connection.

    Configuration priority (highest to lowest):
    1. Explicit parameters passed to constructor
    2. Environment variables (ASTRO_LM_HOST, ASTRO_LM_PORT)
    3. Default values (localhost:1234)
    """

    host: str = field(default_factory=_get_default_host)
    port: int = field(default_factory=_get_default_port)
    timeout: float = 120.0

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}/v1"


class LMStudioClient:
    """Client for interacting with LM Studio's OpenAI-compatible API."""

    def __init__(self, config: LMStudioConfig | None = None):
        self.config = config or LMStudioConfig()
        self.client = OpenAI(
            base_url=self.config.base_url,
            api_key="lm-studio",  # LM Studio doesn't require a real key
            timeout=self.config.timeout,
        )

    def list_models(self) -> list[str]:
        """List available models in LM Studio."""
        models = self.client.models.list()
        return [m.id for m in models.data]

    def chat(
        self,
        messages: list[dict],
        model: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        stream: bool = False,
    ) -> str | Iterator[str]:
        """Send a chat completion request.

        Args:
            messages: List of message dicts with 'role' and 'content' keys.
            model: Model ID to use. If None, uses the currently loaded model.
            temperature: Sampling temperature (0.0 to 1.0).
            max_tokens: Maximum tokens in response.
            stream: If True, yields response chunks.

        Returns:
            Complete response text, or iterator of chunks if streaming.
        """
        # Auto-detect model if not specified
        if not model:
            models = self.list_models()
            if not models:
                raise RuntimeError("No models loaded in LM Studio")
            model = models[0]

        kwargs = {
            "messages": messages,
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
        }

        response = self.client.chat.completions.create(**kwargs)

        if stream:
            return self._stream_response(response)
        return response.choices[0].message.content

    def _stream_response(self, response) -> Iterator[str]:
        """Yield streamed response chunks."""
        for chunk in response:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    def analyze_image(
        self,
        image_path: str | Path,
        prompt: str,
        model: str | None = None,
        temperature: float = 0.3,
        max_tokens: int = 2048,
    ) -> str:
        """Analyze an image using a vision model.

        Args:
            image_path: Path to the image file.
            prompt: Question or instruction about the image.
            model: Vision model to use (must be a VL model).
            temperature: Lower temperature for more focused analysis.
            max_tokens: Maximum tokens in response.

        Returns:
            Model's analysis of the image.
        """
        image_path = Path(image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        # Encode image to base64
        image_data = base64.b64encode(image_path.read_bytes()).decode("utf-8")
        mime_type = self._get_mime_type(image_path)

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime_type};base64,{image_data}"},
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        return self.chat(
            messages=messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def _get_mime_type(self, path: Path) -> str:
        """Get MIME type from file extension."""
        suffix = path.suffix.lower()
        mime_types = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".gif": "image/gif",
            ".webp": "image/webp",
            ".tiff": "image/tiff",
            ".tif": "image/tiff",
        }
        return mime_types.get(suffix, "image/png")


# Convenience function for quick queries
def quick_query(prompt: str, image_path: str | None = None) -> str:
    """Quick query to LM Studio without managing a client.

    Args:
        prompt: The question or instruction.
        image_path: Optional path to an image for vision queries.

    Returns:
        Model's response.
    """
    client = LMStudioClient()
    if image_path:
        return client.analyze_image(image_path, prompt)
    return client.chat([{"role": "user", "content": prompt}])
