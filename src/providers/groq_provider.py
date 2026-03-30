"""
Groq provider adapter.
Groq uses OpenAI-compatible API format.
"""

from typing import Any, Optional

from src.providers.openai_provider import OpenAIProvider


class GroqProvider(OpenAIProvider):
    """
    Groq API adapter.
    Groq is fully OpenAI-compatible, extends OpenAI provider.
    """
    
    PROVIDER_NAME = "groq"
    DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
    
    def __init__(
        self,
        api_key: str,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 60.0,
        extra_headers: Optional[dict[str, str]] = None,
    ):
        # Call parent with explicit base_url to avoid using OpenAI's default
        super().__init__(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            extra_headers=extra_headers,
        )
    
    def transform_request(
        self,
        request: Any,
        target_model: str,
    ) -> dict[str, Any]:
        """Groq-specific request adjustments."""
        data = super().transform_request(request, target_model)
        
        # Remove unsupported parameters for Groq
        unsupported = ["logprobs", "top_logprobs", "logit_bias"]
        for param in unsupported:
            data.pop(param, None)
        
        return data