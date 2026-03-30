"""
OpenRouter provider adapter.
OpenRouter provides access to multiple models via unified API.
"""

from typing import Any, Optional

from src.providers.openai_provider import OpenAIProvider


class OpenRouterProvider(OpenAIProvider):
    """
    OpenRouter API adapter.
    OpenRouter is OpenAI-compatible with additional headers.
    """
    
    PROVIDER_NAME = "openrouter"
    DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
    
    def __init__(
        self,
        api_key: str,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 60.0,
        extra_headers: Optional[dict[str, str]] = None,
        site_url: Optional[str] = None,
        site_name: Optional[str] = None,
    ):
        headers = extra_headers or {}
        
        # OpenRouter-specific headers
        if site_url:
            headers["HTTP-Referer"] = site_url
        if site_name:
            headers["X-Title"] = site_name
        
        super().__init__(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            extra_headers=headers,
        )
    
    def transform_request(
        self,
        request: Any,
        target_model: str,
    ) -> dict[str, Any]:
        """OpenRouter-specific request formatting."""
        data = super().transform_request(request, target_model)
        
        # OpenRouter uses full model paths (e.g., "meta-llama/llama-3-70b-instruct")
        # No transformation needed if model is already in correct format
        
        return data