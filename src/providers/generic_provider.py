"""
Generic OpenAI-compatible provider adapter.
For any API that follows OpenAI's format.
"""

from typing import Optional

from src.providers.openai_provider import OpenAIProvider


class GenericProvider(OpenAIProvider):
    """
    Generic adapter for any OpenAI-compatible API.
    Use this for custom deployments or unknown providers.
    """
    
    PROVIDER_NAME = "generic"
    
    def __init__(
        self,
        api_key: str,
        base_url: str,
        timeout: float = 60.0,
        extra_headers: Optional[dict[str, str]] = None,
        auth_header_name: str = "Authorization",
        auth_header_prefix: str = "Bearer",
    ):
        super().__init__(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            extra_headers=extra_headers,
        )
        self.auth_header_name = auth_header_name
        self.auth_header_prefix = auth_header_prefix
    
    def _get_auth_headers(self) -> dict[str, str]:
        """Configurable auth header format."""
        if self.auth_header_prefix:
            return {self.auth_header_name: f"{self.auth_header_prefix} {self.api_key}"}
        return {self.auth_header_name: self.api_key}