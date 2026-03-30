"""
Abstract base class for AI provider adapters.
All providers must implement this interface.
"""

from abc import ABC, abstractmethod
from typing import Any, AsyncIterator, Optional

import httpx

from src.schemas.openai import ChatCompletionRequest, ChatCompletionResponse


class BaseProvider(ABC):
    """
    Abstract base class for AI provider adapters.
    
    Supports multiple API keys with automatic rotation on failure.
    """
    
    PROVIDER_NAME: str = "base"
    RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
    NON_RETRYABLE_STATUS_CODES = {400, 401, 403, 404}
    # 401/403 should trigger key rotation, not full failure
    KEY_ROTATION_STATUS_CODES = {401, 403, 429}
    
    def __init__(
        self,
        api_keys: list[str],
        base_url: str,
        timeout: float = 60.0,
        extra_headers: Optional[dict[str, str]] = None,
    ):
        self.api_keys = api_keys
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.extra_headers = extra_headers or {}
        
        # Track current key index
        self._current_key_index = 0
        self._clients: dict[int, httpx.AsyncClient] = {}
    
    @property
    def current_api_key(self) -> str:
        """Get current active API key."""
        if not self.api_keys:
            return ""
        return self.api_keys[self._current_key_index % len(self.api_keys)]
    
    @property
    def has_multiple_keys(self) -> bool:
        """Check if provider has multiple API keys."""
        return len(self.api_keys) > 1
    
    @property
    def remaining_keys(self) -> int:
        """Number of untried keys remaining."""
        return len(self.api_keys) - self._current_key_index - 1
    
    def rotate_key(self) -> bool:
        """
        Rotate to next API key.
        
        Returns:
            True if rotated to a new key, False if no more keys available.
        """
        if self._current_key_index < len(self.api_keys) - 1:
            self._current_key_index += 1
            return True
        return False
    
    def reset_key_rotation(self) -> None:
        """Reset key rotation to first key."""
        self._current_key_index = 0
    
    def get_client(self, key_index: Optional[int] = None) -> httpx.AsyncClient:
        """Get or create HTTP client for specific key index."""
        idx = key_index if key_index is not None else self._current_key_index
        
        if idx not in self._clients or self._clients[idx].is_closed:
            self._clients[idx] = httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout),
                headers=self._build_headers(idx),
            )
        return self._clients[idx]
    
    @property
    def client(self) -> httpx.AsyncClient:
        """Get current HTTP client (uses current key)."""
        return self.get_client()
    
    def _build_headers(self, key_index: Optional[int] = None) -> dict[str, str]:
        """Build request headers with authentication."""
        headers = {
            "Content-Type": "application/json",
            **self.extra_headers,
        }
        headers.update(self._get_auth_headers(key_index))
        return headers
    
    @abstractmethod
    def _get_auth_headers(self, key_index: Optional[int] = None) -> dict[str, str]:
        """Return provider-specific authentication headers."""
        pass
    
    def _get_api_key(self, key_index: Optional[int] = None) -> str:
        """Get API key at specific index or current."""
        if not self.api_keys:
            return ""
        idx = key_index if key_index is not None else self._current_key_index
        return self.api_keys[idx % len(self.api_keys)]
    
    @abstractmethod
    def _get_endpoint(self) -> str:
        """Return the chat completions endpoint path."""
        pass
    
    @abstractmethod
    def transform_request(
        self, 
        request: ChatCompletionRequest,
        target_model: str,
    ) -> dict[str, Any]:
        """Transform OpenAI-format request to provider-specific format."""
        pass
    
    @abstractmethod
    def transform_response(
        self,
        response_data: dict[str, Any],
        original_request: ChatCompletionRequest,
    ) -> ChatCompletionResponse:
        """Transform provider response to OpenAI format."""
        pass
    
    @abstractmethod
    async def transform_stream_chunk(
        self,
        chunk: str,
        original_request: ChatCompletionRequest,
    ) -> Optional[str]:
        """Transform a streaming chunk to OpenAI SSE format."""
        pass
    
    async def complete(
        self,
        request: ChatCompletionRequest,
        target_model: str,
        key_index: Optional[int] = None,
    ) -> ChatCompletionResponse:
        """Execute a non-streaming completion request."""
        url = f"{self.base_url}{self._get_endpoint()}"
        body = self.transform_request(request, target_model)
        body["stream"] = False
        
        client = self.get_client(key_index)
        response = await client.post(url, json=body)
        response.raise_for_status()
        
        return self.transform_response(response.json(), request)
    
    async def stream(
        self,
        request: ChatCompletionRequest,
        target_model: str,
        key_index: Optional[int] = None,
    ) -> AsyncIterator[str]:
        """Execute a streaming completion request."""
        url = f"{self.base_url}{self._get_endpoint()}"
        body = self.transform_request(request, target_model)
        body["stream"] = True
        
        client = self.get_client(key_index)
        
        async with client.stream("POST", url, json=body) as response:
            response.raise_for_status()
            
            async for line in response.aiter_lines():
                if not line:
                    continue
                    
                transformed = await self.transform_stream_chunk(line, request)
                if transformed:
                    yield transformed
    
    async def close(self) -> None:
        """Close all HTTP clients."""
        for client in self._clients.values():
            if not client.is_closed:
                await client.aclose()
        self._clients.clear()
    
    def should_rotate_key(self, status_code: int) -> bool:
        """Check if status code should trigger key rotation."""
        return status_code in self.KEY_ROTATION_STATUS_CODES and self.has_multiple_keys
    
    def is_retryable_status(self, status_code: int) -> bool:
        """Check if a status code should trigger a retry."""
        return status_code in self.RETRYABLE_STATUS_CODES
    
    def is_non_retryable_status(self, status_code: int) -> bool:
        """Check if a status code should NOT be retried (except key rotation)."""
        return status_code in self.NON_RETRYABLE_STATUS_CODES