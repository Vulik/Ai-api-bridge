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
    
    Each provider adapter is responsible for:
    1. Translating OpenAI-format requests to provider-specific format
    2. Making the API call
    3. Translating responses back to OpenAI format
    4. Handling streaming responses
    """
    
    PROVIDER_NAME: str = "base"
    RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
    NON_RETRYABLE_STATUS_CODES = {400, 401, 403, 404}
    
    def __init__(
        self,
        api_key: str,
        base_url: str,
        timeout: float = 60.0,
        extra_headers: Optional[dict[str, str]] = None,
    ):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.extra_headers = extra_headers or {}
        
        self._client: Optional[httpx.AsyncClient] = None
    
    @property
    def client(self) -> httpx.AsyncClient:
        """Lazy initialization of HTTP client."""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout),
                headers=self._build_headers(),
            )
        return self._client
    
    def _build_headers(self) -> dict[str, str]:
        """Build request headers with authentication."""
        headers = {
            "Content-Type": "application/json",
            **self.extra_headers,
        }
        headers.update(self._get_auth_headers())
        return headers
    
    @abstractmethod
    def _get_auth_headers(self) -> dict[str, str]:
        """Return provider-specific authentication headers."""
        pass
    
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
        """
        Transform OpenAI-format request to provider-specific format.
        
        Args:
            request: The incoming OpenAI-format request
            target_model: The model to use for this provider
            
        Returns:
            Provider-specific request body as dict
        """
        pass
    
    @abstractmethod
    def transform_response(
        self,
        response_data: dict[str, Any],
        original_request: ChatCompletionRequest,
    ) -> ChatCompletionResponse:
        """
        Transform provider response to OpenAI format.
        
        Args:
            response_data: Raw response from provider
            original_request: The original request for context
            
        Returns:
            OpenAI-compatible ChatCompletionResponse
        """
        pass
    
    @abstractmethod
    async def transform_stream_chunk(
        self,
        chunk: str,
        original_request: ChatCompletionRequest,
    ) -> Optional[str]:
        """
        Transform a streaming chunk to OpenAI SSE format.
        
        Args:
            chunk: Raw chunk from provider stream
            original_request: The original request for context
            
        Returns:
            OpenAI-format SSE data string, or None to skip
        """
        pass
    
    async def complete(
        self,
        request: ChatCompletionRequest,
        target_model: str,
    ) -> ChatCompletionResponse:
        """
        Execute a non-streaming completion request.
        
        Args:
            request: OpenAI-format request
            target_model: Model to use
            
        Returns:
            OpenAI-format response
            
        Raises:
            httpx.HTTPStatusError: On HTTP errors
        """
        url = f"{self.base_url}{self._get_endpoint()}"
        body = self.transform_request(request, target_model)
        body["stream"] = False
        
        response = await self.client.post(url, json=body)
        response.raise_for_status()
        
        return self.transform_response(response.json(), request)
    
    async def stream(
        self,
        request: ChatCompletionRequest,
        target_model: str,
    ) -> AsyncIterator[str]:
        """
        Execute a streaming completion request.
        
        Args:
            request: OpenAI-format request
            target_model: Model to use
            
        Yields:
            OpenAI-format SSE data strings
            
        Raises:
            httpx.HTTPStatusError: On HTTP errors
        """
        url = f"{self.base_url}{self._get_endpoint()}"
        body = self.transform_request(request, target_model)
        body["stream"] = True
        
        async with self.client.stream("POST", url, json=body) as response:
            response.raise_for_status()
            
            async for line in response.aiter_lines():
                if not line:
                    continue
                    
                transformed = await self.transform_stream_chunk(line, request)
                if transformed:
                    yield transformed
    
    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client and not self._client.is_closed:
            await self._client.aclose()
    
    def is_retryable_status(self, status_code: int) -> bool:
        """Check if a status code should trigger a retry."""
        return status_code in self.RETRYABLE_STATUS_CODES
    
    def is_non_retryable_status(self, status_code: int) -> bool:
        """Check if a status code should NOT be retried."""
        return status_code in self.NON_RETRYABLE_STATUS_CODES