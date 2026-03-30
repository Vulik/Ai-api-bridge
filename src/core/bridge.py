"""
Main AI API Bridge implementation.
Coordinates routing, fallback, and response handling.
"""

from typing import AsyncIterator, Optional
from uuid import uuid4

from src.core.retry import RetryHandler
from src.core.exceptions import AllProvidersFailedError, ValidationError
from src.schemas.config import FallbackChainItem, ProviderConfig
from src.schemas.openai import ChatCompletionRequest, ChatCompletionResponse
from src.services.supabase_logger import SupabaseLogger
from src.utils.logger import get_logger

logger = get_logger(__name__)


class AIBridge:
    """
    Main AI API Bridge class.
    
    Handles:
    - Request validation
    - Provider routing with fallback
    - Streaming and non-streaming responses
    - Error logging and metrics
    """
    
    def __init__(
        self,
        fallback_chain: list[FallbackChainItem],
        providers: dict[str, ProviderConfig],
        supabase_logger: Optional[SupabaseLogger] = None,
    ):
        self.fallback_chain = fallback_chain
        self.providers = providers
        self.supabase_logger = supabase_logger
        
        self.retry_handler = RetryHandler(
            fallback_chain=fallback_chain,
            providers=providers,
            supabase_logger=supabase_logger,
        )
        
        logger.info(
            "bridge_initialized",
            fallback_chain_length=len(fallback_chain),
            providers_count=len(providers),
        )
    
    def _validate_request(self, request: ChatCompletionRequest) -> None:
        """Validate incoming request."""
        if not request.messages:
            raise ValidationError("messages array cannot be empty")
        
        for i, msg in enumerate(request.messages):
            if msg.role not in ("system", "user", "assistant", "tool", "function"):
                raise ValidationError(
                    f"Invalid role '{msg.role}' at message index {i}",
                    details={"index": i, "role": msg.role},
                )
    
    def _generate_request_id(self) -> str:
        """Generate unique request identifier."""
        return f"req_{uuid4().hex[:16]}"
    
    async def complete(
        self,
        request: ChatCompletionRequest,
        request_id: Optional[str] = None,
    ) -> ChatCompletionResponse:
        """
        Execute non-streaming chat completion.
        
        Args:
            request: OpenAI-format chat completion request
            request_id: Optional request ID (generated if not provided)
            
        Returns:
            OpenAI-format chat completion response
            
        Raises:
            ValidationError: If request is invalid
            AllProvidersFailedError: If all providers fail
        """
        request_id = request_id or self._generate_request_id()
        
        logger.info(
            "processing_completion_request",
            request_id=request_id,
            model=request.model,
            message_count=len(request.messages),
            stream=False,
        )
        
        self._validate_request(request)
        
        return await self.retry_handler.execute_with_fallback(
            request=request,
            request_id=request_id,
        )
    
    async def stream(
        self,
        request: ChatCompletionRequest,
        request_id: Optional[str] = None,
    ) -> AsyncIterator[str]:
        """
        Execute streaming chat completion.
        
        Args:
            request: OpenAI-format chat completion request
            request_id: Optional request ID (generated if not provided)
            
        Yields:
            OpenAI-format SSE data strings
            
        Raises:
            ValidationError: If request is invalid
            AllProvidersFailedError: If all providers fail
        """
        request_id = request_id or self._generate_request_id()
        
        logger.info(
            "processing_stream_request",
            request_id=request_id,
            model=request.model,
            message_count=len(request.messages),
            stream=True,
        )
        
        self._validate_request(request)
        
        async for chunk in self.retry_handler.stream_with_fallback(
            request=request,
            request_id=request_id,
        ):
            yield chunk
    
    async def get_stats(self) -> dict:
        """Get error statistics from Supabase."""
        if self.supabase_logger:
            return await self.supabase_logger.get_error_stats()
        return {"enabled": False}
    
    async def get_recent_errors(
        self,
        limit: int = 100,
        provider: Optional[str] = None,
    ) -> list[dict]:
        """Get recent errors from Supabase."""
        if self.supabase_logger:
            return await self.supabase_logger.get_recent_errors(
                limit=limit,
                provider=provider,
            )
        return []