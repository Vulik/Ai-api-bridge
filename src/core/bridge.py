"""
Main AI API Bridge implementation.
"""

from typing import AsyncIterator, Optional
from uuid import uuid4

from src.config.settings import Settings
from src.core.retry import RetryHandler
from src.core.exceptions import AllProvidersFailedError, ValidationError
from src.schemas.openai import ChatCompletionRequest, ChatCompletionResponse
from src.services.supabase_logger import SupabaseLogger
from src.utils.logger import get_logger

logger = get_logger(__name__)


class AIBridge:
    """
    Main AI API Bridge class.
    """
    
    def __init__(
        self,
        settings: Settings,
        supabase_logger: Optional[SupabaseLogger] = None,
    ):
        self.settings = settings
        self.supabase_logger = supabase_logger
        
        self.retry_handler = RetryHandler(
            settings=settings,
            supabase_logger=supabase_logger,
        )
        
        # Log configuration summary
        total_keys = sum(
            len(p.get_all_api_keys()) 
            for p in settings.providers.values()
        )
        
        logger.info(
            "bridge_initialized",
            fallback_chain_length=len(settings.fallback_chain),
            providers_count=len(settings.providers),
            total_api_keys=total_keys,
            global_max_retries=settings.global_retry.max_retries,
            global_timeout=settings.global_retry.timeout_seconds,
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
        """Execute non-streaming chat completion."""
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
        """Execute streaming chat completion."""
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
    
    def get_config_summary(self) -> dict:
        """Get configuration summary for debugging."""
        return {
            "global": {
                "max_retries": self.settings.global_retry.max_retries,
                "retry_delay_ms": self.settings.global_retry.retry_delay_ms,
                "timeout_seconds": self.settings.global_retry.timeout_seconds,
            },
            "providers": {
                name: {
                    "base_url": config.base_url,
                    "num_api_keys": len(config.get_all_api_keys()),
                    "max_retries": config.max_retries,
                    "timeout_seconds": config.timeout_seconds,
                }
                for name, config in self.settings.providers.items()
            },
            "fallback_chain": [
                {
                    "provider": item.provider,
                    "model": item.model,
                    "max_retries": item.max_retries,
                    "timeout_seconds": item.timeout_seconds,
                }
                for item in self.settings.fallback_chain
            ],
        }