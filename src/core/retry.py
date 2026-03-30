"""
Retry and fallback logic for provider requests.
"""

import asyncio
import time
from typing import Any, AsyncIterator, Optional

import httpx

from src.core.exceptions import AllProvidersFailedError, ProviderError
from src.providers.base import BaseProvider
from src.providers.factory import ProviderFactory
from src.schemas.config import FallbackChainItem, ProviderConfig
from src.schemas.openai import ChatCompletionRequest, ChatCompletionResponse
from src.services.supabase_logger import SupabaseLogger
from src.utils.logger import get_logger

logger = get_logger(__name__)


class RetryHandler:
    """
    Handles retry logic and fallback chain execution.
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
    
    async def execute_with_fallback(
        self,
        request: ChatCompletionRequest,
        request_id: str,
    ) -> ChatCompletionResponse:
        """
        Execute request with retry and fallback logic.
        
        Args:
            request: The chat completion request
            request_id: Unique request identifier for logging
            
        Returns:
            Successful response from any provider
            
        Raises:
            AllProvidersFailedError: If all providers in chain fail
        """
        errors: list[ProviderError] = []
        successful_model: Optional[str] = None
        
        for chain_item in self.fallback_chain:
            provider_config = self._get_provider_config(chain_item.provider)
            
            if not provider_config:
                logger.warning(
                    "provider_config_not_found",
                    provider=chain_item.provider,
                    request_id=request_id,
                )
                continue
            
            try:
                response = await self._execute_with_retry(
                    chain_item=chain_item,
                    provider_config=provider_config,
                    request=request,
                    request_id=request_id,
                )
                
                successful_model = f"{chain_item.provider}/{chain_item.model}"
                
                # Log recovery if there were previous errors
                if errors and self.supabase_logger:
                    for error in errors:
                        await self.supabase_logger.log_error(
                            error=error,
                            request_id=request_id,
                            resolved_by=successful_model,
                        )
                    await self.supabase_logger.update_model_status(
                        provider=chain_item.provider,
                        model=chain_item.model,
                        is_error=False,
                    )
                
                logger.info(
                    "request_completed",
                    provider=chain_item.provider,
                    model=chain_item.model,
                    request_id=request_id,
                    fallback_count=len(errors),
                )
                
                return response
                
            except ProviderError as e:
                errors.append(e)
                
                # Log error to Supabase
                if self.supabase_logger:
                    await self.supabase_logger.update_model_status(
                        provider=e.provider,
                        model=e.model,
                        is_error=True,
                    )
                
                logger.warning(
                    "provider_failed_trying_next",
                    provider=chain_item.provider,
                    model=chain_item.model,
                    error=str(e),
                    request_id=request_id,
                    is_retryable=e.is_retryable,
                )
                
                # If non-retryable error, stop the chain
                if not e.is_retryable:
                    break
                
                continue
        
        # All providers failed - log all errors
        if self.supabase_logger:
            for error in errors:
                await self.supabase_logger.log_error(
                    error=error,
                    request_id=request_id,
                    resolved_by=None,
                )
        
        raise AllProvidersFailedError(errors)
    
    async def stream_with_fallback(
        self,
        request: ChatCompletionRequest,
        request_id: str,
    ) -> AsyncIterator[str]:
        """
        Execute streaming request with fallback logic.
        
        Note: Streaming fallback is more limited - we can only fallback
        before streaming starts, not during.
        """
        errors: list[ProviderError] = []
        
        for chain_item in self.fallback_chain:
            provider_config = self._get_provider_config(chain_item.provider)
            
            if not provider_config:
                continue
            
            try:
                provider = ProviderFactory.create_provider(provider_config)
                
                start_time = time.perf_counter()
                
                async for chunk in provider.stream(request, chain_item.model):
                    yield chunk
                
                # Stream completed successfully
                logger.info(
                    "stream_completed",
                    provider=chain_item.provider,
                    model=chain_item.model,
                    request_id=request_id,
                )
                return
                
            except httpx.HTTPStatusError as e:
                latency_ms = int((time.perf_counter() - start_time) * 1000)
                
                provider_error = ProviderError(
                    message=str(e),
                    provider=chain_item.provider,
                    model=chain_item.model,
                    status_code=e.response.status_code,
                    original_error=e,
                    is_retryable=provider.is_retryable_status(e.response.status_code),
                    latency_ms=latency_ms,
                )
                errors.append(provider_error)
                
                if not provider_error.is_retryable:
                    break
                    
            except Exception as e:
                latency_ms = int((time.perf_counter() - start_time) * 1000)
                
                provider_error = ProviderError(
                    message=str(e),
                    provider=chain_item.provider,
                    model=chain_item.model,
                    status_code=500,
                    original_error=e,
                    is_retryable=True,
                    latency_ms=latency_ms,
                )
                errors.append(provider_error)
        
        # All providers failed
        raise AllProvidersFailedError(errors)
    
    async def _execute_with_retry(
        self,
        chain_item: FallbackChainItem,
        provider_config: ProviderConfig,
        request: ChatCompletionRequest,
        request_id: str,
    ) -> ChatCompletionResponse:
        """
        Execute request with retries for a single provider.
        """
        provider = ProviderFactory.create_provider(provider_config)
        
        last_error: Optional[ProviderError] = None
        
        for attempt in range(chain_item.max_retries + 1):
            start_time = time.perf_counter()
            
            try:
                response = await provider.complete(request, chain_item.model)
                return response
                
            except httpx.HTTPStatusError as e:
                latency_ms = int((time.perf_counter() - start_time) * 1000)
                status_code = e.response.status_code
                
                # Parse error message from response
                try:
                    error_body = e.response.json()
                    error_message = (
                        error_body.get("error", {}).get("message") or
                        error_body.get("message") or
                        str(e)
                    )
                except Exception:
                    error_message = e.response.text[:500]
                
                last_error = ProviderError(
                    message=error_message,
                    provider=chain_item.provider,
                    model=chain_item.model,
                    status_code=status_code,
                    original_error=e,
                    is_retryable=provider.is_retryable_status(status_code),
                    latency_ms=latency_ms,
                )
                
                # Don't retry non-retryable errors
                if not last_error.is_retryable:
                    raise last_error
                
                # Don't retry if this was the last attempt
                if attempt >= chain_item.max_retries:
                    raise last_error
                
                # Wait before retry
                logger.debug(
                    "retrying_request",
                    provider=chain_item.provider,
                    model=chain_item.model,
                    attempt=attempt + 1,
                    max_retries=chain_item.max_retries,
                    delay_ms=chain_item.retry_delay_ms,
                    request_id=request_id,
                )
                
                await asyncio.sleep(chain_item.retry_delay_ms / 1000)
                
            except httpx.TimeoutException as e:
                latency_ms = int((time.perf_counter() - start_time) * 1000)
                
                last_error = ProviderError(
                    message=f"Request timeout after {latency_ms}ms",
                    provider=chain_item.provider,
                    model=chain_item.model,
                    status_code=504,
                    original_error=e,
                    is_retryable=True,
                    latency_ms=latency_ms,
                )
                
                if attempt >= chain_item.max_retries:
                    raise last_error
                
                await asyncio.sleep(chain_item.retry_delay_ms / 1000)
                
            except Exception as e:
                latency_ms = int((time.perf_counter() - start_time) * 1000)
                
                last_error = ProviderError(
                    message=str(e),
                    provider=chain_item.provider,
                    model=chain_item.model,
                    status_code=500,
                    original_error=e,
                    is_retryable=True,
                    latency_ms=latency_ms,
                )
                
                if attempt >= chain_item.max_retries:
                    raise last_error
                
                await asyncio.sleep(chain_item.retry_delay_ms / 1000)
        
        # Should not reach here, but just in case
        if last_error:
            raise last_error
        
        raise ProviderError(
            message="Unknown error during retry",
            provider=chain_item.provider,
            model=chain_item.model,
            status_code=500,
        )
    
    def _get_provider_config(self, provider_name: str) -> Optional[ProviderConfig]:
        """Get provider configuration by name."""
        return self.providers.get(provider_name)