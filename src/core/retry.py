"""
Retry and fallback logic with multi-key rotation support.
"""

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Optional

import httpx

from src.config.settings import Settings
from src.core.exceptions import AllProvidersFailedError, ProviderError
from src.providers.base import BaseProvider
from src.providers.factory import ProviderFactory
from src.schemas.config import FallbackChainItem, ProviderConfig, ResolvedRetryConfig
from src.schemas.openai import ChatCompletionRequest, ChatCompletionResponse
from src.services.supabase_logger import SupabaseLogger
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class AttemptResult:
    """Result of a single attempt."""
    success: bool
    response: Optional[ChatCompletionResponse] = None
    error: Optional[ProviderError] = None
    key_index: int = 0
    should_rotate_key: bool = False
    should_retry: bool = False


@dataclass
class ProviderAttemptState:
    """Track attempt state for a provider."""
    retry_count: int = 0
    keys_tried: set = field(default_factory=set)
    current_key_index: int = 0


class RetryHandler:
    """
    Handles retry logic, key rotation, and fallback chain execution.
    """
    
    def __init__(
        self,
        settings: Settings,
        supabase_logger: Optional[SupabaseLogger] = None,
    ):
        self.settings = settings
        self.fallback_chain = settings.fallback_chain
        self.providers = settings.providers
        self.supabase_logger = supabase_logger
    
    async def execute_with_fallback(
        self,
        request: ChatCompletionRequest,
        request_id: str,
    ) -> ChatCompletionResponse:
        """
        Execute request with retry, key rotation, and fallback logic.
        
        Flow:
        1. Try first provider with first API key
        2. On 401/403/429: Rotate to next API key (if available)
        3. On 5xx/timeout: Retry with same key
        4. After max retries or no more keys: Move to next provider
        5. If all providers fail: Raise AllProvidersFailedError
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
            
            # Resolve retry config (global → provider → item)
            retry_config = self.settings.resolve_retry_config(
                chain_item, provider_config
            )
            
            try:
                response = await self._execute_with_key_rotation(
                    chain_item=chain_item,
                    provider_config=provider_config,
                    retry_config=retry_config,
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
    
    async def _execute_with_key_rotation(
        self,
        chain_item: FallbackChainItem,
        provider_config: ProviderConfig,
        retry_config: ResolvedRetryConfig,
        request: ChatCompletionRequest,
        request_id: str,
    ) -> ChatCompletionResponse:
        """
        Execute request with key rotation and retries for a single provider.
        """
        provider = ProviderFactory.create_provider(
            provider_config,
            timeout_override=retry_config.timeout_seconds,
        )
        
        api_keys = provider_config.get_all_api_keys()
        num_keys = len(api_keys)
        
        last_error: Optional[ProviderError] = None
        total_attempts = 0
        
        # Try each API key
        for key_index in range(num_keys):
            # Retry loop for current key
            for attempt in range(retry_config.max_retries + 1):
                total_attempts += 1
                start_time = time.perf_counter()
                
                try:
                    logger.debug(
                        "attempting_request",
                        provider=chain_item.provider,
                        model=chain_item.model,
                        key_index=key_index,
                        key_suffix=f"...{api_keys[key_index][-4:]}" if api_keys[key_index] else "none",
                        attempt=attempt + 1,
                        max_retries=retry_config.max_retries,
                        request_id=request_id,
                    )
                    
                    response = await provider.complete(
                        request, 
                        chain_item.model,
                        key_index=key_index,
                    )
                    return response
                    
                except httpx.HTTPStatusError as e:
                    latency_ms = int((time.perf_counter() - start_time) * 1000)
                    status_code = e.response.status_code
                    
                    # Parse error message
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
                    
                    # Check if should rotate key (401, 403, 429)
                    if provider.should_rotate_key(status_code):
                        logger.info(
                            "rotating_api_key",
                            provider=chain_item.provider,
                            reason=f"HTTP {status_code}",
                            current_key=key_index,
                            remaining_keys=num_keys - key_index - 1,
                            request_id=request_id,
                        )
                        break  # Exit retry loop, try next key
                    
                    # Non-retryable error (400, 404) - fail immediately
                    if provider.is_non_retryable_status(status_code):
                        raise last_error
                    
                    # Retryable error (5xx) - retry with same key
                    if attempt >= retry_config.max_retries:
                        break  # No more retries, try next key
                    
                    delay = retry_config.get_delay_for_attempt(attempt)
                    logger.debug(
                        "retrying_request",
                        provider=chain_item.provider,
                        model=chain_item.model,
                        attempt=attempt + 1,
                        delay_seconds=delay,
                        request_id=request_id,
                    )
                    await asyncio.sleep(delay)
                    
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
                    
                    if attempt >= retry_config.max_retries:
                        break  # Try next key
                    
                    delay = retry_config.get_delay_for_attempt(attempt)
                    await asyncio.sleep(delay)
                    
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
                    
                    if attempt >= retry_config.max_retries:
                        break
                    
                    delay = retry_config.get_delay_for_attempt(attempt)
                    await asyncio.sleep(delay)
        
        # All keys and retries exhausted
        if last_error:
            raise last_error
        
        raise ProviderError(
            message="Unknown error: no keys or retries available",
            provider=chain_item.provider,
            model=chain_item.model,
            status_code=500,
        )
    
    async def stream_with_fallback(
        self,
        request: ChatCompletionRequest,
        request_id: str,
    ) -> AsyncIterator[str]:
        """
        Execute streaming request with fallback and key rotation.
        """
        errors: list[ProviderError] = []
        
        for chain_item in self.fallback_chain:
            provider_config = self._get_provider_config(chain_item.provider)
            
            if not provider_config:
                continue
            
            retry_config = self.settings.resolve_retry_config(
                chain_item, provider_config
            )
            
            api_keys = provider_config.get_all_api_keys()
            
            # Try each key
            for key_index in range(len(api_keys)):
                try:
                    provider = ProviderFactory.create_provider(
                        provider_config,
                        timeout_override=retry_config.timeout_seconds,
                    )
                    
                    start_time = time.perf_counter()
                    
                    async for chunk in provider.stream(
                        request, 
                        chain_item.model,
                        key_index=key_index,
                    ):
                        yield chunk
                    
                    # Stream completed successfully
                    logger.info(
                        "stream_completed",
                        provider=chain_item.provider,
                        model=chain_item.model,
                        key_index=key_index,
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
                    
                    # Try next key if auth/rate limit error
                    if provider.should_rotate_key(e.response.status_code):
                        logger.info(
                            "stream_rotating_key",
                            provider=chain_item.provider,
                            reason=f"HTTP {e.response.status_code}",
                            request_id=request_id,
                        )
                        continue
                    
                    errors.append(provider_error)
                    
                    if not provider_error.is_retryable:
                        break  # Move to next provider
                        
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
        
        raise AllProvidersFailedError(errors)
    
    def _get_provider_config(self, provider_name: str) -> Optional[ProviderConfig]:
        """Get provider configuration by name."""
        return self.providers.get(provider_name)