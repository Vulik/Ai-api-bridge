"""
Custom exceptions for the AI API Bridge.
"""

from typing import Any, Optional


class BridgeException(Exception):
    """Base exception for all bridge errors."""
    
    def __init__(
        self,
        message: str,
        status_code: int = 500,
        error_code: Optional[str] = None,
        details: Optional[dict[str, Any]] = None,
    ):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code or "bridge_error"
        self.details = details or {}


class ProviderError(BridgeException):
    """Error from an AI provider."""
    
    def __init__(
        self,
        message: str,
        provider: str,
        model: str,
        status_code: int = 500,
        original_error: Optional[Exception] = None,
        is_retryable: bool = True,
        latency_ms: int = 0,
    ):
        super().__init__(
            message=message,
            status_code=status_code,
            error_code="provider_error",
            details={
                "provider": provider,
                "model": model,
                "original_error": str(original_error) if original_error else None,
            },
        )
        self.provider = provider
        self.model = model
        self.original_error = original_error
        self.is_retryable = is_retryable
        self.latency_ms = latency_ms


class AllProvidersFailedError(BridgeException):
    """All providers in the fallback chain have failed."""
    
    def __init__(self, errors: list[ProviderError]):
        self.errors = errors
        error_summary = "; ".join(
            f"{e.provider}/{e.model}: {e.message}" for e in errors
        )
        super().__init__(
            message=f"All providers failed: {error_summary}",
            status_code=503,
            error_code="all_providers_failed",
            details={
                "errors": [
                    {
                        "provider": e.provider,
                        "model": e.model,
                        "status_code": e.status_code,
                        "message": e.message,
                        "latency_ms": e.latency_ms,
                    }
                    for e in errors
                ]
            },
        )


class ConfigurationError(BridgeException):
    """Configuration-related error."""
    
    def __init__(self, message: str):
        super().__init__(
            message=message,
            status_code=500,
            error_code="configuration_error",
        )


class ValidationError(BridgeException):
    """Request validation error."""
    
    def __init__(self, message: str, details: Optional[dict] = None):
        super().__init__(
            message=message,
            status_code=400,
            error_code="validation_error",
            details=details or {},
        )