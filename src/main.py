"""
FastAPI application entry point.
Defines all API endpoints and middleware.
"""

import time
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
import structlog

from src.config.settings import get_settings, Settings
from src.core.bridge import AIBridge
from src.core.exceptions import (
    AllProvidersFailedError,
    BridgeException,
    ValidationError,
)
from src.providers.factory import ProviderFactory
from src.schemas.openai import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ErrorResponse,
    ErrorDetail,
)
from src.services.supabase_logger import SupabaseLogger
from src.utils.logger import setup_logging, get_logger


# Initialize settings and logging
settings = get_settings()
setup_logging(debug=settings.debug)
logger = get_logger(__name__)

# Global bridge instance
bridge: AIBridge | None = None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Application lifespan management."""
    global bridge
    
    settings = get_settings()
    
    # Startup
    logger.info(
        "starting_ai_api_bridge", 
        debug=settings.debug,
        global_max_retries=settings.global_retry.max_retries,
        global_timeout=settings.global_retry.timeout_seconds,
    )
    
    # Initialize Supabase logger
    supabase_logger = SupabaseLogger(
        supabase_url=settings.supabase_url,
        supabase_key=settings.supabase_key,
        enabled=settings.supabase_enabled,
    )
    
    # Initialize bridge with settings
    bridge = AIBridge(
        settings=settings,
        supabase_logger=supabase_logger,
    )
    
    # Log provider key counts
    for name, config in settings.providers.items():
        key_count = len(config.get_all_api_keys())
        logger.info(
            "provider_configured",
            provider=name,
            api_keys_count=key_count,
            has_multi_key=key_count > 1,
        )
    
    yield
    
    # Shutdown
    logger.info("shutting_down_ai_api_bridge")
    await ProviderFactory.close_all()


# Create FastAPI app
app = FastAPI(
    title="AI API Bridge",
    description="Unified API gateway for multiple AI providers with automatic fallback",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============ Middleware ============

@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    """Log all requests with timing."""
    request_id = request.headers.get("X-Request-ID", str(uuid4())[:8])
    start_time = time.perf_counter()
    
    # Add request context for structured logging
    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(request_id=request_id)
    
    try:
        response = await call_next(request)
        
        duration_ms = int((time.perf_counter() - start_time) * 1000)
        
        logger.info(
            "request_completed",
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            duration_ms=duration_ms,
        )
        
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Response-Time-Ms"] = str(duration_ms)
        
        return response
        
    except Exception as e:
        duration_ms = int((time.perf_counter() - start_time) * 1000)
        
        logger.error(
            "request_failed",
            method=request.method,
            path=request.url.path,
            error=str(e),
            duration_ms=duration_ms,
        )
        raise


# ============ Exception Handlers ============

@app.exception_handler(ValidationError)
async def validation_error_handler(request: Request, exc: ValidationError):
    """Handle validation errors."""
    return JSONResponse(
        status_code=400,
        content=ErrorResponse(
            error=ErrorDetail(
                message=exc.message,
                type="invalid_request_error",
                code=exc.error_code,
            )
        ).model_dump(),
    )


@app.exception_handler(AllProvidersFailedError)
async def all_providers_failed_handler(request: Request, exc: AllProvidersFailedError):
    """Handle all providers failed error."""
    return JSONResponse(
        status_code=503,
        content={
            "error": {
                "message": exc.message,
                "type": "server_error",
                "code": exc.error_code,
                "details": exc.details,
            }
        },
    )


@app.exception_handler(BridgeException)
async def bridge_exception_handler(request: Request, exc: BridgeException):
    """Handle generic bridge exceptions."""
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error=ErrorDetail(
                message=exc.message,
                type="api_error",
                code=exc.error_code,
            )
        ).model_dump(),
    )


# ============ API Endpoints ============

@app.get("/health")
async def health_check() -> dict[str, Any]:
    """
    Health check endpoint.
    Returns service status and configuration info.
    """
    return {
        "status": "healthy",
        "version": "1.0.0",
        "providers": list(settings.providers.keys()),
        "fallback_chain_length": len(settings.fallback_chain),
        "supabase_enabled": settings.supabase_enabled,
    }

@app.get("/config")
async def get_config() -> dict[str, Any]:
    """
    Get current configuration summary (for debugging).
    API keys are masked for security.
    """
    if not bridge:
        raise HTTPException(status_code=503, detail="Bridge not initialized")
    
    return bridge.get_config_summary()

@app.get("/stats")
async def get_stats() -> dict[str, Any]:
    """
    Get error statistics from Supabase.
    Returns error counts per model.
    """
    if not bridge:
        raise HTTPException(status_code=503, detail="Bridge not initialized")
    
    return await bridge.get_stats()


@app.get("/errors")
async def get_recent_errors(
    limit: int = 100,
    provider: str | None = None,
) -> dict[str, Any]:
    """
    Get recent errors from Supabase.
    
    Args:
        limit: Maximum number of errors to return
        provider: Filter by provider name
    """
    if not bridge:
        raise HTTPException(status_code=503, detail="Bridge not initialized")
    
    errors = await bridge.get_recent_errors(limit=limit, provider=provider)
    return {"errors": errors, "count": len(errors)}


@app.post("/v1/chat/completions")
async def chat_completions(
    request: ChatCompletionRequest,
    raw_request: Request,
) -> ChatCompletionResponse | StreamingResponse:
    """
    OpenAI-compatible chat completions endpoint.
    
    Accepts standard OpenAI request format and routes to configured providers
    with automatic fallback on failure.
    """
    if not bridge:
        raise HTTPException(status_code=503, detail="Bridge not initialized")
    
    request_id = raw_request.headers.get("X-Request-ID", str(uuid4())[:8])
    
    if request.stream:
        # Return streaming response
        async def stream_generator() -> AsyncIterator[bytes]:
            try:
                async for chunk in bridge.stream(request, request_id):
                    yield chunk.encode("utf-8")
            except AllProvidersFailedError as e:
                # Send error as final chunk
                error_chunk = f"data: {ErrorResponse(error=ErrorDetail(message=str(e), type='server_error', code='all_providers_failed')).model_dump_json()}\n\n"
                yield error_chunk.encode("utf-8")
        
        return StreamingResponse(
            stream_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Request-ID": request_id,
            },
        )
    else:
        # Return non-streaming response
        return await bridge.complete(request, request_id)


# ============ Development Server ============

if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "src.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        log_level="debug" if settings.debug else "info",
    )