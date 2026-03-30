"""
Supabase integration for error logging and model status tracking.
"""

import asyncio
from datetime import datetime, timezone
from typing import Any, Optional
from uuid import uuid4

from supabase import create_client, Client
from supabase.lib.client_options import ClientOptions

from src.utils.logger import get_logger
from src.core.exceptions import ProviderError

logger = get_logger(__name__)


class SupabaseLogger:
    """
    Async Supabase logger for model errors and status tracking.
    
    Tables:
    - model_errors: Logs every provider error
    - model_status: Tracks health status per model
    """
    
    def __init__(
        self,
        supabase_url: str,
        supabase_key: str,
        enabled: bool = True,
    ):
        self.enabled = enabled and bool(supabase_url and supabase_key)
        self._client: Optional[Client] = None
        
        if self.enabled:
            try:
                self._client = create_client(
                    supabase_url,
                    supabase_key,
                    options=ClientOptions(
                        postgrest_client_timeout=10,
                        storage_client_timeout=10,
                    ),
                )
                logger.info("supabase_logger_initialized", url=supabase_url)
            except Exception as e:
                logger.error("supabase_init_failed", error=str(e))
                self.enabled = False
    
    async def log_error(
        self,
        error: ProviderError,
        request_id: str,
        resolved_by: Optional[str] = None,
    ) -> None:
        """
        Log a provider error to the model_errors table.
        
        Args:
            error: The provider error to log
            request_id: Unique request identifier
            resolved_by: Model that eventually succeeded (if any)
        """
        if not self.enabled or not self._client:
            return
        
        try:
            error_record = {
                "id": str(uuid4()),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "provider": error.provider,
                "model": error.model,
                "error_code": error.status_code,
                "error_message": error.message[:1000],  # Truncate long messages
                "request_id": request_id,
                "latency_ms": error.latency_ms,
                "resolved_by": resolved_by,
            }
            
            # Run in thread pool to avoid blocking
            await asyncio.to_thread(
                self._client.table("model_errors").insert(error_record).execute
            )
            
            logger.debug(
                "error_logged_to_supabase",
                provider=error.provider,
                model=error.model,
                request_id=request_id,
            )
            
        except Exception as e:
            logger.warning(
                "supabase_log_error_failed",
                error=str(e),
                provider=error.provider,
                model=error.model,
            )
    
    async def update_model_status(
        self,
        provider: str,
        model: str,
        is_error: bool,
    ) -> None:
        """
        Update the model_status table with health information.
        
        Args:
            provider: Provider name
            model: Model identifier
            is_error: Whether this update is for an error (True) or recovery (False)
        """
        if not self.enabled or not self._client:
            return
        
        try:
            model_key = f"{provider}/{model}"
            now = datetime.now(timezone.utc).isoformat()
            
            if is_error:
                # Upsert with error increment
                await asyncio.to_thread(
                    lambda: self._client.rpc(
                        "increment_model_error",
                        {
                            "p_model": model_key,
                            "p_provider": provider,
                            "p_timestamp": now,
                        }
                    ).execute()
                )
            else:
                # Mark as healthy (recovery)
                await asyncio.to_thread(
                    lambda: self._client.table("model_status").upsert({
                        "model": model_key,
                        "provider": provider,
                        "is_healthy": True,
                        "error_count": 0,
                    }).execute()
                )
            
        except Exception as e:
            logger.warning(
                "supabase_update_status_failed",
                error=str(e),
                provider=provider,
                model=model,
            )
    
    async def get_error_stats(self) -> dict[str, Any]:
        """
        Get error statistics from model_status table.
        
        Returns:
            Dictionary with error counts per model
        """
        if not self.enabled or not self._client:
            return {"enabled": False, "models": []}
        
        try:
            response = await asyncio.to_thread(
                lambda: self._client.table("model_status")
                .select("*")
                .order("error_count", desc=True)
                .execute()
            )
            
            return {
                "enabled": True,
                "models": response.data,
                "total_models": len(response.data),
                "unhealthy_count": sum(
                    1 for m in response.data if not m.get("is_healthy", True)
                ),
            }
            
        except Exception as e:
            logger.error("supabase_get_stats_failed", error=str(e))
            return {"enabled": True, "error": str(e), "models": []}
    
    async def get_recent_errors(
        self,
        limit: int = 100,
        provider: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """
        Get recent errors from model_errors table.
        
        Args:
            limit: Maximum number of errors to return
            provider: Filter by provider (optional)
            
        Returns:
            List of recent error records
        """
        if not self.enabled or not self._client:
            return []
        
        try:
            query = (
                self._client.table("model_errors")
                .select("*")
                .order("timestamp", desc=True)
                .limit(limit)
            )
            
            if provider:
                query = query.eq("provider", provider)
            
            response = await asyncio.to_thread(query.execute)
            return response.data
            
        except Exception as e:
            logger.error("supabase_get_errors_failed", error=str(e))
            return []


# SQL for Supabase RPC function (run this in Supabase SQL editor)
SUPABASE_RPC_SQL = """
-- Create model_errors table
CREATE TABLE IF NOT EXISTS model_errors (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    timestamp TIMESTAMPTZ DEFAULT NOW(),
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    error_code INT,
    error_message TEXT,
    request_id TEXT,
    latency_ms INT,
    resolved_by TEXT
);

-- Create model_status table
CREATE TABLE IF NOT EXISTS model_status (
    model TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    last_error TIMESTAMPTZ,
    error_count INT DEFAULT 0,
    is_healthy BOOLEAN DEFAULT TRUE
);

-- Create indexes
CREATE INDEX IF NOT EXISTS idx_model_errors_timestamp ON model_errors(timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_model_errors_provider ON model_errors(provider);
CREATE INDEX IF NOT EXISTS idx_model_status_provider ON model_status(provider);

-- RPC function to increment error count atomically
CREATE OR REPLACE FUNCTION increment_model_error(
    p_model TEXT,
    p_provider TEXT,
    p_timestamp TIMESTAMPTZ
)
RETURNS VOID AS $$
BEGIN
    INSERT INTO model_status (model, provider, last_error, error_count, is_healthy)
    VALUES (p_model, p_provider, p_timestamp, 1, FALSE)
    ON CONFLICT (model) DO UPDATE SET
        last_error = p_timestamp,
        error_count = model_status.error_count + 1,
        is_healthy = FALSE;
END;
$$ LANGUAGE plpgsql;
"""