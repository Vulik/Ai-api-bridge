"""
Configuration schemas for providers and fallback chain.
"""

from typing import Optional

from pydantic import BaseModel, Field, HttpUrl


class FallbackChainItem(BaseModel):
    """Configuration for a single fallback chain entry."""
    
    provider: str = Field(..., description="Provider name (e.g., 'groq', 'openai')")
    model: str = Field(..., description="Model identifier")
    max_retries: int = Field(default=2, ge=0, le=10)
    retry_delay_ms: int = Field(default=500, ge=0, le=30000)
    timeout_seconds: Optional[float] = Field(default=None, ge=1, le=300)
    
    class Config:
        extra = "allow"


class ProviderConfig(BaseModel):
    """Configuration for an AI provider."""
    
    provider: str = Field(..., description="Provider type identifier")
    base_url: str = Field(..., description="API base URL")
    api_key: str = Field(default="", description="API key (set via env)")
    default_model: Optional[str] = Field(default=None)
    timeout_seconds: float = Field(default=60.0, ge=1, le=300)
    headers: dict[str, str] = Field(default_factory=dict)
    
    class Config:
        extra = "allow"