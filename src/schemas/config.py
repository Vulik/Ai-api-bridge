"""
Configuration schemas for providers and fallback chain.
Supports global defaults, provider-level, and item-level overrides.
"""

from typing import Optional

from pydantic import BaseModel, Field, field_validator


class GlobalRetryConfig(BaseModel):
    """Global default retry and timeout settings."""
    
    max_retries: int = Field(default=2, ge=0, le=10)
    retry_delay_ms: int = Field(default=500, ge=0, le=30000)
    timeout_seconds: float = Field(default=60.0, ge=1, le=300)
    
    # Exponential backoff settings
    retry_backoff_multiplier: float = Field(default=1.5, ge=1.0, le=5.0)
    retry_max_delay_ms: int = Field(default=10000, ge=1000, le=60000)


class FallbackChainItem(BaseModel):
    """
    Configuration for a single fallback chain entry.
    If retry settings are None, global defaults will be used.
    """
    
    provider: str = Field(..., description="Provider name (e.g., 'groq', 'openai')")
    model: str = Field(..., description="Model identifier")
    
    # Optional overrides (None = use global/provider default)
    max_retries: Optional[int] = Field(default=None, ge=0, le=10)
    retry_delay_ms: Optional[int] = Field(default=None, ge=0, le=30000)
    timeout_seconds: Optional[float] = Field(default=None, ge=1, le=300)
    
    # Optional: specific API key index to use (for testing)
    api_key_index: Optional[int] = Field(default=None, ge=0)
    
    class Config:
        extra = "allow"


class ProviderConfig(BaseModel):
    """
    Configuration for an AI provider.
    Supports multiple API keys for redundancy.
    """
    
    provider: str = Field(..., description="Provider type identifier")
    base_url: str = Field(..., description="API base URL")
    
    # Support both single key and multiple keys
    api_key: Optional[str] = Field(default=None, description="Single API key (legacy)")
    api_keys: list[str] = Field(default_factory=list, description="Multiple API keys")
    
    # Provider-level defaults (override global)
    default_model: Optional[str] = Field(default=None)
    max_retries: Optional[int] = Field(default=None, ge=0, le=10)
    retry_delay_ms: Optional[int] = Field(default=None, ge=0, le=30000)
    timeout_seconds: Optional[float] = Field(default=None, ge=1, le=300)
    
    headers: dict[str, str] = Field(default_factory=dict)
    
    class Config:
        extra = "allow"
    
    @field_validator('api_keys', mode='before')
    @classmethod
    def ensure_list(cls, v):
        if v is None:
            return []
        if isinstance(v, str):
            # Support comma-separated keys
            return [k.strip() for k in v.split(',') if k.strip()]
        return v
    
    def get_all_api_keys(self) -> list[str]:
        """Get all available API keys (merges api_key and api_keys)."""
        keys = list(self.api_keys)  # Copy
        if self.api_key and self.api_key not in keys:
            keys.insert(0, self.api_key)
        return [k for k in keys if k]  # Filter empty
    
    def model_post_init(self, __context):
        """Merge single api_key into api_keys list."""
        if self.api_key and self.api_key not in self.api_keys:
            self.api_keys.insert(0, self.api_key)


class ResolvedRetryConfig(BaseModel):
    """Resolved retry configuration after merging all levels."""
    
    max_retries: int
    retry_delay_ms: int
    timeout_seconds: float
    retry_backoff_multiplier: float = 1.5
    retry_max_delay_ms: int = 10000
    
    def get_delay_for_attempt(self, attempt: int) -> float:
        """Calculate delay with exponential backoff."""
        delay = self.retry_delay_ms * (self.retry_backoff_multiplier ** attempt)
        return min(delay, self.retry_max_delay_ms) / 1000  # Convert to seconds