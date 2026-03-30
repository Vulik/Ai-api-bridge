"""
Configuration management using Pydantic Settings.
Supports environment variables with YAML fallback.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import yaml
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.schemas.config import (
    FallbackChainItem, 
    ProviderConfig, 
    GlobalRetryConfig,
    ResolvedRetryConfig,
)


class Settings(BaseSettings):
    """
    Main application settings.
    Environment variables take precedence over config file.
    """
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="BRIDGE_",
        extra="ignore",
    )

    # Server Configuration
    host: str = Field(default="0.0.0.0", description="Server host")
    port: int = Field(default=8000, description="Server port")
    debug: bool = Field(default=False, description="Debug mode")
    
    # Config File Path
    config_path: str = Field(
        default="config/config.yaml",
        description="Path to YAML configuration file"
    )
    
    # ========== GLOBAL RETRY DEFAULTS ==========
    default_max_retries: int = Field(default=2, ge=0, le=10)
    default_retry_delay_ms: int = Field(default=500, ge=0, le=30000)
    default_timeout_seconds: float = Field(default=60.0, ge=1, le=300)
    default_retry_backoff_multiplier: float = Field(default=1.5, ge=1.0, le=5.0)
    default_retry_max_delay_ms: int = Field(default=10000, ge=1000, le=60000)
    
    # Supabase Configuration
    supabase_url: str = Field(default="", description="Supabase project URL")
    supabase_key: str = Field(default="", description="Supabase anon/service key")
    supabase_enabled: bool = Field(default=True, description="Enable Supabase logging")
    
    # ========== PROVIDER API KEYS (Support Multiple) ==========
    # Single key (legacy)
    openai_api_key: Optional[str] = Field(default=None)
    anthropic_api_key: Optional[str] = Field(default=None)
    groq_api_key: Optional[str] = Field(default=None)
    openrouter_api_key: Optional[str] = Field(default=None)
    gemini_api_key: Optional[str] = Field(default=None)
    
    # Multiple keys (comma-separated)
    openai_api_keys: Optional[str] = Field(default=None)
    anthropic_api_keys: Optional[str] = Field(default=None)
    groq_api_keys: Optional[str] = Field(default=None)
    openrouter_api_keys: Optional[str] = Field(default=None)
    gemini_api_keys: Optional[str] = Field(default=None)
    
    # Loaded from YAML
    global_retry: GlobalRetryConfig = Field(default_factory=GlobalRetryConfig)
    fallback_chain: list[FallbackChainItem] = Field(default_factory=list)
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self._load_yaml_config()
        self._apply_env_overrides()
        self._apply_env_api_keys()
    
    def _load_yaml_config(self) -> None:
        """Load configuration from YAML file."""
        config_file = Path(self.config_path)
        
        if not config_file.exists():
            return
            
        with open(config_file, "r") as f:
            yaml_config = yaml.safe_load(f) or {}
        
        # Load global retry config
        if "global" in yaml_config:
            global_cfg = yaml_config["global"]
            self.global_retry = GlobalRetryConfig(
                max_retries=global_cfg.get("max_retries", self.default_max_retries),
                retry_delay_ms=global_cfg.get("retry_delay_ms", self.default_retry_delay_ms),
                timeout_seconds=global_cfg.get("timeout_seconds", self.default_timeout_seconds),
                retry_backoff_multiplier=global_cfg.get("retry_backoff_multiplier", self.default_retry_backoff_multiplier),
                retry_max_delay_ms=global_cfg.get("retry_max_delay_ms", self.default_retry_max_delay_ms),
            )
        else:
            # Use env defaults
            self.global_retry = GlobalRetryConfig(
                max_retries=self.default_max_retries,
                retry_delay_ms=self.default_retry_delay_ms,
                timeout_seconds=self.default_timeout_seconds,
                retry_backoff_multiplier=self.default_retry_backoff_multiplier,
                retry_max_delay_ms=self.default_retry_max_delay_ms,
            )
        
        # Load fallback chain
        if "fallback_chain" in yaml_config and not self.fallback_chain:
            self.fallback_chain = [
                FallbackChainItem(**item) 
                for item in yaml_config["fallback_chain"]
            ]
        
        # Load provider configs
        if "providers" in yaml_config and not self.providers:
            self.providers = {
                name: ProviderConfig(**config)
                for name, config in yaml_config["providers"].items()
            }
    
    def _apply_env_overrides(self) -> None:
        """Apply environment variable overrides to global config."""
        self.global_retry = GlobalRetryConfig(
            max_retries=self.default_max_retries,
            retry_delay_ms=self.default_retry_delay_ms,
            timeout_seconds=self.default_timeout_seconds,
            retry_backoff_multiplier=self.default_retry_backoff_multiplier,
            retry_max_delay_ms=self.default_retry_max_delay_ms,
        )
    
    def _apply_env_api_keys(self) -> None:
        """Apply environment API keys to provider configs."""
        env_key_mapping = {
            "openai": (self.openai_api_key, self.openai_api_keys),
            "anthropic": (self.anthropic_api_key, self.anthropic_api_keys),
            "groq": (self.groq_api_key, self.groq_api_keys),
            "openrouter": (self.openrouter_api_key, self.openrouter_api_keys),
            "gemini": (self.gemini_api_key, self.gemini_api_keys),
        }
        
        for provider_name, (single_key, multi_keys) in env_key_mapping.items():
            if provider_name not in self.providers:
                continue
            
            provider = self.providers[provider_name]
            all_keys = []
            
            # Add single key
            if single_key:
                all_keys.append(single_key)
            
            # Add multiple keys (comma-separated)
            if multi_keys:
                keys = [k.strip() for k in multi_keys.split(',') if k.strip()]
                all_keys.extend(keys)
            
            # Deduplicate while preserving order
            seen = set()
            unique_keys = []
            for k in all_keys:
                if k not in seen:
                    seen.add(k)
                    unique_keys.append(k)
            
            if unique_keys:
                provider.api_keys = unique_keys
                provider.api_key = unique_keys[0]  # Legacy compatibility
    
    def resolve_retry_config(
        self,
        chain_item: FallbackChainItem,
        provider_config: Optional[ProviderConfig] = None,
    ) -> ResolvedRetryConfig:
        """
        Resolve retry configuration by merging:
        1. Global defaults
        2. Provider-level overrides
        3. Fallback chain item overrides
        """
        # Start with global
        max_retries = self.global_retry.max_retries
        retry_delay_ms = self.global_retry.retry_delay_ms
        timeout_seconds = self.global_retry.timeout_seconds
        
        # Apply provider-level overrides
        if provider_config:
            if provider_config.max_retries is not None:
                max_retries = provider_config.max_retries
            if provider_config.retry_delay_ms is not None:
                retry_delay_ms = provider_config.retry_delay_ms
            if provider_config.timeout_seconds is not None:
                timeout_seconds = provider_config.timeout_seconds
        
        # Apply item-level overrides
        if chain_item.max_retries is not None:
            max_retries = chain_item.max_retries
        if chain_item.retry_delay_ms is not None:
            retry_delay_ms = chain_item.retry_delay_ms
        if chain_item.timeout_seconds is not None:
            timeout_seconds = chain_item.timeout_seconds
        
        return ResolvedRetryConfig(
            max_retries=max_retries,
            retry_delay_ms=retry_delay_ms,
            timeout_seconds=timeout_seconds,
            retry_backoff_multiplier=self.global_retry.retry_backoff_multiplier,
            retry_max_delay_ms=self.global_retry.retry_max_delay_ms,
        )


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()