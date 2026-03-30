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

from src.schemas.config import FallbackChainItem, ProviderConfig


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
    
    # Timeout Configuration
    default_timeout_seconds: float = Field(
        default=60.0, 
        description="Default request timeout"
    )
    
    # Config File Path
    config_path: str = Field(
        default="config/config.yaml",
        description="Path to YAML configuration file"
    )
    
    # Supabase Configuration
    supabase_url: str = Field(
        default="", 
        description="Supabase project URL"
    )
    supabase_key: str = Field(
        default="", 
        description="Supabase anon/service key"
    )
    supabase_enabled: bool = Field(
        default=True,
        description="Enable Supabase logging"
    )
    
    # Provider API Keys (override via env)
    openai_api_key: Optional[str] = Field(default=None)
    anthropic_api_key: Optional[str] = Field(default=None)
    groq_api_key: Optional[str] = Field(default=None)
    openrouter_api_key: Optional[str] = Field(default=None)
    gemini_api_key: Optional[str] = Field(default=None)
    
    # Loaded from YAML
    fallback_chain: list[FallbackChainItem] = Field(default_factory=list)
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self._load_yaml_config()
        self._apply_env_api_keys()
    
    def _load_yaml_config(self) -> None:
        """Load configuration from YAML file."""
        config_file = Path(self.config_path)
        
        if not config_file.exists():
            return
            
        with open(config_file, "r") as f:
            yaml_config = yaml.safe_load(f) or {}
        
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
    
    def _apply_env_api_keys(self) -> None:
        """Apply environment API keys to provider configs."""
        env_key_mapping = {
            "openai": self.openai_api_key,
            "anthropic": self.anthropic_api_key,
            "groq": self.groq_api_key,
            "openrouter": self.openrouter_api_key,
            "gemini": self.gemini_api_key,
        }
        
        for provider_name, api_key in env_key_mapping.items():
            if api_key and provider_name in self.providers:
                self.providers[provider_name].api_key = api_key


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()