"""
Provider factory for creating provider instances.
Supports dynamic provider registration and multi-key configuration.
"""

from typing import Any, Optional, Type

from src.providers.base import BaseProvider
from src.providers.openai_provider import OpenAIProvider
from src.providers.anthropic_provider import AnthropicProvider
from src.providers.groq_provider import GroqProvider
from src.providers.openrouter_provider import OpenRouterProvider
from src.providers.gemini_provider import GeminiProvider
from src.providers.generic_provider import GenericProvider
from src.schemas.config import ProviderConfig
from src.core.exceptions import ConfigurationError


class ProviderFactory:
    """
    Factory for creating and managing provider instances.
    """
    
    # Registry of provider classes
    _registry: dict[str, Type[BaseProvider]] = {
        "openai": OpenAIProvider,
        "anthropic": AnthropicProvider,
        "groq": GroqProvider,
        "openrouter": OpenRouterProvider,
        "gemini": GeminiProvider,
        "generic": GenericProvider,
    }
    
    # Cache of instantiated providers (key: provider_type:base_url:key_count)
    _instances: dict[str, BaseProvider] = {}
    
    @classmethod
    def register_provider(
        cls,
        name: str,
        provider_class: Type[BaseProvider],
    ) -> None:
        """Register a new provider class."""
        cls._registry[name.lower()] = provider_class
    
    @classmethod
    def create_provider(
        cls,
        config: ProviderConfig,
        cache: bool = True,
        timeout_override: Optional[float] = None,
    ) -> BaseProvider:
        """
        Create a provider instance from configuration.
        
        Args:
            config: Provider configuration
            cache: Whether to cache the instance
            timeout_override: Override timeout from config
            
        Returns:
            Configured provider instance
            
        Raises:
            ConfigurationError: If provider type is unknown or no API keys
        """
        provider_type = config.provider.lower()
        api_keys = config.get_all_api_keys()
        
        if not api_keys:
            raise ConfigurationError(
                f"No API keys configured for provider: {provider_type}"
            )
        
        # Cache key includes key count to detect config changes
        cache_key = f"{provider_type}:{config.base_url}:{len(api_keys)}"
        
        # Return cached instance if available
        if cache and cache_key in cls._instances:
            instance = cls._instances[cache_key]
            instance.reset_key_rotation()  # Reset for new request
            return instance
        
        # Get provider class
        provider_class = cls._registry.get(provider_type)
        
        if not provider_class:
            raise ConfigurationError(
                f"Unknown provider type: {provider_type}. "
                f"Available: {list(cls._registry.keys())}"
            )
        
        # Determine timeout
        timeout = timeout_override or config.timeout_seconds or 60.0
        
        # Create instance with all API keys
        instance = provider_class(
            api_keys=api_keys,
            base_url=config.base_url,
            timeout=timeout,
            extra_headers=config.headers,
        )
        
        # Cache if requested
        if cache:
            cls._instances[cache_key] = instance
        
        return instance
    
    @classmethod
    async def close_all(cls) -> None:
        """Close all cached provider instances."""
        for provider in cls._instances.values():
            await provider.close()
        cls._instances.clear()
    
    @classmethod
    def get_available_providers(cls) -> list[str]:
        """Get list of registered provider types."""
        return list(cls._registry.keys())
    
    @classmethod
    def clear_cache(cls) -> None:
        """Clear provider cache without closing."""
        cls._instances.clear()