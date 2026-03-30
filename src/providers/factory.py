"""
Provider factory for creating provider instances.
Supports dynamic provider registration.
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
    
    # Cache of instantiated providers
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
    ) -> BaseProvider:
        """
        Create a provider instance from configuration.
        
        Args:
            config: Provider configuration
            cache: Whether to cache the instance
            
        Returns:
            Configured provider instance
            
        Raises:
            ConfigurationError: If provider type is unknown
        """
        provider_type = config.provider.lower()
        cache_key = f"{provider_type}:{config.base_url}"
        
        # Return cached instance if available
        if cache and cache_key in cls._instances:
            return cls._instances[cache_key]
        
        # Get provider class
        provider_class = cls._registry.get(provider_type)
        
        if not provider_class:
            raise ConfigurationError(
                f"Unknown provider type: {provider_type}. "
                f"Available: {list(cls._registry.keys())}"
            )
        
        # Create instance
        instance = provider_class(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=config.timeout_seconds,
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