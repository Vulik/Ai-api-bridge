"""
OpenAI provider adapter.
Handles direct OpenAI API communication.
"""

import json
import time
from typing import Any, Optional

from src.providers.base import BaseProvider
from src.schemas.openai import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    Choice,
    ChoiceMessage,
    Usage,
)


class OpenAIProvider(BaseProvider):
    """
    OpenAI API adapter.
    Since we use OpenAI format internally, this is mostly a passthrough.
    """
    
    PROVIDER_NAME = "openai"
    DEFAULT_BASE_URL = "https://api.openai.com/v1"
    
    def __init__(
        self,
        api_key: str,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 60.0,
        extra_headers: Optional[dict[str, str]] = None,
        organization: Optional[str] = None,
    ):
        super().__init__(api_key, base_url, timeout, extra_headers)
        self.organization = organization
    
    def _get_auth_headers(self) -> dict[str, str]:
        headers = {"Authorization": f"Bearer {self.api_key}"}
        if self.organization:
            headers["OpenAI-Organization"] = self.organization
        return headers
    
    def _get_endpoint(self) -> str:
        return "/chat/completions"
    
    def transform_request(
        self,
        request: ChatCompletionRequest,
        target_model: str,
    ) -> dict[str, Any]:
        """OpenAI format is our canonical format, minimal transformation."""
        data = request.model_dump(exclude_none=True)
        data["model"] = target_model
        return data
    
    def transform_response(
        self,
        response_data: dict[str, Any],
        original_request: ChatCompletionRequest,
    ) -> ChatCompletionResponse:
        """Direct mapping from OpenAI response."""
        return ChatCompletionResponse(
            id=response_data.get("id", f"chatcmpl-{int(time.time())}"),
            created=response_data.get("created", int(time.time())),
            model=response_data.get("model", original_request.model),
            choices=[
                Choice(
                    index=c.get("index", i),
                    message=ChoiceMessage(
                        role=c.get("message", {}).get("role", "assistant"),
                        content=c.get("message", {}).get("content"),
                        tool_calls=c.get("message", {}).get("tool_calls"),
                    ),
                    finish_reason=c.get("finish_reason"),
                )
                for i, c in enumerate(response_data.get("choices", []))
            ],
            usage=Usage(**response_data["usage"]) if "usage" in response_data else None,
            system_fingerprint=response_data.get("system_fingerprint"),
        )
    
    async def transform_stream_chunk(
        self,
        chunk: str,
        original_request: ChatCompletionRequest,
    ) -> Optional[str]:
        """Pass through OpenAI SSE format."""
        # OpenAI streams in format: data: {...}
        if chunk.startswith("data: "):
            return chunk  # Already in correct format
        return None