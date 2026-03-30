"""
Anthropic (Claude) provider adapter.
Transforms between OpenAI and Anthropic message formats.
"""

import json
import time
import uuid
from typing import Any, Optional

from src.providers.base import BaseProvider
from src.schemas.openai import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionChunk,
    Choice,
    ChoiceMessage,
    DeltaMessage,
    StreamChoice,
    Usage,
)


class AnthropicProvider(BaseProvider):
    """
    Anthropic Claude API adapter.
    Handles message format conversion between OpenAI and Anthropic.
    """
    
    PROVIDER_NAME = "anthropic"
    DEFAULT_BASE_URL = "https://api.anthropic.com"
    API_VERSION = "2023-06-01"
    
    def __init__(
        self,
        api_key: str,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 60.0,
        extra_headers: Optional[dict[str, str]] = None,
    ):
        super().__init__(api_key, base_url, timeout, extra_headers)
        self._stream_message_id: Optional[str] = None
    
    def _get_auth_headers(self) -> dict[str, str]:
        return {
            "x-api-key": self.api_key,
            "anthropic-version": self.API_VERSION,
        }
    
    def _get_endpoint(self) -> str:
        return "/v1/messages"
    
    def transform_request(
        self,
        request: ChatCompletionRequest,
        target_model: str,
    ) -> dict[str, Any]:
        """Transform OpenAI request to Anthropic format."""
        
        # Extract system message if present
        system_content = None
        messages = []
        
        for msg in request.messages:
            if msg.role == "system":
                # Anthropic uses top-level system parameter
                if isinstance(msg.content, str):
                    system_content = msg.content
                elif isinstance(msg.content, list):
                    # Handle content parts
                    text_parts = [p.text for p in msg.content if p.type == "text" and p.text]
                    system_content = "\n".join(text_parts)
            else:
                # Convert message format
                anthropic_msg = {
                    "role": "user" if msg.role == "user" else "assistant",
                    "content": self._convert_content(msg.content),
                }
                messages.append(anthropic_msg)
        
        # Build Anthropic request
        body: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "max_tokens": request.max_tokens or 4096,
        }
        
        if system_content:
            body["system"] = system_content
        
        if request.temperature is not None:
            body["temperature"] = request.temperature
        
        if request.top_p is not None:
            body["top_p"] = request.top_p
        
        if request.stop:
            body["stop_sequences"] = (
                request.stop if isinstance(request.stop, list) else [request.stop]
            )
        
        return body
    
    def _convert_content(
        self, 
        content: Optional[str | list],
    ) -> str | list[dict[str, Any]]:
        """Convert OpenAI content format to Anthropic format."""
        if content is None:
            return ""
        
        if isinstance(content, str):
            return content
        
        # Handle content parts (multimodal)
        anthropic_content = []
        for part in content:
            if part.type == "text":
                anthropic_content.append({
                    "type": "text",
                    "text": part.text or "",
                })
            elif part.type == "image_url" and part.image_url:
                # Convert image URL to Anthropic format
                anthropic_content.append({
                    "type": "image",
                    "source": {
                        "type": "url",
                        "url": part.image_url.get("url", ""),
                    },
                })
        
        return anthropic_content if anthropic_content else ""
    
    def transform_response(
        self,
        response_data: dict[str, Any],
        original_request: ChatCompletionRequest,
    ) -> ChatCompletionResponse:
        """Transform Anthropic response to OpenAI format."""
        
        # Extract text content from Anthropic response
        content_blocks = response_data.get("content", [])
        text_content = ""
        for block in content_blocks:
            if block.get("type") == "text":
                text_content += block.get("text", "")
        
        # Map stop reason
        stop_reason_map = {
            "end_turn": "stop",
            "max_tokens": "length",
            "stop_sequence": "stop",
        }
        finish_reason = stop_reason_map.get(
            response_data.get("stop_reason", ""),
            "stop"
        )
        
        # Build usage info
        usage_data = response_data.get("usage", {})
        usage = Usage(
            prompt_tokens=usage_data.get("input_tokens", 0),
            completion_tokens=usage_data.get("output_tokens", 0),
            total_tokens=(
                usage_data.get("input_tokens", 0) + 
                usage_data.get("output_tokens", 0)
            ),
        )
        
        return ChatCompletionResponse(
            id=response_data.get("id", f"chatcmpl-{uuid.uuid4().hex[:8]}"),
            created=int(time.time()),
            model=response_data.get("model", original_request.model),
            choices=[
                Choice(
                    index=0,
                    message=ChoiceMessage(
                        role="assistant",
                        content=text_content,
                    ),
                    finish_reason=finish_reason,
                )
            ],
            usage=usage,
        )
    
    async def transform_stream_chunk(
        self,
        chunk: str,
        original_request: ChatCompletionRequest,
    ) -> Optional[str]:
        """Transform Anthropic SSE to OpenAI SSE format."""
        
        if not chunk.startswith("data: "):
            # Handle event type lines
            if chunk.startswith("event: "):
                return None
            return None
        
        try:
            data = json.loads(chunk[6:])  # Remove "data: " prefix
        except json.JSONDecodeError:
            return None
        
        event_type = data.get("type", "")
        
        if event_type == "message_start":
            # Store message ID for subsequent chunks
            self._stream_message_id = data.get("message", {}).get("id", f"msg_{uuid.uuid4().hex[:8]}")
            return None
        
        elif event_type == "content_block_delta":
            delta = data.get("delta", {})
            if delta.get("type") == "text_delta":
                text = delta.get("text", "")
                openai_chunk = ChatCompletionChunk(
                    id=self._stream_message_id or f"chatcmpl-{uuid.uuid4().hex[:8]}",
                    created=int(time.time()),
                    model=original_request.model,
                    choices=[
                        StreamChoice(
                            index=0,
                            delta=DeltaMessage(content=text),
                            finish_reason=None,
                        )
                    ],
                )
                return f"data: {openai_chunk.model_dump_json()}\n\n"
        
        elif event_type == "message_stop":
            # Send final chunk with finish_reason
            openai_chunk = ChatCompletionChunk(
                id=self._stream_message_id or f"chatcmpl-{uuid.uuid4().hex[:8]}",
                created=int(time.time()),
                model=original_request.model,
                choices=[
                    StreamChoice(
                        index=0,
                        delta=DeltaMessage(),
                        finish_reason="stop",
                    )
                ],
            )
            return f"data: {openai_chunk.model_dump_json()}\n\ndata: [DONE]\n\n"
        
        return None