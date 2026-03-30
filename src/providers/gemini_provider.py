"""
Google Gemini provider adapter.
Handles conversion between OpenAI and Gemini API formats.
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


class GeminiProvider(BaseProvider):
    """
    Google Gemini API adapter.
    Converts between OpenAI chat format and Gemini generateContent format.
    """
    
    PROVIDER_NAME = "gemini"
    DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
    
    def __init__(
        self,
        api_key: str,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 60.0,
        extra_headers: Optional[dict[str, str]] = None,
    ):
        super().__init__(api_key, base_url, timeout, extra_headers)
        self._current_model: str = ""
    
    def _get_auth_headers(self) -> dict[str, str]:
        # Gemini uses API key as query parameter, not header
        return {}
    
    def _get_endpoint(self) -> str:
        # Endpoint includes model name
        action = "streamGenerateContent" if self._streaming else "generateContent"
        return f"/models/{self._current_model}:{action}?key={self.api_key}"
    
    def transform_request(
        self,
        request: ChatCompletionRequest,
        target_model: str,
    ) -> dict[str, Any]:
        """Transform OpenAI request to Gemini format."""
        
        self._current_model = target_model
        self._streaming = request.stream
        
        # Convert messages to Gemini format
        contents = []
        system_instruction = None
        
        for msg in request.messages:
            if msg.role == "system":
                # Gemini uses systemInstruction
                system_instruction = {
                    "parts": [{"text": msg.content if isinstance(msg.content, str) else ""}]
                }
            else:
                role = "user" if msg.role == "user" else "model"
                content = msg.content if isinstance(msg.content, str) else ""
                contents.append({
                    "role": role,
                    "parts": [{"text": content}],
                })
        
        body: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {},
        }
        
        if system_instruction:
            body["systemInstruction"] = system_instruction
        
        # Map generation parameters
        gen_config = body["generationConfig"]
        
        if request.temperature is not None:
            gen_config["temperature"] = request.temperature
        
        if request.top_p is not None:
            gen_config["topP"] = request.top_p
        
        if request.max_tokens is not None:
            gen_config["maxOutputTokens"] = request.max_tokens
        
        if request.stop:
            gen_config["stopSequences"] = (
                request.stop if isinstance(request.stop, list) else [request.stop]
            )
        
        return body
    
    def transform_response(
        self,
        response_data: dict[str, Any],
        original_request: ChatCompletionRequest,
    ) -> ChatCompletionResponse:
        """Transform Gemini response to OpenAI format."""
        
        candidates = response_data.get("candidates", [{}])
        first_candidate = candidates[0] if candidates else {}
        
        # Extract text from parts
        content_parts = first_candidate.get("content", {}).get("parts", [])
        text_content = "".join(p.get("text", "") for p in content_parts)
        
        # Map finish reason
        finish_reason_map = {
            "STOP": "stop",
            "MAX_TOKENS": "length",
            "SAFETY": "content_filter",
        }
        finish_reason = finish_reason_map.get(
            first_candidate.get("finishReason", "STOP"),
            "stop"
        )
        
        # Extract usage
        usage_meta = response_data.get("usageMetadata", {})
        usage = Usage(
            prompt_tokens=usage_meta.get("promptTokenCount", 0),
            completion_tokens=usage_meta.get("candidatesTokenCount", 0),
            total_tokens=usage_meta.get("totalTokenCount", 0),
        )
        
        return ChatCompletionResponse(
            id=f"chatcmpl-{uuid.uuid4().hex[:8]}",
            created=int(time.time()),
            model=original_request.model,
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
        """Transform Gemini streaming response to OpenAI SSE format."""
        
        # Gemini streams JSON objects
        try:
            # Handle potential array wrapper
            if chunk.startswith("["):
                chunk = chunk[1:]
            if chunk.startswith(","):
                chunk = chunk[1:]
            if chunk.endswith("]"):
                chunk = chunk[:-1]
            
            chunk = chunk.strip()
            if not chunk:
                return None
                
            data = json.loads(chunk)
        except json.JSONDecodeError:
            return None
        
        candidates = data.get("candidates", [])
        if not candidates:
            return None
        
        first_candidate = candidates[0]
        content_parts = first_candidate.get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in content_parts)
        
        finish_reason = None
        if first_candidate.get("finishReason"):
            finish_reason_map = {
                "STOP": "stop",
                "MAX_TOKENS": "length",
            }
            finish_reason = finish_reason_map.get(
                first_candidate.get("finishReason"),
                "stop"
            )
        
        openai_chunk = ChatCompletionChunk(
            id=f"chatcmpl-{uuid.uuid4().hex[:8]}",
            created=int(time.time()),
            model=original_request.model,
            choices=[
                StreamChoice(
                    index=0,
                    delta=DeltaMessage(content=text if not finish_reason else None),
                    finish_reason=finish_reason,
                )
            ],
        )
        
        result = f"data: {openai_chunk.model_dump_json()}\n\n"
        
        if finish_reason:
            result += "data: [DONE]\n\n"
        
        return result