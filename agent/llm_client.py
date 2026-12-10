"""OpenAI-compatible Chat Completions client with tool calling and loopback proxy bypass."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Optional
from urllib.parse import urlparse

import requests

from agent.config import LLMConfig


def _is_loopback_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


def _extract_json_object(text: str) -> dict[str, Any]:
    """Extract the first valid JSON object from raw text or a fenced markdown block."""
    raw = text.strip()
    decoder = json.JSONDecoder()

    # Try fenced ```json ... ``` block first
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.DOTALL | re.IGNORECASE)
    if m:
        obj, _ = decoder.raw_decode(m.group(1).lstrip())
        if isinstance(obj, dict):
            return obj

    # Locate first opening brace and decode first complete JSON object (tolerates trailing extra data)
    start = raw.find("{")
    if start != -1:
        obj, _ = decoder.raw_decode(raw[start:])
        if isinstance(obj, dict):
            return obj

    msg = f"Could not extract JSON object from LLM response: {raw[:300]}"
    raise ValueError(msg)


@dataclass
class LLMResponse:
    """Structured response from one LLM completion call."""

    parsed_action: dict[str, Any]
    assistant_content: str = ""
    reasoning_content: str = ""
    tool_call_id: Optional[str] = None
    tool_name: Optional[str] = None
    model: str = ""
    usage: dict[str, Any] = field(default_factory=dict)
    raw_response: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "parsed_action": self.parsed_action,
            "assistant_content": self.assistant_content,
            "reasoning_content": self.reasoning_content,
            "tool_call_id": self.tool_call_id,
            "tool_name": self.tool_name,
            "model": self.model,
            "usage": self.usage,
        }


class OpenAICompatibleLLMClient:
    """Minimal, proxy-safe OpenAI Chat Completions client supporting tool calling."""

    TOOL_NAME = "propose_sampling_action"

    def __init__(self, config: Optional[LLMConfig] = None) -> None:
        self.config = config if config is not None else LLMConfig()
        self.session = requests.Session()
        # Crucial in environments where HTTP_PROXY=127.0.0.1:7890 is exported for MSA/git:
        # never route local loopback gateway calls (e.g. 127.0.0.1:3425) through an HTTP proxy.
        if _is_loopback_url(self.config.base_url):
            self.session.trust_env = False

    def propose_action(
        self,
        messages: list[dict[str, Any]],
        action_schema: dict[str, Any],
    ) -> LLMResponse:
        """Send messages + SamplingAction tool schema and return parsed action dict."""
        endpoint = self.config.base_url.rstrip("/") + "/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        tool_def = {
            "type": "function",
            "function": {
                "name": self.TOOL_NAME,
                "description": (
                    "Submit the next structured SamplingAction for Boltz-2 guided conformational "
                    "sampling, including Mandatory Rationale, steering parameters, optional built-in "
                    "RMSD terms, and/or a protein-specific differentiable `custom_cv` PyTorch function."
                ),
                "parameters": action_schema,
            },
        }
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "tools": [tool_def],
            "tool_choice": {"type": "function", "function": {"name": self.TOOL_NAME}},
            "temperature": float(self.config.temperature),
            "max_tokens": int(self.config.max_tokens),
        }
        if self.config.reasoning_effort:
            payload["reasoning_effort"] = self.config.reasoning_effort

        # Transport-level retry with exponential backoff for transient 429/5xx gateway errors
        retry_delays = (4.0, 10.0, 20.0)
        resp = None
        last_exc: Optional[Exception] = None
        for http_try in range(len(retry_delays) + 1):
            try:
                cur_payload = dict(payload)
                # On repeated 502/timeout, step down reasoning_effort to relieve upstream gateway load
                if http_try >= 2 and cur_payload.get("reasoning_effort") == "high":
                    cur_payload["reasoning_effort"] = "low"
                resp = self.session.post(
                    endpoint,
                    headers=headers,
                    json=cur_payload,
                    timeout=float(self.config.timeout_sec),
                )
                if resp.status_code == 400 and "reasoning_effort" in cur_payload:
                    cur_payload.pop("reasoning_effort", None)
                    resp = self.session.post(
                        endpoint,
                        headers=headers,
                        json=cur_payload,
                        timeout=float(self.config.timeout_sec),
                    )
                if resp.status_code in (429, 500, 502, 503, 504) and http_try < len(retry_delays):
                    time.sleep(retry_delays[http_try])
                    continue
                resp.raise_for_status()
                data = resp.json()
                finish_reason = (data.get("choices") or [{}])[0].get("finish_reason")
                if finish_reason == "length" and http_try < len(retry_delays):
                    # Reasoning tokens hit max_tokens ceiling: step down reasoning_effort and retry cleanly
                    if payload.get("reasoning_effort") == "high":
                        payload["reasoning_effort"] = "medium"
                    elif payload.get("reasoning_effort") == "medium":
                        payload["reasoning_effort"] = "low"
                    else:
                        payload.pop("reasoning_effort", None)
                    continue
                break
            except requests.RequestException as exc:
                last_exc = exc
                if http_try < len(retry_delays):
                    time.sleep(retry_delays[http_try])
                    continue
                raise
        assert resp is not None
        data = resp.json()

        choice = data["choices"][0]
        message = choice.get("message", {})
        assistant_content = str(message.get("content") or "")
        reasoning_content = str(
            message.get("reasoning_content") or message.get("reasoning") or ""
        )

        tool_calls = message.get("tool_calls") or []
        parsed_action: dict[str, Any]
        tool_call_id: Optional[str] = None
        tool_name: Optional[str] = None

        if tool_calls:
            tc = tool_calls[0]
            tool_call_id = tc.get("id")
            fn = tc.get("function") or {}
            tool_name = fn.get("name")
            raw_args = fn.get("arguments", "{}")
            if isinstance(raw_args, str):
                parsed_action = _extract_json_object(raw_args)
            elif isinstance(raw_args, dict):
                parsed_action = raw_args
            else:
                msg = f"Unexpected tool call arguments type: {type(raw_args)}"
                raise ValueError(msg)
        else:
            parsed_action = _extract_json_object(assistant_content)

        return LLMResponse(
            parsed_action=parsed_action,
            assistant_content=assistant_content,
            reasoning_content=reasoning_content,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            model=str(data.get("model") or self.config.model),
            usage=dict(data.get("usage") or {}),
            raw_response=data,
        )
