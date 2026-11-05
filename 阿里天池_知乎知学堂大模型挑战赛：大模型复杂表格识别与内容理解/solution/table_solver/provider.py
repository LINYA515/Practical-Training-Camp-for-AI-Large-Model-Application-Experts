"""Beijing-only Qwen Chat Completions with no implicit retry or redirect.

Image upper bound: https://help.aliyun.com/zh/model-studio/vision specifies
ceil(max_pixels / (32 * 32)) + 2 tokens for Qwen3.8 / Qwen3.7 images.
Text is reserved at one token per UTF-8 byte of the image-redacted request,
plus 128 tokens per message and 4096 tokens for framing/schema overhead.
Output reservations include the official API's maximum 10-token overrun of
max_completion_tokens; https://help.aliyun.com/zh/model-studio/qwen-api-via-openai-chat-completions.
The caller must run real requests on its authorised ECS instance.
"""

from __future__ import annotations

import copy
import http.client
import json
import math
import re
import urllib.error
import urllib.parse
import urllib.request


MODELS = frozenset({"qwen3.8-max", "qwen3.7-plus-2026-05-26"})


class ProviderError(RuntimeError):
    """A sanitised provider failure; response bodies never appear in errors."""


class ProviderAuthenticationError(ProviderError):
    """Credentials or model permissions require user intervention."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _positive_int(value, name: str, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 < value <= maximum:
        raise ValueError(f"{name} must be an integer in 1..{maximum}.")
    return value


def _cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    if model == "qwen3.8-max":
        input_rate, output_rate = 12, 36
    else:
        input_rate, output_rate = (2, 8) if prompt_tokens <= 256_000 else (6, 24)
    return (prompt_tokens * input_rate + completion_tokens * output_rate) / 1_000_000


class QwenClient:
    def __init__(self, base_url: str, api_key: str, ledger, config: dict):
        url = urllib.parse.urlsplit(base_url)
        allowed_host = url.hostname == "dashscope.aliyuncs.com" or bool(re.fullmatch(r"[a-z0-9][a-z0-9-]*\.cn-beijing\.maas\.aliyuncs\.com", url.hostname or ""))
        if not allowed_host or url.scheme != "https" or url.port not in (None, 443) or url.username or url.password or url.query or url.fragment or url.path.rstrip("/") != "/compatible-mode/v1":
            raise ValueError("Only the official Beijing HTTPS compatible-mode endpoint is allowed.")
        if not isinstance(api_key, str) or not api_key.strip() or "\r" in api_key or "\n" in api_key:
            raise ValueError("A non-empty API key without newline characters is required.")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self._api_key = api_key
        self.ledger = ledger
        self.max_completion_tokens = _positive_int(config.get("max_completion_tokens", 8192), "max_completion_tokens", 65_536)
        self.thinking_budget = _positive_int(config.get("thinking_budget", 4096), "thinking_budget", self.max_completion_tokens)
        self.max_pixels = _positive_int(config.get("max_pixels", 16_777_216), "max_pixels", 16_777_216)
        self.input_token_cap = _positive_int(config.get("input_token_cap", 128_000), "input_token_cap", 900_000)
        if self.max_pixels < 65_536:
            raise ValueError("max_pixels must be at least 65536 for readable table images.")
        if config.get("enable_thinking", True) is not True:
            raise ValueError("This competition pipeline requires enable_thinking=true.")
        self.timeout = float(config.get("timeout_seconds", 240))
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("timeout_seconds must be finite and positive.")
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())

    def _payload(self, messages: list, model: str, response_schema: dict) -> tuple[dict, int]:
        if model not in MODELS:
            raise ValueError("Model is outside the approved competition allowlist.")
        if not isinstance(messages, list) or not messages or not isinstance(response_schema, dict):
            raise ValueError("Non-empty messages and a JSON schema object are required.")
        prepared = copy.deepcopy(messages)
        visual_tokens = 0
        image_count = 0
        for message in prepared:
            if not isinstance(message, dict) or message.get("role") not in {"system", "user", "assistant"}:
                raise ValueError("Messages must use system, user or assistant roles.")
            content = message.get("content")
            if isinstance(content, str):
                continue
            if not isinstance(content, list):
                raise ValueError("Message content must be text or a list of text/image parts.")
            for part in content:
                if not isinstance(part, dict) or part.get("type") not in {"text", "image_url"}:
                    raise ValueError("Only text and image_url content parts are supported.")
                if part["type"] == "text":
                    if not isinstance(part.get("text"), str):
                        raise ValueError("Text content parts must contain a string.")
                    continue
                image = part.get("image_url")
                if not isinstance(image, dict) or not isinstance(image.get("url"), str):
                    raise ValueError("An image_url object with a string URL is required.")
                image_url = image["url"]
                if image_url.startswith("data:image/"):
                    header, separator, encoded = image_url.partition(",")
                    if not separator or not header.endswith(";base64") or not encoded or len(encoded) > 10_000_000:
                        raise ValueError("Images must have non-empty base64 data no larger than 10000000 characters after encoding.")
                elif urllib.parse.urlsplit(image_url).scheme != "https":
                    raise ValueError("Image sources must be HTTPS URLs or base64 image data.")
                max_pixels = _positive_int(part.get("max_pixels", self.max_pixels), "image max_pixels", self.max_pixels)
                min_pixels = _positive_int(part.get("min_pixels", 65_536), "image min_pixels", max_pixels)
                if min_pixels < 65_536:
                    raise ValueError("image min_pixels must be at least 65536.")
                if "max_pixels" in image or "min_pixels" in image:
                    raise ValueError("min_pixels/max_pixels belong on the content part, outside image_url.")
                part["max_pixels"] = max_pixels
                part["min_pixels"] = min_pixels
                visual_tokens += math.ceil(max_pixels / 1024) + 2
                image_count += 1
        if image_count > 250:
            raise ValueError("A request can contain at most 250 images.")
        payload = {
            "model": model, "messages": prepared,
            "stream": True, "stream_options": {"include_usage": True},
            "max_completion_tokens": self.max_completion_tokens,
            "enable_thinking": True, "thinking_budget": self.thinking_budget,
            "vl_high_resolution_images": False,
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "table_answers", "strict": True, "schema": response_schema,
            }},
        }
        estimate_payload = copy.deepcopy(payload)
        for message in estimate_payload["messages"]:
            if isinstance(message.get("content"), list):
                for part in message["content"]:
                    if part["type"] == "image_url":
                        part["image_url"]["url"] = "[image]"
        text_bytes = len(json.dumps(estimate_payload, ensure_ascii=False, allow_nan=False).encode("utf-8"))
        upper_tokens = text_bytes + visual_tokens + 128 * len(messages) + 4096
        if upper_tokens > self.input_token_cap:
            raise ProviderError("Conservative input-token bound exceeds input_token_cap; split the document request.")
        return payload, upper_tokens

    @staticmethod
    def _usage(value: dict) -> dict:
        if not isinstance(value, dict):
            raise ProviderError("Stream did not include valid final token usage.")
        cleaned = {}
        for key in ("prompt_tokens", "completion_tokens"):
            count = value.get(key)
            if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
                raise ProviderError("Stream did not include valid final token usage.")
            cleaned[key] = count
        total = value.get("total_tokens", sum(cleaned.values()))
        if isinstance(total, bool) or not isinstance(total, int) or total != sum(cleaned.values()):
            raise ProviderError("Token usage totals are inconsistent.")
        cleaned["total_tokens"] = total
        for group, key, maximum in (("prompt_tokens_details", "cached_tokens", cleaned["prompt_tokens"]), ("completion_tokens_details", "reasoning_tokens", cleaned["completion_tokens"])):
            count = value.get(group, {}).get(key) if isinstance(value.get(group), dict) else None
            if isinstance(count, int) and not isinstance(count, bool) and 0 <= count <= maximum:
                cleaned[group] = {key: count}
        return cleaned

    def _read_stream(self, response) -> tuple[str, dict, dict]:
        content = []
        usage = None
        finish_reason = None
        done = False
        event_lines = []
        metadata = {"model": None, "id": None}

        def consume():
            nonlocal usage, finish_reason, done
            if not event_lines:
                return
            data = "\n".join(event_lines)
            event_lines.clear()
            if data == "[DONE]":
                done = True
                return
            try:
                event = json.loads(data)
            except (json.JSONDecodeError, TypeError):
                raise ProviderError("Provider sent an invalid JSON stream event.") from None
            if not isinstance(event, dict) or "error" in event:
                raise ProviderError("Provider reported a streaming API error.")
            for key in metadata:
                value = event.get(key)
                if value is not None:
                    if not isinstance(value, str) or not value.strip():
                        raise ProviderError("Provider sent an invalid model or request identifier.")
                    if metadata[key] is not None and metadata[key] != value:
                        raise ProviderError("Provider changed its model or request identifier within one stream.")
                    metadata[key] = value
            if event.get("usage") is not None:
                new_usage = self._usage(event["usage"])
                if usage is not None and usage != new_usage:
                    raise ProviderError("Provider sent conflicting token usage records.")
                usage = new_usage
            choices = event.get("choices", [])
            if not isinstance(choices, list) or len(choices) > 1:
                raise ProviderError("Unexpected choices in provider stream.")
            for choice in choices:
                if not isinstance(choice, dict) or choice.get("index", 0) != 0:
                    raise ProviderError("Unexpected completion index in provider stream.")
                delta = choice.get("delta", {})
                if not isinstance(delta, dict):
                    raise ProviderError("Invalid completion delta.")
                part = delta.get("content")
                if part is not None:
                    if not isinstance(part, str):
                        raise ProviderError("Completion content must be text.")
                    if part and finish_reason is not None:
                        raise ProviderError("Provider sent answer content after the completion finished.")
                    content.append(part)
                # reasoning_content is intentionally neither returned nor persisted.
                if choice.get("finish_reason") is not None:
                    if finish_reason is not None and finish_reason != choice["finish_reason"]:
                        raise ProviderError("Provider sent conflicting completion status records.")
                    finish_reason = choice["finish_reason"]

        for raw_line in response:
            if len(raw_line) > 2 * 1024 * 1024:
                raise ProviderError("Provider stream event exceeded the safe size limit.")
            try:
                line = raw_line.decode("utf-8").rstrip("\r\n")
            except UnicodeDecodeError:
                raise ProviderError("Provider stream is not valid UTF-8.") from None
            if not line:
                consume()
                if done:
                    break
            elif line.startswith("data:"):
                event_lines.append(line[5:].lstrip(" "))
        if not done:
            consume()
        if not done or finish_reason != "stop":
            raise ProviderError("Completion was interrupted or truncated; no complete answer is available.")
        if usage is None:
            raise ProviderError("Complete stream has no token usage; its full reservation remains charged.")
        if not content or not "".join(content).strip():
            raise ProviderError("Provider returned no answer content.")
        return "".join(content), usage, metadata

    def complete(self, messages: list, model: str, phase: str, request_id: str, response_schema: dict) -> dict:
        payload, input_bound = self._payload(messages, model, response_schema)
        encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        request = urllib.request.Request(self.url, data=encoded, method="POST", headers={
            "Authorization": "Bearer " + self._api_key,
            "Content-Type": "application/json", "Accept": "text/event-stream",
        })
        output_bound = self.max_completion_tokens + 10
        self.ledger.reserve(phase, _cost(model, input_bound, output_bound), request_id)
        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                if getattr(response, "status", 200) != 200:
                    raise ProviderError("Provider did not return HTTP 200.")
                content, usage, metadata = self._read_stream(response)
        except urllib.error.HTTPError as exc:
            self.ledger.settle(request_id, None)
            if exc.code in (401, 403, 404):
                raise ProviderAuthenticationError(f"HTTP {exc.code}: API credentials or model access must be checked; no retry was made.") from None
            raise ProviderError(f"HTTP {exc.code}: provider request failed; no retry was made.") from None
        except ProviderError:
            self.ledger.settle(request_id, None)
            raise
        except (OSError, TimeoutError, ValueError, http.client.HTTPException):
            self.ledger.settle(request_id, None)
            raise ProviderError("Provider transport failed or timed out; the full reservation remains charged.") from None
        actual_cost = _cost(model, usage["prompt_tokens"], usage["completion_tokens"])
        self.ledger.settle(request_id, actual_cost, usage)
        if usage["prompt_tokens"] > input_bound or usage["completion_tokens"] > output_bound:
            raise ProviderError("Reported usage exceeded the request token bounds; review before any further calls.")
        return {
            "content": content, "usage": usage, "model": metadata["model"],
            "requested_model": model, "provider_request_id": metadata["id"],
            "request_id": request_id, "cost_cny": actual_cost,
        }
