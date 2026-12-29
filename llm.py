"""
llm.py — Core LLM API service layer (supports OpenAI Responses API & Google Gemini).

Why keep this in a separate file from app.py?
Separating AI/API logic from UI code ("separation of concerns") makes the app
easier to read, test, debug, and upgrade later.

Providers supported:
- OpenAI  : uses the OpenAI Responses API (`client.responses.create`)
- Gemini  : uses Google's OpenAI-compatible endpoint via `client.chat.completions.create`
            (`https://generativelanguage.googleapis.com/v1beta/openai/`)
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import dotenv_values, load_dotenv

# Always resolve .env from the project root (the folder containing llm.py),
# regardless of which working directory Streamlit was launched from.
PROJECT_ROOT = Path(__file__).resolve().parent
ENV_PATH = PROJECT_ROOT / ".env"

# Load environment variables from the project root .env file (if present).
# Variables already set in the OS environment (or cloud host secrets) are preserved.
load_dotenv(dotenv_path=ENV_PATH, override=False)

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

PLACEHOLDER_KEYS = {
    "",
    "your_openai_api_key_here",
    "your_gemini_api_key_here",
    "your-api-key-here",
    "sk-your-key-here",
}

DEFAULT_OPENAI_MODEL = "gpt-4.1-mini"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"

# Standard on-demand pricing per 1,000,000 tokens (USD).
# OpenAI rates: https://openai.com/api/pricing/
# Gemini rates: https://ai.google.dev/gemini-api/docs/pricing
MODEL_CONFIGS: dict[str, dict[str, Any]] = {
    # --- OpenAI Models (Responses API) ---
    "gpt-4.1-nano": {
        "provider": "openai",
        "label": "GPT-4.1 nano (Fastest & Cheapest)",
        "description": "Best for quick learning, simple Q&A, and minimal API cost.",
        "input_per_1m": 0.10,
        "cached_input_per_1m": 0.025,
        "output_per_1m": 0.40,
        "supports_temperature": True,
        "supports_reasoning": False,
        "default_temperature": 0.7,
        "default_max_output_tokens": 1024,
        "max_output_tokens_limit": 4096,
    },
    "gpt-4.1-mini": {
        "provider": "openai",
        "label": "GPT-4.1 mini (Recommended Default)",
        "description": "Great balance of intelligence, speed, and low cost.",
        "input_per_1m": 0.40,
        "cached_input_per_1m": 0.10,
        "output_per_1m": 1.60,
        "supports_temperature": True,
        "supports_reasoning": False,
        "default_temperature": 0.7,
        "default_max_output_tokens": 1024,
        "max_output_tokens_limit": 4096,
    },
    "gpt-4.1": {
        "provider": "openai",
        "label": "GPT-4.1 (High Capability)",
        "description": "Strong general-purpose model for complex writing and coding.",
        "input_per_1m": 2.00,
        "cached_input_per_1m": 0.50,
        "output_per_1m": 8.00,
        "supports_temperature": True,
        "supports_reasoning": False,
        "default_temperature": 0.7,
        "default_max_output_tokens": 1536,
        "max_output_tokens_limit": 4096,
    },
    "gpt-4o-mini": {
        "provider": "openai",
        "label": "GPT-4o mini (Classic Lightweight)",
        "description": "Affordable classic omni model ideal for everyday chat.",
        "input_per_1m": 0.15,
        "cached_input_per_1m": 0.075,
        "output_per_1m": 0.60,
        "supports_temperature": True,
        "supports_reasoning": False,
        "default_temperature": 0.7,
        "default_max_output_tokens": 1024,
        "max_output_tokens_limit": 4096,
    },
    "gpt-4o": {
        "provider": "openai",
        "label": "GPT-4o (Classic Flagship)",
        "description": "Flagship GPT-4o omni model for rich general reasoning.",
        "input_per_1m": 2.50,
        "cached_input_per_1m": 1.25,
        "output_per_1m": 10.00,
        "supports_temperature": True,
        "supports_reasoning": False,
        "default_temperature": 0.7,
        "default_max_output_tokens": 1536,
        "max_output_tokens_limit": 4096,
    },
    "gpt-5-nano": {
        "provider": "openai",
        "label": "GPT-5 nano (Reasoning - Lowest Cost)",
        "description": "Compact reasoning model. Uses reasoning effort instead of temperature.",
        "input_per_1m": 0.05,
        "cached_input_per_1m": 0.005,
        "output_per_1m": 0.40,
        "supports_temperature": False,
        "supports_reasoning": True,
        "default_temperature": None,
        "default_max_output_tokens": 1536,
        "max_output_tokens_limit": 4096,
    },
    "gpt-5-mini": {
        "provider": "openai",
        "label": "GPT-5 mini (Reasoning - Balanced)",
        "description": "Cost-efficient reasoning model. Hidden reasoning tokens count as output tokens.",
        "input_per_1m": 0.25,
        "cached_input_per_1m": 0.025,
        "output_per_1m": 2.00,
        "supports_temperature": False,
        "supports_reasoning": True,
        "default_temperature": None,
        "default_max_output_tokens": 1536,
        "max_output_tokens_limit": 4096,
    },
    "gpt-5": {
        "provider": "openai",
        "label": "GPT-5 (Reasoning - Flagship)",
        "description": "Most capable OpenAI reasoning model here. Uses reasoning effort instead of temperature.",
        "input_per_1m": 1.25,
        "cached_input_per_1m": 0.125,
        "output_per_1m": 10.00,
        "supports_temperature": False,
        "supports_reasoning": True,
        "default_temperature": None,
        "default_max_output_tokens": 2048,
        "max_output_tokens_limit": 4096,
    },
    # --- Google Gemini Models (OpenAI-compatible endpoint) ---
    "gemini-3.1-flash-lite": {
        "provider": "gemini",
        "label": "Gemini 3.1 Flash-Lite (Lowest Cost)",
        "description": "Fast, cost-efficient lightweight Gemini model for quick chat.",
        "input_per_1m": 0.25,
        "cached_input_per_1m": 0.025,
        "output_per_1m": 1.50,
        "supports_temperature": True,
        "supports_reasoning": False,
        "default_temperature": 0.7,
        "default_max_output_tokens": 1024,
        "max_output_tokens_limit": 4096,
    },
    "gemini-3.5-flash-lite": {
        "provider": "gemini",
        "label": "Gemini 3.5 Flash-Lite (Recommended Gemini)",
        "description": "Fast, high-throughput Gemini model ideal for learning and daily chat.",
        "input_per_1m": 0.30,
        "cached_input_per_1m": 0.03,
        "output_per_1m": 2.50,
        "supports_temperature": True,
        "supports_reasoning": False,
        "default_temperature": 0.7,
        "default_max_output_tokens": 1024,
        "max_output_tokens_limit": 4096,
    },
    "gemini-3.8-flash": {
        "provider": "gemini",
        "label": "Gemini 3.8 Flash (Balanced Flagship)",
        "description": "Fast, balanced Gemini model (intro rate $0.75/$3.75 per 1M through Dec 31, 2026).",
        "input_per_1m": 0.75,
        "cached_input_per_1m": 0.075,
        "output_per_1m": 3.75,
        "supports_temperature": True,
        "supports_reasoning": True,
        "default_temperature": 0.7,
        "default_max_output_tokens": 1536,
        "max_output_tokens_limit": 4096,
    },
    "gemini-3.1-pro-preview": {
        "provider": "gemini",
        "label": "Gemini 3.1 Pro (Complex Reasoning)",
        "description": "Flagship Gemini model for complex coding, math, and analysis (≤200k tier).",
        "input_per_1m": 2.00,
        "cached_input_per_1m": 0.20,
        "output_per_1m": 12.00,
        "supports_temperature": True,
        "supports_reasoning": True,
        "default_temperature": 0.7,
        "default_max_output_tokens": 1536,
        "max_output_tokens_limit": 4096,
    },
}

DEFAULT_MODEL = os.getenv("GEMINI_MODEL") or os.getenv("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL
if DEFAULT_MODEL not in MODEL_CONFIGS:
    DEFAULT_MODEL = DEFAULT_OPENAI_MODEL

RESPONSE_FORMATS = {
    "text": "Standard Text",
    "json_object": "JSON Object (Flexible JSON)",
    "json_schema": "Structured JSON (Strict Schema)",
}

# Strict JSON schema used when response_format == "json_schema"
STRUCTURED_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "answer": {
            "type": "string",
            "description": "Complete, helpful answer to the user's request.",
        },
        "summary": {
            "type": "string",
            "description": "One-sentence summary of the answer.",
        },
        "key_points": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Up to 5 concise takeaway bullet points.",
        },
        "confidence": {
            "type": "string",
            "enum": ["low", "medium", "high"],
            "description": "Estimated confidence level in the answer.",
        },
    },
    "required": ["answer", "summary", "key_points", "confidence"],
    "additionalProperties": False,
}

SYSTEM_PRESETS: dict[str, str] = {
    "Helpful Assistant": (
        "You are a helpful, clear, and accurate AI assistant. "
        "Explain concepts simply and provide practical examples when useful."
    ),
    "Python Tutor": (
        "You are a patient senior Python engineer teaching a beginner. "
        "Break explanations into small steps, avoid unnecessary jargon, "
        "and include clean, well-commented code snippets."
    ),
    "Senior Code Reviewer": (
        "You are a senior software engineer performing a constructive code review. "
        "Highlight bugs, security issues, readability improvements, and edge cases."
    ),
    "Concise Explainer": (
        "You are a concise assistant. Answer directly in 3 to 5 sentences "
        "unless the user explicitly asks for more detail."
    ),
    "Custom": "",
}


class LLMAppError(Exception):
    """User-friendly error raised by llm.py without exposing secrets."""

    def __init__(self, message: str, hint: str | None = None, category: str = "general"):
        super().__init__(message)
        self.message = message
        self.hint = hint
        self.category = category


@dataclass
class ChatResponse:
    """Clean, structured result returned by generate_chat_response()."""

    content: str
    model: str
    response_format: str
    parsed_json: dict[str, Any] | list[Any] | None
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    reasoning_tokens: int
    total_tokens: int
    estimated_cost_usd: float
    latency_seconds: float
    status: str = "completed"


def _is_valid_key(value: str) -> bool:
    """Return True if value is non-empty and not a known placeholder string."""
    cleaned = value.strip()
    return bool(cleaned) and cleaned.lower() not in PLACEHOLDER_KEYS


def _looks_like_gemini_key(key: str) -> bool:
    """Detect Google Gemini / Auth keys by common prefix (never prints the key)."""
    return key.startswith("AIza") or key.startswith("AQ.")


def _read_env_var_with_fallback(name: str) -> str:
    """
    Read an environment variable from os.environ.
    If missing or a placeholder, refresh ONLY that variable from PROJECT_ROOT/.env
    without clobbering real OS/cloud secrets.
    """
    env_val = os.getenv(name, "").strip()
    if _is_valid_key(env_val):
        return env_val

    if ENV_PATH.exists():
        file_values = dotenv_values(ENV_PATH)
        file_val = str(file_values.get(name) or "").strip()
        if _is_valid_key(file_val):
            os.environ[name] = file_val
            return file_val

    return ""


def get_api_key_info() -> tuple[str | None, str | None, str | None]:
    """
    Detect active API provider, key value, and env variable name.

    Precedence:
    1. GEMINI_API_KEY / GOOGLE_API_KEY -> provider="gemini"
    2. OPENAI_API_KEY starting with 'AIza' or 'AQ.' -> provider="gemini"
    3. OPENAI_API_KEY -> provider="openai"

    Returns (provider, api_key, env_var_name), or (None, None, None) if missing.
    """
    for gemini_var in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        key = _read_env_var_with_fallback(gemini_var)
        if key:
            return "gemini", key, gemini_var

    openai_key = _read_env_var_with_fallback("OPENAI_API_KEY")
    if openai_key:
        provider = "gemini" if _looks_like_gemini_key(openai_key) else "openai"
        return provider, openai_key, "OPENAI_API_KEY"

    return None, None, None


def get_active_provider() -> str | None:
    """Return 'gemini', 'openai', or None if no valid key is configured."""
    provider, _, _ = get_api_key_info()
    return provider


def is_gemini_auth_key() -> bool:
    """Return True if the active Gemini key uses Google's 'AQ.' Auth Key format."""
    provider, key, _ = get_api_key_info()
    return provider == "gemini" and bool(key) and key.startswith("AQ.")


def get_models_for_provider(provider: str | None = None) -> list[str]:
    """Return model IDs supported by the given provider (or all if None)."""
    if provider is None:
        return list(MODEL_CONFIGS.keys())
    return [m for m, cfg in MODEL_CONFIGS.items() if cfg["provider"] == provider]


def get_default_model(provider: str | None = None) -> str:
    """Return the best default model for the active provider."""
    active = provider or get_active_provider() or "openai"
    if active == "gemini":
        env_model = os.getenv("GEMINI_MODEL", "").strip() or os.getenv("OPENAI_MODEL", "").strip()
        if env_model in MODEL_CONFIGS and MODEL_CONFIGS[env_model]["provider"] == "gemini":
            return env_model
        return DEFAULT_GEMINI_MODEL

    env_model = os.getenv("OPENAI_MODEL", "").strip()
    if env_model in MODEL_CONFIGS and MODEL_CONFIGS[env_model]["provider"] == "openai":
        return env_model
    return DEFAULT_OPENAI_MODEL


def get_api_key() -> str | None:
    """Return the active non-placeholder API key (Gemini or OpenAI), or None."""
    _, key, _ = get_api_key_info()
    return key


def get_api_config_status() -> str:
    """
    Return a safe, non-secret status code describing API key configuration:
    - "ok": valid non-placeholder key found
    - "missing_env_file": no OS key and PROJECT_ROOT/.env does not exist
    - "placeholder_key": API key variable is still set to a placeholder string
    - "missing_key": .env exists but no API key variable has a value
    """
    if get_api_key() is not None:
        return "ok"

    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY"):
        env_val = os.getenv(var, "").strip()
        if env_val and env_val.lower() in PLACEHOLDER_KEYS:
            return "placeholder_key"

    if not ENV_PATH.exists():
        return "missing_env_file"

    file_values = dotenv_values(ENV_PATH)
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY"):
        file_val = str(file_values.get(var) or "").strip()
        if file_val and file_val.lower() in PLACEHOLDER_KEYS:
            return "placeholder_key"

    return "missing_key"


def is_api_key_configured() -> bool:
    """Check whether a non-placeholder API key is available."""
    return get_api_key() is not None


def get_model_config(model: str) -> dict[str, Any]:
    """Return metadata and pricing for a supported model."""
    if model not in MODEL_CONFIGS:
        raise LLMAppError(
            message=f"Unsupported model selected: '{model}'.",
            hint="Choose one of the configured models from the sidebar.",
            category="validation",
        )
    return MODEL_CONFIGS[model]


def calculate_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cached_tokens: int = 0,
) -> float:
    """
    Estimate API cost in USD from token counts and per-1M-token pricing.

    Note:
    - Cached input tokens are billed at the model's discounted cached rate.
    - Uncached input tokens = max(0, input_tokens - cached_tokens).
    - Output tokens include any hidden reasoning tokens on reasoning models.
    """
    config = get_model_config(model)
    safe_input = max(0, int(input_tokens))
    safe_cached = min(safe_input, max(0, int(cached_tokens)))
    safe_output = max(0, int(output_tokens))
    uncached_input = safe_input - safe_cached

    input_cost = (uncached_input / 1_000_000) * config["input_per_1m"]
    cached_cost = (safe_cached / 1_000_000) * config["cached_input_per_1m"]
    output_cost = (safe_output / 1_000_000) * config["output_per_1m"]
    return input_cost + cached_cost + output_cost


def build_input_messages(
    system_prompt: str,
    conversation_history: list[dict[str, str]],
    response_format: str = "text",
) -> list[dict[str, str]]:
    """
    Build the Responses API `input` array using explicit roles:
    - system: sets assistant behavior and formatting instructions
    - user: messages written by the user
    - assistant: prior replies generated by the model
    """
    effective_system = (system_prompt or "").strip() or SYSTEM_PRESETS["Helpful Assistant"]

    # OpenAI requires the prompt to mention JSON when using json_object mode.
    if response_format == "json_object" and "json" not in effective_system.lower():
        effective_system += (
            "\n\nRespond ONLY with a valid JSON object. Do not include markdown fences."
        )
    elif response_format == "json_schema":
        effective_system += (
            "\n\nReturn your response following the required JSON schema precisely."
        )

    messages: list[dict[str, str]] = [{"role": "system", "content": effective_system}]

    for msg in conversation_history:
        role = msg.get("role", "").strip()
        content = msg.get("content", "")
        if role in {"user", "assistant"} and isinstance(content, str) and content.strip():
            messages.append({"role": role, "content": content})

    if len(messages) == 1:
        raise LLMAppError(
            message="Cannot send an empty conversation to the API.",
            hint="Type a message in the chat box first.",
            category="validation",
        )

    return messages


def build_request_kwargs(
    model: str,
    input_messages: list[dict[str, str]],
    temperature: float | None = 0.7,
    max_output_tokens: int = 1024,
    response_format: str = "text",
    reasoning_effort: str = "medium",
) -> dict[str, Any]:
    """
    Assemble keyword arguments for `client.responses.create(...)`.
    Only attaches `temperature` or `reasoning` when supported by the model.
    """
    config = get_model_config(model)

    if response_format not in RESPONSE_FORMATS:
        raise LLMAppError(
            message=f"Unsupported response format: '{response_format}'.",
            hint="Select Standard Text, JSON Object, or Structured JSON.",
            category="validation",
        )

    clamped_max_tokens = max(16, min(int(max_output_tokens), config["max_output_tokens_limit"]))

    kwargs: dict[str, Any] = {
        "model": model,
        "input": input_messages,
        "max_output_tokens": clamped_max_tokens,
    }

    if config["supports_temperature"] and temperature is not None:
        kwargs["temperature"] = max(0.0, min(2.0, float(temperature)))
    elif config["supports_reasoning"]:
        allowed_efforts = {"minimal", "low", "medium", "high"}
        effort = reasoning_effort if reasoning_effort in allowed_efforts else "medium"
        kwargs["reasoning"] = {"effort": effort}

    if response_format == "json_object":
        kwargs["text"] = {"format": {"type": "json_object"}}
    elif response_format == "json_schema":
        kwargs["text"] = {
            "format": {
                "type": "json_schema",
                "name": "structured_assistant_response",
                "strict": True,
                "schema": STRUCTURED_RESPONSE_SCHEMA,
            }
        }
    else:
        kwargs["text"] = {"format": {"type": "text"}}

    return kwargs


def build_chat_completions_kwargs(
    model: str,
    input_messages: list[dict[str, str]],
    temperature: float | None = 0.7,
    max_output_tokens: int = 1024,
    response_format: str = "text",
    reasoning_effort: str = "medium",
) -> dict[str, Any]:
    """
    Assemble keyword arguments for `client.chat.completions.create(...)`
    (used for Google Gemini's OpenAI-compatible endpoint).
    """
    config = get_model_config(model)

    if response_format not in RESPONSE_FORMATS:
        raise LLMAppError(
            message=f"Unsupported response format: '{response_format}'.",
            hint="Select Standard Text, JSON Object, or Structured JSON.",
            category="validation",
        )

    clamped_max_tokens = max(16, min(int(max_output_tokens), config["max_output_tokens_limit"]))

    kwargs: dict[str, Any] = {
        "model": model,
        "messages": input_messages,
        "max_tokens": clamped_max_tokens,
    }

    if config["supports_temperature"] and temperature is not None:
        kwargs["temperature"] = max(0.0, min(2.0, float(temperature)))

    if config["supports_reasoning"] and reasoning_effort in {"minimal", "low", "medium", "high"}:
        kwargs["reasoning_effort"] = reasoning_effort

    if response_format == "json_object":
        kwargs["response_format"] = {"type": "json_object"}
    elif response_format == "json_schema":
        kwargs["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "structured_assistant_response",
                "strict": True,
                "schema": STRUCTURED_RESPONSE_SCHEMA,
            },
        }

    return kwargs


def _extract_usage_tokens(usage: Any) -> tuple[int, int, int, int, int]:
    """Safely read token counts from either Responses API or Chat Completions `usage`."""
    if usage is None:
        return 0, 0, 0, 0, 0

    input_tokens = int(
        getattr(usage, "input_tokens", None)
        if getattr(usage, "input_tokens", None) is not None
        else (getattr(usage, "prompt_tokens", 0) or 0)
    )
    output_tokens = int(
        getattr(usage, "output_tokens", None)
        if getattr(usage, "output_tokens", None) is not None
        else (getattr(usage, "completion_tokens", 0) or 0)
    )
    total_tokens = int(getattr(usage, "total_tokens", input_tokens + output_tokens) or 0)

    input_details = getattr(usage, "input_tokens_details", None) or getattr(
        usage, "prompt_tokens_details", None
    )
    cached_tokens = int(getattr(input_details, "cached_tokens", 0) or 0) if input_details else 0

    output_details = getattr(usage, "output_tokens_details", None) or getattr(
        usage, "completion_tokens_details", None
    )
    reasoning_tokens = (
        int(getattr(output_details, "reasoning_tokens", 0) or 0) if output_details else 0
    )

    return input_tokens, cached_tokens, output_tokens, reasoning_tokens, total_tokens


def _parse_json_if_requested(
    raw_text: str,
    response_format: str,
    status: str,
) -> dict[str, Any] | list[Any] | None:
    """Validate and parse JSON output when JSON mode or Structured JSON is active."""
    if response_format not in {"json_object", "json_schema"}:
        return None

    try:
        parsed = json.loads(raw_text)
        if isinstance(parsed, (dict, list)):
            return parsed
        raise ValueError("Top-level JSON value must be an object or array.")
    except (json.JSONDecodeError, ValueError) as exc:
        if status == "incomplete":
            raise LLMAppError(
                message="The JSON response was cut off before it finished.",
                hint="Increase 'Max Output Tokens' in the sidebar and try again.",
                category="json_incomplete",
            ) from exc
        raise LLMAppError(
            message="The model returned invalid JSON that could not be parsed.",
            hint="Try 'Structured JSON (Strict Schema)' or clarify your prompt.",
            category="json_parse",
        ) from exc


def map_openai_exception(exc: Exception, provider: str = "openai") -> LLMAppError:
    """
    Convert OpenAI SDK exceptions into clear, beginner-friendly LLMAppError objects.
    Works for both OpenAI and Google Gemini (OpenAI-compatible endpoint).
    """
    import openai

    label = "Gemini" if provider == "gemini" else "OpenAI"

    if isinstance(exc, openai.AuthenticationError):
        extra_hint = (
            " Note: Google 'AQ.' Auth Keys sometimes require Vertex AI Express Mode "
            "(`google-genai` SDK with `enterprise=True`) instead of Google AI Studio's endpoint."
            if provider == "gemini" and is_gemini_auth_key()
            else f"Check your {label} API key in your local .env file and restart the app."
        )
        return LLMAppError(
            message=f"Authentication failed: your {label} API key was rejected (invalid, expired, or wrong endpoint).",
            hint=extra_hint.strip(),
            category="auth",
        )
    if isinstance(exc, openai.PermissionDeniedError):
        return LLMAppError(
            message=f"Permission denied: your {label} API key cannot access this model or project.",
            hint=f"Verify your {label} project permissions or choose another model.",
            category="permission",
        )
    if isinstance(exc, openai.RateLimitError):
        return LLMAppError(
            message=f"Rate limit reached or {label} API quota exceeded.",
            hint=f"Wait a moment before retrying, or check your {label} billing & usage limits.",
            category="rate_limit",
        )
    if isinstance(exc, openai.APITimeoutError):
        return LLMAppError(
            message=f"The request to {label} timed out.",
            hint="Check your internet speed, lower Max Output Tokens, and try again.",
            category="timeout",
        )
    if isinstance(exc, openai.APIConnectionError):
        return LLMAppError(
            message=f"Network error: could not connect to the {label} API.",
            hint="Check your internet connection, VPN, proxy, or firewall settings.",
            category="network",
        )
    if isinstance(exc, openai.NotFoundError):
        fallback = DEFAULT_GEMINI_MODEL if provider == "gemini" else DEFAULT_OPENAI_MODEL
        return LLMAppError(
            message=f"The requested model was not found on {label}.",
            hint=f"Switch to another model (for example, {fallback}) in the sidebar.",
            category="not_found",
        )
    if isinstance(exc, openai.BadRequestError):
        return LLMAppError(
            message=f"{label} rejected this request due to an invalid parameter or prompt.",
            hint=f"Details: {getattr(exc, 'message', str(exc))}",
            category="bad_request",
        )
    if isinstance(exc, openai.APIStatusError):
        status_code = getattr(exc, "status_code", "unknown")
        return LLMAppError(
            message=f"{label} API returned an unexpected status error (HTTP {status_code}).",
            hint="Wait briefly and retry.",
            category="api_status",
        )
    if isinstance(exc, openai.OpenAIError):
        return LLMAppError(
            message=f"An API SDK error occurred while contacting {label}.",
            hint=str(exc),
            category="openai",
        )

    return LLMAppError(
        message="An unexpected error occurred while processing your request.",
        hint=f"Error type: {type(exc).__name__}",
        category="unexpected",
    )


def _create_client(provider: str | None = None) -> tuple[Any, str]:
    """Create a configured OpenAI SDK client for either OpenAI or Gemini."""
    detected_provider, api_key, _ = get_api_key_info()
    if not api_key or not detected_provider:
        raise LLMAppError(
            message="No valid API key found in your environment.",
            hint="Add GEMINI_API_KEY (or OPENAI_API_KEY) to your local .env file and restart the app.",
            category="auth",
        )

    active_provider = provider or detected_provider

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise LLMAppError(
            message="The 'openai' Python package is not installed.",
            hint="Run: pip install -r requirements.txt",
            category="dependency",
        ) from exc

    if active_provider == "gemini":
        return (
            OpenAI(
                api_key=api_key,
                base_url=GEMINI_OPENAI_BASE_URL,
                timeout=60.0,
                max_retries=2,
            ),
            "gemini",
        )

    return OpenAI(api_key=api_key, timeout=60.0, max_retries=2), "openai"


def generate_chat_response(
    system_prompt: str,
    conversation_history: list[dict[str, str]],
    model: str | None = None,
    temperature: float | None = 0.7,
    max_output_tokens: int = 1024,
    response_format: str = "text",
    reasoning_effort: str = "medium",
    client: Any | None = None,
) -> ChatResponse:
    """
    Send the conversation to OpenAI's Responses API or Google Gemini's
    OpenAI-compatible Chat Completions endpoint, and return a ChatResponse.
    """
    selected_model = model or get_default_model()
    model_cfg = get_model_config(selected_model)
    provider = model_cfg["provider"]

    input_messages = build_input_messages(
        system_prompt=system_prompt,
        conversation_history=conversation_history,
        response_format=response_format,
    )

    api_client = client if client is not None else _create_client(provider=provider)[0]

    start_time = time.perf_counter()
    try:
        if provider == "gemini":
            req_kwargs = build_chat_completions_kwargs(
                model=selected_model,
                input_messages=input_messages,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                response_format=response_format,
                reasoning_effort=reasoning_effort,
            )
            response = api_client.chat.completions.create(**req_kwargs)
            choice = response.choices[0] if getattr(response, "choices", None) else None
            output_text = (
                (getattr(getattr(choice, "message", None), "content", "") or "").strip()
                if choice
                else ""
            )
            finish_reason = getattr(choice, "finish_reason", "stop") if choice else "stop"
            status = "incomplete" if finish_reason == "length" else "completed"
        else:
            req_kwargs = build_request_kwargs(
                model=selected_model,
                input_messages=input_messages,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                response_format=response_format,
                reasoning_effort=reasoning_effort,
            )
            response = api_client.responses.create(**req_kwargs)
            output_text = (getattr(response, "output_text", "") or "").strip()
            status = str(getattr(response, "status", "completed") or "completed")
    except LLMAppError:
        raise
    except Exception as exc:
        raise map_openai_exception(exc, provider=provider) from exc
    latency_seconds = time.perf_counter() - start_time

    if not output_text:
        raise LLMAppError(
            message="The model returned an empty response.",
            hint="Try rephrasing your message or increasing Max Output Tokens.",
            category="empty_response",
        )

    parsed_json = _parse_json_if_requested(output_text, response_format, status)

    input_tokens, cached_tokens, output_tokens, reasoning_tokens, total_tokens = (
        _extract_usage_tokens(getattr(response, "usage", None))
    )
    estimated_cost = calculate_cost(
        model=selected_model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_tokens=cached_tokens,
    )

    return ChatResponse(
        content=output_text,
        model=selected_model,
        response_format=response_format,
        parsed_json=parsed_json,
        input_tokens=input_tokens,
        cached_tokens=cached_tokens,
        output_tokens=output_tokens,
        reasoning_tokens=reasoning_tokens,
        total_tokens=total_tokens,
        estimated_cost_usd=estimated_cost,
        latency_seconds=latency_seconds,
        status=status,
    )


def test_api_connection(model: str | None = None, client: Any | None = None) -> ChatResponse:
    """Run a minimal live request to verify authentication and model access."""
    return generate_chat_response(
        system_prompt="You are a connectivity check assistant. Reply concisely.",
        conversation_history=[{"role": "user", "content": "Reply with exactly: OK"}],
        model=model or get_default_model(),
        temperature=0.0,
        max_output_tokens=64,
        response_format="text",
        reasoning_effort="minimal",
        client=client,
    )
