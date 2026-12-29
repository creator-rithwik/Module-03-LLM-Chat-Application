"""
app.py — Streamlit UI for Module 03: AI Chat Application (OpenAI Responses API).

Run locally with:
    streamlit run app.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import streamlit as st

from llm import (
    MODEL_CONFIGS,
    RESPONSE_FORMATS,
    SYSTEM_PRESETS,
    LLMAppError,
    generate_chat_response,
    get_active_provider,
    get_api_config_status,
    get_default_model,
    get_models_for_provider,
    is_api_key_configured,
    is_gemini_auth_key,
    test_api_connection,
)

# ---------------------------------------------------------------------------
# 1. Page Configuration & Subtle Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Chat Assistant | Module 03",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 980px;
    }
    .status-pill {
        display: inline-block;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        border: 1px solid rgba(128, 128, 128, 0.3);
        margin-top: 0.2rem;
    }
    .status-ok {
        background: rgba(34, 197, 94, 0.14);
        border-color: rgba(34, 197, 94, 0.45);
    }
    .status-warn {
        background: rgba(245, 158, 11, 0.15);
        border-color: rgba(245, 158, 11, 0.5);
    }
    .meta-caption {
        font-size: 0.78rem;
        opacity: 0.78;
        margin-top: 0.35rem;
        padding: 0.25rem 0.55rem;
        border-radius: 6px;
        background: rgba(128, 128, 128, 0.08);
        display: inline-block;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# 2. Session State Initialization
# ---------------------------------------------------------------------------
def _empty_totals() -> dict[str, Any]:
    return {
        "input_tokens": 0,
        "cached_tokens": 0,
        "output_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 0,
        "cost_usd": 0.0,
        "requests": 0,
    }


def init_session_state() -> None:
    """Create persistent per-user variables across Streamlit reruns."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "totals" not in st.session_state:
        st.session_state.totals = _empty_totals()
    if "system_preset" not in st.session_state:
        st.session_state.system_preset = "Helpful Assistant"
    if "system_prompt" not in st.session_state:
        st.session_state.system_prompt = SYSTEM_PRESETS["Helpful Assistant"]
    if "selected_model" not in st.session_state:
        st.session_state.selected_model = get_default_model()
    if "last_error" not in st.session_state:
        st.session_state.last_error = None
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    if "connection_status" not in st.session_state:
        st.session_state.connection_status = None


def clear_conversation() -> None:
    """Reset chat history, token totals, and transient errors."""
    st.session_state.messages = []
    st.session_state.totals = _empty_totals()
    st.session_state.last_error = None
    st.session_state.pending_prompt = None


def handle_preset_change() -> None:
    """Update the system prompt text box when a user picks a preset."""
    chosen = st.session_state.system_preset
    if chosen != "Custom":
        st.session_state.system_prompt = SYSTEM_PRESETS[chosen]


def format_cost(cost_usd: float) -> str:
    """Display tiny per-message API costs clearly without rounding to $0.00."""
    if cost_usd == 0:
        return "$0.000000"
    if cost_usd < 0.01:
        return f"${cost_usd:.6f}"
    return f"${cost_usd:.4f}"


def build_export_payload() -> str:
    """Serialize the current chat session as downloadable JSON."""
    payload = {
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": st.session_state.selected_model,
        "system_prompt": st.session_state.system_prompt,
        "session_totals": st.session_state.totals,
        "messages": st.session_state.messages,
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


init_session_state()
api_status = get_api_config_status()
api_ready = api_status == "ok" and is_api_key_configured()
active_provider = get_active_provider()
provider_label = "Google Gemini" if active_provider == "gemini" else "OpenAI"
available_models = get_models_for_provider(active_provider) if api_ready else get_models_for_provider("openai")

# If the active provider changed (e.g., switched from OpenAI key to Gemini key),
# automatically select a compatible model for that provider.
if st.session_state.selected_model not in available_models:
    st.session_state.selected_model = get_default_model(active_provider)


# ---------------------------------------------------------------------------
# 3. Sidebar: Model Settings, System Instructions, Token Info & Actions
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Settings")

    # Model selection (automatically filtered to the active API key's provider)
    model_ids = available_models
    selected_model = st.selectbox(
        "Model",
        options=model_ids,
        format_func=lambda m: f"{m} — {MODEL_CONFIGS[m]['label'].split('(')[-1].rstrip(')')}",
        key="selected_model",
    )
    model_cfg = MODEL_CONFIGS[selected_model]
    st.caption(model_cfg["description"])
    st.caption(
        f"Pricing / 1M tokens: **${model_cfg['input_per_1m']:.2f}** in "
        f"· **${model_cfg['cached_input_per_1m']:.3f}** cached "
        f"· **${model_cfg['output_per_1m']:.2f}** out"
    )

    # Temperature vs Reasoning Effort
    temperature: float | None = None
    reasoning_effort = "medium"

    if model_cfg["supports_temperature"]:
        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=2.0,
            value=float(model_cfg["default_temperature"]),
            step=0.1,
            help=(
                "Controls randomness. Lower (0.0–0.3) = focused & factual. "
                "Higher (0.8–1.2) = more creative."
            ),
        )
        if model_cfg["supports_reasoning"]:
            reasoning_effort = st.select_slider(
                "Reasoning Effort",
                options=["minimal", "low", "medium", "high"],
                value="medium",
                help="Controls internal thinking depth on supported reasoning models.",
            )
    else:
        st.info(
            "This GPT-5 reasoning model does not use `temperature`. "
            "Use **Reasoning Effort** instead.",
            icon="🧠",
        )
        reasoning_effort = st.select_slider(
            "Reasoning Effort",
            options=["minimal", "low", "medium", "high"],
            value="medium",
            help="Higher effort improves complex reasoning but uses more output tokens.",
        )

    max_output_tokens = st.slider(
        "Max Output Tokens",
        min_value=64,
        max_value=int(model_cfg["max_output_tokens_limit"]),
        value=int(model_cfg["default_max_output_tokens"]),
        step=64,
        help=(
            "Maximum tokens the model can generate per reply. "
            "On GPT-5 models, internal reasoning tokens also count here."
        ),
    )

    # Response format (Text / JSON Object / Strict JSON Schema)
    response_format = st.selectbox(
        "Response Format",
        options=list(RESPONSE_FORMATS.keys()),
        format_func=lambda k: RESPONSE_FORMATS[k],
        help=(
            "Standard Text for normal chat, JSON Object for flexible JSON, "
            "or Structured JSON for a guaranteed schema."
        ),
    )
    if response_format == "json_schema":
        st.caption(
            "Guaranteed keys: `answer`, `summary`, `key_points`, `confidence`."
        )
    elif response_format == "json_object":
        st.caption("Model is instructed to return a valid JSON object.")

    st.divider()

    # System instructions
    st.subheader("System Instructions")
    st.selectbox(
        "Role Preset",
        options=list(SYSTEM_PRESETS.keys()),
        key="system_preset",
        on_change=handle_preset_change,
    )
    system_prompt = st.text_area(
        "Custom System Prompt",
        key="system_prompt",
        height=120,
        placeholder="e.g., You are a Python tutor. Explain step by step.",
        help="Sent with role='system' to guide how the AI behaves.",
    )

    st.divider()

    # Live session metrics
    st.subheader("Session Usage & Cost")
    totals = st.session_state.totals
    col1, col2 = st.columns(2)
    col1.metric("Total Tokens", f"{totals['total_tokens']:,}")
    col2.metric("Est. Cost", format_cost(totals["cost_usd"]))
    st.caption(
        f"Turns: **{totals['requests']}** · In: **{totals['input_tokens']:,}** "
        f"(Cached: {totals['cached_tokens']:,}) · Out: **{totals['output_tokens']:,}**"
    )

    with st.expander("How Tokens & Pricing Work"):
        st.markdown(
            """
            - **Tokens** are small chunks of text (roughly ~4 characters or ¾ of a word in English).
            - **Input tokens** include your *system prompt*, *conversation history*, and *new message*.
            - **Cached tokens** are repeated prefixes OpenAI serves at a discounted rate.
            - **Output tokens** are tokens generated by the AI (including hidden *reasoning tokens* on GPT-5 models).
            - **Estimated cost** is calculated using each model's published per-1M-token rates.
            """
        )

    st.divider()

    # Actions
    if st.button("🗑️ Clear Chat / New Conversation", use_container_width=True):
        clear_conversation()
        st.rerun()

    if st.session_state.messages:
        st.download_button(
            label="📥 Download Chat (JSON)",
            data=build_export_payload(),
            file_name=f"chat_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json",
            use_container_width=True,
        )

    if st.button("🔌 Test API Connection", use_container_width=True, disabled=not api_ready):
        with st.spinner(f"Testing connection to {selected_model}..."):
            try:
                probe = test_api_connection(model=selected_model)
                st.session_state.connection_status = (
                    "success",
                    f"Connected to `{probe.model}` in {probe.latency_seconds:.2f}s "
                    f"({probe.total_tokens} tokens, {format_cost(probe.estimated_cost_usd)}).",
                )
            except LLMAppError as err:
                detail = f" — {err.hint}" if err.hint else ""
                st.session_state.connection_status = ("error", f"{err.message}{detail}")

    if st.session_state.connection_status:
        level, msg = st.session_state.connection_status
        if level == "success":
            st.success(msg)
        else:
            st.error(msg)


# ---------------------------------------------------------------------------
# 4. Main Header & Environment Check Banner
# ---------------------------------------------------------------------------
head_left, head_right = st.columns([4, 1.9])
with head_left:
    st.title("AI Chat Assistant")
    subtitle_api = (
        "Google Gemini (OpenAI-compatible API)"
        if active_provider == "gemini"
        else "OpenAI Responses API"
    )
    st.caption(f"Module 03 · {subtitle_api} · Python · Streamlit")
with head_right:
    if api_ready:
        st.markdown(
            f'<div class="status-pill status-ok">● {provider_label} Key Loaded</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="status-pill status-warn">● API Key Missing</div>',
            unsafe_allow_html=True,
        )

if api_ready and is_gemini_auth_key():
    st.info(
        "**Gemini Auth Key (`AQ.`) detected.** The app is routing your key through "
        "Google's OpenAI-compatible Gemini endpoint. If **Test API Connection** returns an "
        "authentication error, `AQ.` keys can require Vertex AI Express Mode "
        "(`google-genai` SDK with `enterprise=True`).",
        icon="ℹ️",
    )

if not api_ready:
    if api_status == "missing_env_file":
        st.warning(
            "**Setup required:** No `.env` file or `OPENAI_API_KEY` was found.\n\n"
            "1. Copy `.env.example` to a new file named `.env` in the project root.\n"
            "2. Add your own key inside `.env` (`OPENAI_API_KEY=sk-...`) — **never** paste it in chat or commit `.env` to GitHub.\n"
            "3. Save `.env` and restart `streamlit run app.py`.",
            icon="🔐",
        )
    elif api_status == "placeholder_key":
        st.warning(
            "**Setup required:** `OPENAI_API_KEY` is still set to a placeholder value.\n\n"
            "1. Open your local `.env` file and replace the placeholder with your real key (`OPENAI_API_KEY=sk-...`).\n"
            "2. Save `.env` (no quotes or extra spaces needed) — **never** share your key in chat.\n"
            "3. Refresh or restart `streamlit run app.py`.",
            icon="🔐",
        )
    else:
        st.warning(
            "**Setup required:** `.env` was found, but `OPENAI_API_KEY` is missing or empty.\n\n"
            "1. Add `OPENAI_API_KEY=sk-...` on its own line inside your local `.env` file.\n"
            "2. Save `.env` — **never** paste your key in chat or commit `.env` to GitHub.\n"
            "3. Refresh or restart `streamlit run app.py`.",
            icon="🔐",
        )

# ---------------------------------------------------------------------------
# 5. Message Rendering Helper & Chat History Display
# ---------------------------------------------------------------------------
def render_message(msg: dict[str, Any]) -> None:
    """Display a single user or assistant chat message with optional JSON & metadata."""
    role = msg["role"]
    with st.chat_message(role):
        parsed_json = msg.get("parsed_json")
        if role == "assistant" and parsed_json is not None:
            st.json(parsed_json)
            with st.expander("View raw JSON string"):
                st.code(msg["content"], language="json")
        else:
            st.markdown(msg["content"])

        meta = msg.get("meta")
        if role == "assistant" and meta:
            reasoning_part = (
                f" (reasoning: {meta['reasoning_tokens']})"
                if meta.get("reasoning_tokens", 0) > 0
                else ""
            )
            st.markdown(
                f'<div class="meta-caption">'
                f"<b>{meta['model']}</b> · "
                f"In: {meta['input_tokens']:,} (cached: {meta['cached_tokens']:,}) · "
                f"Out: {meta['output_tokens']:,}{reasoning_part} · "
                f"Total: {meta['total_tokens']:,} tokens · "
                f"Est. cost: {format_cost(meta['estimated_cost_usd'])} · "
                f"{meta['latency_seconds']:.2f}s"
                f"</div>",
                unsafe_allow_html=True,
            )


if not st.session_state.messages:
    st.markdown("#### Start a conversation")
    st.write(
        "Customize the **model**, **temperature/reasoning effort**, **response format**, "
        "and **system instructions** in the sidebar, then ask a question below."
    )
    starter_cols = st.columns(3)
    starters = [
        "Explain what an LLM token is using a simple analogy.",
        "Write a beginner-friendly Python function that reads a JSON file.",
        "Give me 3 best practices for keeping API keys secure.",
    ]
    for idx, prompt_text in enumerate(starters):
        if starter_cols[idx].button(prompt_text, use_container_width=True, disabled=not api_ready):
            st.session_state.pending_prompt = prompt_text
            st.rerun()
else:
    for message in st.session_state.messages:
        render_message(message)

if st.session_state.last_error:
    err_info = st.session_state.last_error
    st.error(f"**{err_info['message']}**")
    if err_info.get("hint"):
        st.caption(f"💡 Hint: {err_info['hint']}")


# ---------------------------------------------------------------------------
# 6. Chat Input & OpenAI Responses API Call
# ---------------------------------------------------------------------------
typed_prompt = st.chat_input(
    "Type your message here..." if api_ready else "Configure OPENAI_API_KEY in .env to chat...",
    disabled=not api_ready,
)

active_prompt = st.session_state.pending_prompt or typed_prompt
st.session_state.pending_prompt = None

if active_prompt:
    st.session_state.last_error = None
    user_entry = {"role": "user", "content": active_prompt.strip()}
    st.session_state.messages.append(user_entry)
    render_message(user_entry)

    # Send only role + content to the LLM service layer
    history_for_api = [
        {"role": m["role"], "content": m["content"]} for m in st.session_state.messages
    ]

    with st.spinner(f"Thinking with {selected_model}..."):
        try:
            reply = generate_chat_response(
                system_prompt=system_prompt,
                conversation_history=history_for_api,
                model=selected_model,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                response_format=response_format,
                reasoning_effort=reasoning_effort,
            )
        except LLMAppError as err:
            # Remove the unanswered user turn so history stays clean on retry
            st.session_state.messages.pop()
            st.session_state.last_error = {
                "message": err.message,
                "hint": err.hint,
            }
            st.rerun()

    assistant_entry = {
        "role": "assistant",
        "content": reply.content,
        "parsed_json": reply.parsed_json,
        "meta": {
            "model": reply.model,
            "response_format": reply.response_format,
            "input_tokens": reply.input_tokens,
            "cached_tokens": reply.cached_tokens,
            "output_tokens": reply.output_tokens,
            "reasoning_tokens": reply.reasoning_tokens,
            "total_tokens": reply.total_tokens,
            "estimated_cost_usd": reply.estimated_cost_usd,
            "latency_seconds": reply.latency_seconds,
            "status": reply.status,
        },
    }
    st.session_state.messages.append(assistant_entry)

    # Update cumulative session statistics
    st.session_state.totals["input_tokens"] += reply.input_tokens
    st.session_state.totals["cached_tokens"] += reply.cached_tokens
    st.session_state.totals["output_tokens"] += reply.output_tokens
    st.session_state.totals["reasoning_tokens"] += reply.reasoning_tokens
    st.session_state.totals["total_tokens"] += reply.total_tokens
    st.session_state.totals["cost_usd"] += reply.estimated_cost_usd
    st.session_state.totals["requests"] += 1

    # Rerun so sidebar totals & message list reflect the latest turn immediately
    st.rerun()
