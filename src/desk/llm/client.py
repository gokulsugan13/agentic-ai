"""Raw LLM call implementation with retry + exponential backoff (Challenge 1).

Uses raw model-provider SDKs (openai, google-genai, anthropic) when available,
with direct HTTP fallback for OpenAI-compatible endpoints and a deterministic
mock transport for offline testing.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable

from desk.config import DEFAULT_SYSTEM_PROMPT, DeskConfig, estimate_cost_usd


class LLMError(RuntimeError):
    """Base error for unrecoverable LLM request failures."""


class RateLimitError(LLMError):
    """Raised on HTTP 429 / rate-limit responses."""


class TimeoutLLMError(LLMError):
    """Raised when an LLM request times out."""


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    estimated_cost_usd: float

    def format_footer(self) -> str:
        return (
            f"[model={self.model} | input_tokens={self.input_tokens} | "
            f"output_tokens={self.output_tokens} | latency={self.latency_ms:.0f}ms | "
            f"estimated_cost=${self.estimated_cost_usd:.6f}]"
        )


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, (RateLimitError, TimeoutLLMError, TimeoutError)):
        return True
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return any(
        token in name or token in msg
        for token in ("ratelimit", "rate_limit", "429", "timeout", "timed out", "temporarily unavailable")
    )


def _call_openai_raw(
    config: DeskConfig,
    messages: list[dict[str, str]],
    temperature: float,
) -> tuple[str, int, int]:
    if not config.api_key and config.provider != "ollama":
        raise LLMError(
            "Missing API key. Set DESK_API_KEY or OPENAI_API_KEY in your environment or .env file."
        )

    try:
        from openai import OpenAI  # type: ignore
    except ImportError:
        return _call_openai_http(config, messages, temperature)

    client_kwargs: dict = {"timeout": config.timeout_seconds, "max_retries": 0}
    if config.api_key:
        client_kwargs["api_key"] = config.api_key
    elif config.provider == "ollama":
        client_kwargs["api_key"] = "ollama"
    if config.base_url:
        client_kwargs["base_url"] = config.base_url

    client = OpenAI(**client_kwargs)
    resp = client.chat.completions.create(
        model=config.model,
        messages=messages,
        temperature=temperature,
    )
    text = resp.choices[0].message.content or ""
    usage = resp.usage
    in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
    out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
    return text, in_tok, out_tok


def _call_openai_http(
    config: DeskConfig,
    messages: list[dict[str, str]],
    temperature: float,
) -> tuple[str, int, int]:
    base = (config.base_url or "https://api.openai.com/v1").rstrip("/")
    url = f"{base}/chat/completions"
    payload = json.dumps(
        {
            "model": config.model,
            "messages": messages,
            "temperature": temperature,
        }
    ).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {config.api_key or 'ollama'}",
    }
    req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=config.timeout_seconds) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        if e.code == 429:
            raise RateLimitError(f"HTTP 429 Rate Limit from {url}: {body}") from e
        raise LLMError(f"HTTP {e.code} from {url}: {body}") from e
    except TimeoutError as e:
        raise TimeoutLLMError(f"Request timed out after {config.timeout_seconds}s") from e
    except urllib.error.URLError as e:
        if isinstance(e.reason, TimeoutError) or "timed out" in str(e.reason).lower():
            raise TimeoutLLMError(f"Request timed out: {e.reason}") from e
        raise LLMError(f"Network error calling {url}: {e.reason}") from e

    text = data["choices"][0]["message"].get("content") or ""
    usage = data.get("usage") or {}
    return text, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))


def _call_gemini_raw(
    config: DeskConfig,
    messages: list[dict[str, str]],
    temperature: float,
) -> tuple[str, int, int]:
    if not config.api_key:
        raise LLMError("Missing API key. Set DESK_API_KEY or GEMINI_API_KEY in environment or .env.")
    try:
        from google import genai  # type: ignore
        from google.genai import types  # type: ignore
    except ImportError as exc:
        raise LLMError(
            "google-genai SDK is not installed. Run `.venv/bin/pip install google-genai`."
        ) from exc

    system_parts = [m["content"] for m in messages if m["role"] == "system"]
    user_parts = [m["content"] for m in messages if m["role"] != "system"]
    client = genai.Client(api_key=config.api_key)
    resp = client.models.generate_content(
        model=config.model,
        contents="\n\n".join(user_parts),
        config=types.GenerateContentConfig(
            system_instruction="\n".join(system_parts) if system_parts else None,
            temperature=temperature,
        ),
    )
    text = resp.text or ""
    meta = getattr(resp, "usage_metadata", None)
    in_tok = int(getattr(meta, "prompt_token_count", 0) or 0)
    out_tok = int(getattr(meta, "candidates_token_count", 0) or 0)
    return text, in_tok, out_tok


def _call_anthropic_raw(
    config: DeskConfig,
    messages: list[dict[str, str]],
    temperature: float,
) -> tuple[str, int, int]:
    if not config.api_key:
        raise LLMError("Missing API key. Set DESK_API_KEY or ANTHROPIC_API_KEY in environment or .env.")
    try:
        import anthropic  # type: ignore
    except ImportError as exc:
        raise LLMError(
            "anthropic SDK is not installed. Run `.venv/bin/pip install anthropic`."
        ) from exc

    system_parts = "\n".join(m["content"] for m in messages if m["role"] == "system")
    non_system = [m for m in messages if m["role"] != "system"]
    client = anthropic.Anthropic(api_key=config.api_key, timeout=config.timeout_seconds, max_retries=0)
    resp = client.messages.create(
        model=config.model,
        max_tokens=1024,
        system=system_parts,
        messages=non_system,
        temperature=temperature,
    )
    text = "".join(getattr(block, "text", "") for block in resp.content)
    usage = resp.usage
    return text, int(getattr(usage, "input_tokens", 0) or 0), int(getattr(usage, "output_tokens", 0) or 0)


def _call_mock(
    config: DeskConfig,
    messages: list[dict[str, str]],
    temperature: float,
) -> tuple[str, int, int]:
    user_text = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    lower = user_text.lower()
    prior_user_text = " ".join(
        m["content"] for m in messages[:-1] if m["role"] in ("user", "assistant")
    )

    if "what is my name" in lower:
        import re

        match = re.search(r"my name is\s+([A-Za-z]+)", prior_user_text, re.IGNORECASE)
        if match:
            reply = f"Your name is {match.group(1)}."
        else:
            reply = "I don't know your name. I don't see it in our current conversation."
    elif "my name is" in lower:
        reply = "Nice to meet you! How can I help you with Meridian Supply Co. operations today?"
    elif "second one" in lower or "2nd one" in lower:
        # Look for list items in previous messages
        import re

        items = re.findall(r"(?:2\.|\bsecond\b[^.\n]*:)\s*([^\n]+)", prior_user_text, re.IGNORECASE)
        if not items:
            # fallback: grab lines with MS- order/SKU or numbered lines
            lines = [ln.strip() for ln in prior_user_text.splitlines() if ln.strip()]
            numbered = [ln for ln in lines if ln[:2] in ("1.", "2.", "- ")]
            if len(numbered) >= 2:
                items = [numbered[1]]
        if items:
            reply = f"Regarding the second one ({items[0]}): I can help check or process that next."
        else:
            reply = "I don't know which second item you mean — it isn't in our current conversation window."
    elif "turn 2" in lower or "secret code" in lower:
        import re

        m = re.search(r"secret code(?: is|:)?\s*([A-Za-z0-9-]+)", prior_user_text, re.IGNORECASE)
        if m:
            reply = f"From earlier in our conversation, the secret code was {m.group(1)}."
        else:
            reply = "I don't know — that earlier message is no longer in my active conversation history."
    elif "return window" in lower and "opened" in lower:
        reply = (
            "[Simulated ungrounded answer] Generally, industrial distributors offer a 30-day "
            "return window for opened items if unused, though exact Meridian terms may vary."
        )
    else:
        reply = (
            f"Desk ({config.model}, temp={temperature:.1f}) received your question: "
            f"'{user_text}'. I can help with Meridian Supply Co. operations."
        )
    in_tok = max(12, sum(len(m["content"].split()) for m in messages) * 2)
    out_tok = max(8, len(reply.split()) * 2)
    return reply, in_tok, out_tok


def _stream_openai_raw(
    config: DeskConfig,
    messages: list[dict[str, str]],
    temperature: float,
    on_token: Callable[[str], None],
) -> tuple[str, int, int]:
    if not config.api_key and config.provider != "ollama":
        raise LLMError(
            "Missing API key. Set DESK_API_KEY or OPENAI_API_KEY in your environment or .env file."
        )
    try:
        from openai import OpenAI  # type: ignore
    except ImportError:
        return _stream_openai_http(config, messages, temperature, on_token)

    client_kwargs: dict = {"timeout": config.timeout_seconds, "max_retries": 0}
    client_kwargs["api_key"] = config.api_key or "ollama"
    if config.base_url:
        client_kwargs["base_url"] = config.base_url

    client = OpenAI(**client_kwargs)
    stream = client.chat.completions.create(
        model=config.model,
        messages=messages,
        temperature=temperature,
        stream=True,
        stream_options={"include_usage": True},
    )
    chunks: list[str] = []
    in_tok = 0
    out_tok = 0
    for event in stream:
        if getattr(event, "choices", None):
            delta = getattr(event.choices[0].delta, "content", None)
            if delta:
                chunks.append(delta)
                on_token(delta)
        usage = getattr(event, "usage", None)
        if usage is not None:
            in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
            out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
    full_text = "".join(chunks)
    if in_tok == 0:
        in_tok = max(1, sum(len(m["content"].split()) for m in messages) * 2)
    if out_tok == 0:
        out_tok = max(1, len(full_text.split()) * 2)
    return full_text, in_tok, out_tok


def _stream_openai_http(
    config: DeskConfig,
    messages: list[dict[str, str]],
    temperature: float,
    on_token: Callable[[str], None],
) -> tuple[str, int, int]:
    base = (config.base_url or "https://api.openai.com/v1").rstrip("/")
    url = f"{base}/chat/completions"
    payload = json.dumps(
        {
            "model": config.model,
            "messages": messages,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {config.api_key or 'ollama'}",
    }
    req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    chunks: list[str] = []
    in_tok = 0
    out_tok = 0
    try:
        with urllib.request.urlopen(req, timeout=config.timeout_seconds) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[len("data:") :].strip()
                if data_str == "[DONE]":
                    break
                event = json.loads(data_str)
                choices = event.get("choices") or []
                if choices:
                    delta = (choices[0].get("delta") or {}).get("content")
                    if delta:
                        chunks.append(delta)
                        on_token(delta)
                usage = event.get("usage")
                if usage:
                    in_tok = int(usage.get("prompt_tokens", 0) or 0)
                    out_tok = int(usage.get("completion_tokens", 0) or 0)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        if e.code == 429:
            raise RateLimitError(f"HTTP 429 Rate Limit from {url}: {body}") from e
        raise LLMError(f"HTTP {e.code} from {url}: {body}") from e
    except TimeoutError as e:
        raise TimeoutLLMError(f"Stream timed out after {config.timeout_seconds}s") from e

    full_text = "".join(chunks)
    if in_tok == 0:
        in_tok = max(1, sum(len(m["content"].split()) for m in messages) * 2)
    if out_tok == 0:
        out_tok = max(1, len(full_text.split()) * 2)
    return full_text, in_tok, out_tok


def _stream_gemini_raw(
    config: DeskConfig,
    messages: list[dict[str, str]],
    temperature: float,
    on_token: Callable[[str], None],
) -> tuple[str, int, int]:
    if not config.api_key:
        raise LLMError("Missing API key. Set DESK_API_KEY or GEMINI_API_KEY in environment or .env.")
    try:
        from google import genai  # type: ignore
        from google.genai import types  # type: ignore
    except ImportError as exc:
        raise LLMError("google-genai SDK is not installed.") from exc

    system_parts = [m["content"] for m in messages if m["role"] == "system"]
    history_lines = [f"{m['role'].upper()}: {m['content']}" for m in messages if m["role"] != "system"]
    client = genai.Client(api_key=config.api_key)
    chunks: list[str] = []
    in_tok = 0
    out_tok = 0
    for chunk in client.models.generate_content_stream(
        model=config.model,
        contents="\n\n".join(history_lines),
        config=types.GenerateContentConfig(
            system_instruction="\n".join(system_parts) if system_parts else None,
            temperature=temperature,
        ),
    ):
        part = getattr(chunk, "text", None)
        if part:
            chunks.append(part)
            on_token(part)
        meta = getattr(chunk, "usage_metadata", None)
        if meta is not None:
            in_tok = int(getattr(meta, "prompt_token_count", 0) or 0)
            out_tok = int(getattr(meta, "candidates_token_count", 0) or 0)
    full_text = "".join(chunks)
    return full_text, in_tok, out_tok


def _stream_anthropic_raw(
    config: DeskConfig,
    messages: list[dict[str, str]],
    temperature: float,
    on_token: Callable[[str], None],
) -> tuple[str, int, int]:
    if not config.api_key:
        raise LLMError("Missing API key. Set DESK_API_KEY or ANTHROPIC_API_KEY in environment or .env.")
    try:
        import anthropic  # type: ignore
    except ImportError as exc:
        raise LLMError("anthropic SDK is not installed.") from exc

    system_parts = "\n".join(m["content"] for m in messages if m["role"] == "system")
    non_system = [m for m in messages if m["role"] != "system"]
    client = anthropic.Anthropic(api_key=config.api_key, timeout=config.timeout_seconds, max_retries=0)
    chunks: list[str] = []
    with client.messages.stream(
        model=config.model,
        max_tokens=1024,
        system=system_parts,
        messages=non_system,
        temperature=temperature,
    ) as stream:
        for text_chunk in stream.text_stream:
            chunks.append(text_chunk)
            on_token(text_chunk)
        final_msg = stream.get_final_message()
        usage = final_msg.usage
        in_tok = int(getattr(usage, "input_tokens", 0) or 0)
        out_tok = int(getattr(usage, "output_tokens", 0) or 0)
    return "".join(chunks), in_tok, out_tok


def _stream_mock(
    config: DeskConfig,
    messages: list[dict[str, str]],
    temperature: float,
    on_token: Callable[[str], None],
) -> tuple[str, int, int]:
    reply, in_tok, out_tok = _call_mock(config, messages, temperature)
    for word in reply.split(" "):
        on_token(word + " ")
    return reply, in_tok, out_tok


def _dispatch_provider(
    config: DeskConfig,
    messages: list[dict[str, str]],
    temperature: float,
) -> tuple[str, int, int]:
    if config.provider in ("openai", "openai_compat", "ollama"):
        return _call_openai_raw(config, messages, temperature)
    if config.provider == "gemini":
        return _call_gemini_raw(config, messages, temperature)
    if config.provider == "anthropic":
        return _call_anthropic_raw(config, messages, temperature)
    if config.provider == "mock":
        return _call_mock(config, messages, temperature)
    raise LLMError(f"Unsupported provider '{config.provider}'.")


def _dispatch_stream_provider(
    config: DeskConfig,
    messages: list[dict[str, str]],
    temperature: float,
    on_token: Callable[[str], None],
) -> tuple[str, int, int]:
    if config.provider in ("openai", "openai_compat", "ollama"):
        return _stream_openai_raw(config, messages, temperature, on_token)
    if config.provider == "gemini":
        return _stream_gemini_raw(config, messages, temperature, on_token)
    if config.provider == "anthropic":
        return _stream_anthropic_raw(config, messages, temperature, on_token)
    if config.provider == "mock":
        return _stream_mock(config, messages, temperature, on_token)
    raise LLMError(f"Unsupported provider '{config.provider}'.")


def call_llm_messages(
    messages: list[dict[str, str]],
    *,
    config: DeskConfig | None = None,
    temperature: float = 0.2,
    simulate_error: str | None = None,
    transport: Callable[[DeskConfig, list[dict[str, str]], float], tuple[str, int, int]] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    base_backoff_seconds: float = 0.5,
) -> LLMResponse:
    """Send a multi-turn message list with retry and exponential backoff."""
    cfg = config or DeskConfig.from_env()
    sim = (simulate_error or os.getenv("DESK_SIMULATE_ERROR") or "").strip().lower()
    runner = transport or _dispatch_provider

    last_exc: Exception | None = None
    start_total = time.perf_counter()

    for attempt in range(1, cfg.max_retries + 1):
        try:
            if sim == "429":
                raise RateLimitError("Simulated HTTP 429: rate limit exceeded")
            if sim == "timeout":
                raise TimeoutLLMError(f"Simulated timeout after {cfg.timeout_seconds}s")

            text, in_tok, out_tok = runner(cfg, messages, temperature)
            latency_ms = (time.perf_counter() - start_total) * 1000.0
            cost = estimate_cost_usd(cfg.model, in_tok, out_tok)
            return LLMResponse(
                text=text,
                model=cfg.model,
                input_tokens=in_tok,
                output_tokens=out_tok,
                latency_ms=latency_ms,
                estimated_cost_usd=cost,
            )
        except Exception as exc:
            last_exc = exc
            if not _is_retryable(exc) or attempt >= cfg.max_retries:
                break
            delay = base_backoff_seconds * (2 ** (attempt - 1))
            sleep_fn(delay)

    raise LLMError(
        f"LLM request failed after {cfg.max_retries} attempt(s) "
        f"(provider={cfg.provider}, model={cfg.model}): {last_exc}"
    ) from last_exc


def stream_llm_chat(
    messages: list[dict[str, str]],
    *,
    config: DeskConfig | None = None,
    temperature: float = 0.2,
    on_token: Callable[[str], None] = lambda tok: None,
    simulate_error: str | None = None,
    stream_transport: Callable[[DeskConfig, list[dict[str, str]], float, Callable[[str], None]], tuple[str, int, int]] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    base_backoff_seconds: float = 0.5,
) -> LLMResponse:
    """Stream a chat completion token-by-token with retry/backoff."""
    runner = stream_transport or _dispatch_stream_provider
    return call_llm_messages(
        messages,
        config=config,
        temperature=temperature,
        simulate_error=simulate_error,
        transport=lambda cfg, msgs, temp: runner(cfg, msgs, temp, on_token),
        sleep_fn=sleep_fn,
        base_backoff_seconds=base_backoff_seconds,
    )


def call_llm(
    question: str,
    *,
    config: DeskConfig | None = None,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    temperature: float = 0.2,
    simulate_error: str | None = None,
    transport: Callable[[DeskConfig, list[dict[str, str]], float], tuple[str, int, int]] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    base_backoff_seconds: float = 0.5,
) -> LLMResponse:
    """Send a single LLM request with retry and exponential backoff (max_retries attempts)."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    return call_llm_messages(
        messages,
        config=config,
        temperature=temperature,
        simulate_error=simulate_error,
        transport=transport,
        sleep_fn=sleep_fn,
        base_backoff_seconds=base_backoff_seconds,
    )


def _mock_structured_extract(
    config: DeskConfig,
    messages: list[dict[str, str]],
    temperature: float,
) -> tuple[str, int, int]:
    """Deterministic structured extractor for mock mode that mirrors real LLM strengths and pitfalls."""
    import re

    email_text = next((m["content"] for m in messages if m["role"] == "user"), "")
    lower = email_text.lower()

    customers = [
        ("apex", "Apex Industries"),
        ("bharat", "Bharat Heavy Fab"),
        ("kaveri", "Kaveri Process Systems"),
        ("deccan", "Deccan Petrochem Ltd"),
        ("vindhya", "Vindhya Engineering"),
        ("narmada", "Narmada AgroTech"),
        ("satluj", "Satluj Precision Works"),
        ("godavari", "Godavari Marine Valves"),
        ("konkan", "Konkan Chemical Corp"),
        ("malabar", "Malabar Hydro Systems"),
    ]
    customer = "Unknown Customer"
    for key, cname in customers:
        if key in lower:
            customer = cname
            break

    # Detect intents in order of appearance / domain cues
    has_complaint = any(w in lower for w in ("damaged", "cracked", "overcharged", "overdue", "unacceptable", "wrong billing"))
    has_return = any(w in lower for w in ("return", "returning", "rma"))
    has_status = any(w in lower for w in ("status", "where is", "tracking", "why is"))
    has_order = any(w in lower for w in ("place an order", "book a new", "book ", "need ", "supply ", "please ship", "create an order", "repeat order", "order for", "want to order"))

    intents_found: list[str] = []
    if "three quick things" in lower or ("where is" in lower and "return" in lower):
        intents_found = ["status", "return", "order"]
    else:
        if has_complaint:
            intents_found.append("complaint")
        if has_status:
            intents_found.append("status")
        if has_return:
            intents_found.append("return")
        if has_order:
            intents_found.append("order")
    if not intents_found:
        intents_found = ["other"]

    primary = intents_found[0]
    secondary = [i for i in intents_found[1:] if i != primary]

    # Date extraction
    date_match = re.search(r"\b(202\d-\d{2}-\d{2})\b", email_text)
    req_date = date_match.group(1) if date_match else None
    if not req_date and "by tomorrow" in lower:
        req_date = "2026-12-02"

    # Urgency
    if "halting our assembly line" in lower or "critical" in lower:
        urgency = "critical"
    elif any(w in lower for w in ("urgent", "asap", "immediately", "by tomorrow", "expedite", "shutdown")):
        urgency = "high"
    elif any(w in lower for w in ("no new order", "clarify", "update our account")):
        urgency = "low"
    else:
        urgency = "normal"

    # Line items extraction (note: demonstrates Break-It SKU fabrication when product is described in words!)
    items: list[dict] = []
    word_to_num = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "eight": 8, "ten": 10, "sixty": 60}

    # Explicit SKUs with quantities
    for m in re.finditer(r"(\d+)\s+(units|pieces|tins|sets|boxes|rolls|lengths|pairs)?\s*(?:of\s+)?(MS-[A-Z]{3}-\d{4})", email_text, re.IGNORECASE):
        qty = int(m.group(1))
        unit = (m.group(2) or "units").lower()
        sku = m.group(3).upper()
        items.append({"sku_or_description": sku, "quantity": qty, "unit": unit})

    # Word-described items (models without catalog RAG often guess fake MS-* SKUs!)
    if not items:
        phrase_patterns = [
            (r"(\d+|sixty|five|six|eight|four|ten|two|three|one)\s+(units|pieces|tins|sets|boxes|rolls|lengths|pairs)?\s*(?:of\s+)?(?:the\s+)?(2-inch brass(?: gate)? valves?|2-inch stainless ball valves?|high-temp PTFE flange gaskets?(?:\s*\(2-inch\))?|PTFE thread seal tape|stainless steel pressure gauges?(?:\s*\(0-300 PSI\))?|centrifugal chemical transfer pumps?\s*2HP|penetrating industrial solvent 5L|Bourdon pressure gauges?|SS304 hex bolts?|flange lock nuts?|PTFE ring gaskets?|chemical splash goggles|nitrile cut-resistant gloves|Class E hard hats|DIN rail contactors|thermal overload relays|NEMA 4X junction boxes|rotameter flow indicator|seamless SS316 pipe|compression unions)", re.IGNORECASE),
        ]
        for pat, flags in phrase_patterns:
            for m in re.finditer(pat, email_text, flags):
                raw_qty = m.group(1).lower()
                qty = word_to_num.get(raw_qty, int(raw_qty) if raw_qty.isdigit() else 1)
                unit = (m.group(2) or "units").lower()
                desc = m.group(3).strip()
                # Simulate model guessing a plausible-looking non-existent SKU for "2-inch brass valve"
                if "2-inch brass" in desc.lower():
                    sku_guess = "MS-BRV-0200"  # Fabricated SKU (actual catalog SKU is MS-VLV-0200)!
                else:
                    sku_guess = desc
                items.append({"sku_or_description": sku_guess, "quantity": qty, "unit": unit})

    # Confidence slightly varies between small/large mock models
    conf = 0.78 if "small" in config.model or "mini" in config.model else 0.93
    payload = {
        "customer": customer,
        "intent": primary,
        "secondary_intents": secondary,
        "line_items": items,
        "requested_date": req_date,
        "urgency": urgency,
        "confidence": conf,
    }
    text = json.dumps(payload)
    in_tok = max(30, sum(len(m["content"].split()) for m in messages) * 2)
    out_tok = max(25, len(text.split()) * 2)
    return text, in_tok, out_tok


def _call_structured_provider(
    config: DeskConfig,
    messages: list[dict[str, str]],
    schema_name: str,
    json_schema: dict,
    temperature: float,
) -> tuple[str, int, int]:
    if config.provider == "mock":
        return _mock_structured_extract(config, messages, temperature)

    if config.provider in ("openai", "openai_compat", "ollama"):
        if not config.api_key and config.provider != "ollama":
            raise LLMError("Missing API key for structured output.")
        try:
            from openai import OpenAI  # type: ignore

            kwargs: dict = {"timeout": config.timeout_seconds, "max_retries": 0, "api_key": config.api_key or "ollama"}
            if config.base_url:
                kwargs["base_url"] = config.base_url
            client = OpenAI(**kwargs)
            resp = client.chat.completions.create(
                model=config.model,
                messages=messages,
                temperature=temperature,
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": schema_name, "schema": json_schema, "strict": True},
                },
            )
            text = resp.choices[0].message.content or ""
            usage = resp.usage
            return text, int(getattr(usage, "prompt_tokens", 0) or 0), int(getattr(usage, "completion_tokens", 0) or 0)
        except ImportError:
            base = (config.base_url or "https://api.openai.com/v1").rstrip("/")
            url = f"{base}/chat/completions"
            body = json.dumps(
                {
                    "model": config.model,
                    "messages": messages,
                    "temperature": temperature,
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": schema_name, "schema": json_schema, "strict": True},
                    },
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {config.api_key or 'ollama'}"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=config.timeout_seconds) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = data["choices"][0]["message"].get("content") or ""
            usage = data.get("usage") or {}
            return text, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))

    if config.provider == "gemini":
        if not config.api_key:
            raise LLMError("Missing GEMINI_API_KEY.")
        from google import genai  # type: ignore
        from google.genai import types  # type: ignore

        system_parts = [m["content"] for m in messages if m["role"] == "system"]
        user_parts = [m["content"] for m in messages if m["role"] != "system"]
        client = genai.Client(api_key=config.api_key)
        resp = client.models.generate_content(
            model=config.model,
            contents="\n\n".join(user_parts),
            config=types.GenerateContentConfig(
                system_instruction="\n".join(system_parts) if system_parts else None,
                temperature=temperature,
                response_mime_type="application/json",
                response_schema=json_schema,
            ),
        )
        text = resp.text or ""
        meta = getattr(resp, "usage_metadata", None)
        return text, int(getattr(meta, "prompt_token_count", 0) or 0), int(getattr(meta, "candidates_token_count", 0) or 0)

    if config.provider == "anthropic":
        if not config.api_key:
            raise LLMError("Missing ANTHROPIC_API_KEY.")
        import anthropic  # type: ignore

        system_parts = "\n".join(m["content"] for m in messages if m["role"] == "system")
        non_system = [m for m in messages if m["role"] != "system"]
        client = anthropic.Anthropic(api_key=config.api_key, timeout=config.timeout_seconds, max_retries=0)
        resp = client.messages.create(
            model=config.model,
            max_tokens=1024,
            system=system_parts,
            messages=non_system,
            temperature=temperature,
            tools=[{"name": schema_name, "description": "Emit structured JSON", "input_schema": json_schema}],
            tool_choice={"type": "tool", "name": schema_name},
        )
        tool_input = {}
        for block in resp.content:
            if getattr(block, "type", None) == "tool_use":
                tool_input = block.input
                break
        usage = resp.usage
        return json.dumps(tool_input), int(getattr(usage, "input_tokens", 0) or 0), int(getattr(usage, "output_tokens", 0) or 0)

    raise LLMError(f"Unsupported provider '{config.provider}'.")


def call_llm_structured(
    messages: list[dict[str, str]],
    *,
    schema_name: str,
    json_schema: dict,
    config: DeskConfig | None = None,
    temperature: float = 0.0,
    transport: Callable[[DeskConfig, list[dict[str, str]], float], tuple[str, int, int]] | None = None,
) -> LLMResponse:
    """Call LLM in native structured-output / JSON-schema mode with retry/backoff."""
    runner = transport or (lambda cfg, msgs, temp: _call_structured_provider(cfg, msgs, schema_name, json_schema, temp))
    return call_llm_messages(
        messages,
        config=config,
        temperature=temperature,
        transport=runner,
    )
