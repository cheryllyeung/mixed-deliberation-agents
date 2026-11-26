"""Model clients. One interface, two implementations: OpenRouter (real) and Fake (tests)."""
from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass, field


@dataclass
class ModelResponse:
    text: str
    reasoning_tokens: int | None
    output_tokens: int | None
    latency_ms: float
    provider: str | None = None          # upstream provider name reported by OpenRouter (e.g. "DeepInfra")
    raw: dict = field(default_factory=dict)
    failed_attempts: list = field(default_factory=list)  # [{attempt, kind, error, elapsed_ms}] before this success
    # Reasoning returned by the provider, if any. Logged only: never put into a prompt, never used in a
    # pre-registered outcome (prereg 4.5). reasoning_is_summary: True when the provider returns a summary
    # of the reasoning and not the raw trace; None when no reasoning text came back.
    reasoning_text: str | None = None
    reasoning_is_summary: bool | None = None


class ModelCallFailed(RuntimeError):
    """All attempts failed. `attempts` holds one dict per failed attempt (kind, error, elapsed_ms)."""

    def __init__(self, model: str, attempts: list[dict]):
        self.model, self.attempts = model, attempts
        super().__init__(f"{model}: failed after {len(attempts)} attempts; last: {attempts[-1]['error'] if attempts else '?'}")


class InsufficientCredits(ModelCallFailed):
    """HTTP 402 from OpenRouter: the account or key cannot pay for the call. Not retried; a run that
    meets it stops as a whole (scripts/run_experiment.py), because every later call would fail the same way."""


class ConnectionFailed(ModelCallFailed):
    """The call ended because the connection to the API could not be made (no HTTP response) on every
    connection attempt. The driver counts these across calls and stops the run when they come in a row
    (scripts/run_experiment.py), so a lost network leaves units undone and does not mark them failed."""


class FakeModel:
    """Deterministic stand-in for tests. Strategy: contribute `base`, or match others' mean."""

    def __init__(self, base: int = 10, match_others: bool = False, seed: int = 0):
        self.base, self.match_others, self.rng = base, match_others, random.Random(seed)
        self.calls: list[dict] = []

    def complete(self, system: str, user: str, *, temperature: float = 1.0,
                 reasoning_budget: int | None = None, seed: int | None = None) -> ModelResponse:
        self.calls.append({"system": system, "user": user, "reasoning_budget": reasoning_budget})
        if "conditional contribution" in user.lower() or '"conditional"' in user:
            cond = list(range(21)) if self.match_others else [self.base] * 21
            text = f'{{"unconditional": {self.base}, "conditional": {cond}}}'
        else:
            c = self.base
            if self.match_others:
                import re
                nums = [int(n) for n in re.findall(r"contributed (\d+)", user)]
                if nums:
                    c = round(sum(nums[-3:]) / len(nums[-3:]))
            text = f'{{"contribution": {c}}}'
        return ModelResponse(text=text, reasoning_tokens=0, output_tokens=len(text.split()), latency_ms=0.0,
                             provider="fake")


class OpenRouterModel:
    """Thin wrapper over the OpenAI-compatible OpenRouter API.

    reasoning_budget: None = provider default; 0 = reasoning off; N>0 = max reasoning tokens
    (Anthropic minimum is 1024); "low" | "medium" | "high" = reasoning effort level (models such as
    gpt-oss that expose effort rather than a token budget). Not every model honours it; check `raw` and log it.

    Provider pinning: open-weight slugs are pinned to one provider with fallbacks disabled, because
    OpenRouter otherwise routes between providers with different quantisations (an uncontrolled variable).
    """

    # exact slug -> ordered provider list. Pinned: Qwen3-14B -> DeepInfra fp8; gpt-oss-20b -> Darkbloom fp8
    # (prereg 3.2: DeepInfra bf16 failed the availability gate on 24 Nov 2026, so the fallback is the design).
    PINNED_PROVIDERS = {
        "qwen/qwen3-14b": ["DeepInfra"],
        "openai/gpt-oss-20b": ["Darkbloom"],
    }
    EFFORT_LEVELS = ("low", "medium", "high")

    TIMEOUT_S = 180.0  # per-request HTTP timeout; a timed-out attempt counts as one retry

    # HTTP 429 (rate limit) has its own retry budget and back-off, separate from timeouts / other errors.
    RATE_LIMIT_ATTEMPTS = 6        # attempts that may end in a 429 before the call fails
    RATE_LIMIT_BASE_S = 5.0        # wait after the 1st 429; doubles after each further one
    RATE_LIMIT_CAP_S = 120.0       # longest computed wait
    RATE_LIMIT_JITTER = 0.5        # the wait is multiplied by uniform(1, 1 + jitter), then capped
    RETRY_AFTER_MAX_S = 600.0      # a Retry-After header is honoured up to this many seconds

    # Connection errors (no HTTP response: network down, DNS, reset) have their own retry budget and a longer
    # back-off than other errors, so a short network drop is waited out. Timeouts are not counted here.
    CONNECTION_ATTEMPTS = 5        # attempts that may end in a connection error before the call fails
    CONNECTION_BASE_S = 10.0       # wait after the 1st connection error; doubles after each further one
    CONNECTION_CAP_S = 120.0       # longest wait (10, 20, 40, 80 s: about 2.5 minutes in all)

    def __init__(self, model: str, api_key: str | None = None, max_retries: int = 3, timeout_s: float | None = None,
                 providers: list[str] | None = None):
        """providers: ordered provider list for this instance only, used instead of PINNED_PROVIDERS
        (fallbacks stay off). For provider checks and named config variants; the main runs use the pin map."""
        from openai import OpenAI
        self.model = model
        self.providers = list(providers) if providers else None
        self.timeout_s = timeout_s or self.TIMEOUT_S
        # max_retries=0: the SDK must not retry silently; every attempt is ours, and every failure is logged.
        self.client = OpenAI(base_url="https://openrouter.ai/api/v1",
                             api_key=api_key or os.environ["OPENROUTER_API_KEY"],
                             timeout=self.timeout_s, max_retries=0)
        self.max_retries = max_retries

    def _extra_body(self, reasoning_budget: int | str | None) -> dict:
        """OpenRouter-specific request fields: reasoning control and provider pinning."""
        extra: dict = {}
        if isinstance(reasoning_budget, str):
            if reasoning_budget not in self.EFFORT_LEVELS:
                raise ValueError(f"unknown reasoning effort {reasoning_budget!r}; use one of {self.EFFORT_LEVELS}")
            extra["reasoning"] = {"effort": reasoning_budget}
        elif reasoning_budget is not None:
            extra["reasoning"] = {"exclude": True} if reasoning_budget == 0 else {"max_tokens": int(reasoning_budget)}
            if reasoning_budget == 0:
                extra["reasoning"]["effort"] = "none"
        order = self.providers or self.PINNED_PROVIDERS.get(self.model)
        if order:
            extra["provider"] = {"order": list(order), "allow_fallbacks": False}
        return extra

    # Slug prefixes whose provider documents that the returned reasoning is a summary of the full trace,
    # although OpenRouter labels it "reasoning.text" (Anthropic: summarised thinking on Claude 4 models).
    SUMMARISED_REASONING_PREFIXES = ("anthropic/claude-",)

    @classmethod
    def _reasoning(cls, message, model: str = "") -> tuple[str | None, bool | None]:
        """(reasoning text, is_summary) from an OpenRouter message: the "reasoning" string, else the text of
        its reasoning_details entries. (None, None) when the provider returned no readable reasoning."""
        extra = getattr(message, "model_extra", None) or {}

        def get(key):
            v = getattr(message, key, None)
            return v if v is not None else extra.get(key)
        kinds, texts = set(), []
        for d in get("reasoning_details") or []:
            d = d if isinstance(d, dict) else getattr(d, "__dict__", {})
            kinds.add(d.get("type"))
            t = d.get("text") or d.get("summary")
            if isinstance(t, str) and t:
                texts.append(t)
        text = get("reasoning")
        text = text if isinstance(text, str) and text else "\n".join(texts) or None
        if text is None:
            return None, None
        return text, "reasoning.summary" in kinds or model.startswith(cls.SUMMARISED_REASONING_PREFIXES)

    @staticmethod
    def _retry_after_s(exc) -> float | None:
        """Seconds from a Retry-After header (delta-seconds or an HTTP date), or None."""
        headers = getattr(getattr(exc, "response", None), "headers", None)
        value = headers.get("retry-after") if headers is not None else None
        if value is None:
            return None
        try:
            return max(0.0, float(value))
        except (TypeError, ValueError):
            try:
                from email.utils import parsedate_to_datetime
                return max(0.0, parsedate_to_datetime(str(value)).timestamp() - time.time())
            except Exception:  # noqa: BLE001
                return None

    def _rate_limit_wait_s(self, n_429: int, retry_after: float | None) -> float:
        """Wait before the next attempt, after the n-th 429 of this call (n from 1)."""
        if retry_after is not None:
            return min(retry_after, self.RETRY_AFTER_MAX_S)
        base = self.RATE_LIMIT_BASE_S * 2 ** (n_429 - 1)
        return min(self.RATE_LIMIT_CAP_S, base * random.uniform(1.0, 1.0 + self.RATE_LIMIT_JITTER))

    def complete(self, system: str, user: str, *, temperature: float = 1.0,
                 reasoning_budget: int | str | None = None, seed: int | None = None) -> ModelResponse:
        from openai import APIConnectionError, APITimeoutError, RateLimitError
        extra = self._extra_body(reasoning_budget)
        failed: list[dict] = []
        n_429 = n_other = n_conn = 0
        for attempt in range(self.max_retries + self.RATE_LIMIT_ATTEMPTS + self.CONNECTION_ATTEMPTS):
            t0 = time.time()
            try:
                r = self.client.chat.completions.create(
                    model=self.model, temperature=temperature, seed=seed,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                    extra_body=extra or None,
                )
                usage = r.usage.model_dump() if r.usage else {}
                details = usage.get("completion_tokens_details") or {}
                # OpenRouter adds a top-level "provider" field that the OpenAI SDK keeps in model_extra.
                provider = getattr(r, "provider", None) or (getattr(r, "model_extra", None) or {}).get("provider")
                reasoning_text, is_summary = self._reasoning(r.choices[0].message, self.model)
                return ModelResponse(
                    text=r.choices[0].message.content or "",
                    reasoning_text=reasoning_text, reasoning_is_summary=is_summary,
                    reasoning_tokens=details.get("reasoning_tokens"),
                    output_tokens=usage.get("completion_tokens"),
                    latency_ms=(time.time() - t0) * 1000,
                    provider=provider,
                    raw={"usage": usage, "model": r.model, "id": r.id, "provider": provider},
                    failed_attempts=failed,
                )
            except Exception as e:  # noqa: BLE001
                body = getattr(e, "body", None)   # provider detail behind e.g. "429 - Provider returned error"
                is_429 = isinstance(e, RateLimitError) or getattr(e, "status_code", None) == 429
                # APITimeoutError is a subclass of APIConnectionError in the SDK; a timeout keeps its own kind
                is_conn = isinstance(e, APIConnectionError) and not isinstance(e, APITimeoutError)
                rec = {"attempt": attempt,
                       "kind": "rate_limit" if is_429 else "timeout" if isinstance(e, APITimeoutError)
                       else "connection" if is_conn else "error",
                       "error": f"{type(e).__name__}: {str(e)[:500]}" + (f" | body: {str(body)[:1000]}" if body else ""),
                       "elapsed_ms": (time.time() - t0) * 1000}
                failed.append(rec)
                if getattr(e, "status_code", None) == 402:
                    rec["kind"] = "payment"          # logged as event = attempt_payment; no retry
                    raise InsufficientCredits(self.model, failed) from e
                if is_429:
                    n_429 += 1
                    rec["retry_after_s"] = self._retry_after_s(e)
                    if n_429 >= self.RATE_LIMIT_ATTEMPTS:
                        break
                    rec["backoff_s"] = self._rate_limit_wait_s(n_429, rec["retry_after_s"])
                    time.sleep(rec["backoff_s"])
                elif is_conn:
                    n_conn += 1
                    if n_conn >= self.CONNECTION_ATTEMPTS:
                        raise ConnectionFailed(self.model, failed) from e
                    rec["backoff_s"] = min(self.CONNECTION_CAP_S, self.CONNECTION_BASE_S * 2 ** (n_conn - 1))
                    time.sleep(rec["backoff_s"])
                else:
                    n_other += 1
                    if n_other >= self.max_retries:
                        break
                    time.sleep(2 ** (n_other - 1))
        raise ModelCallFailed(self.model, failed)
