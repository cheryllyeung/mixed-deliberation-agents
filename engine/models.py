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


class ModelCallFailed(RuntimeError):
    """All attempts failed. `attempts` holds one dict per failed attempt (kind, error, elapsed_ms)."""

    def __init__(self, model: str, attempts: list[dict]):
        self.model, self.attempts = model, attempts
        super().__init__(f"{model}: failed after {len(attempts)} attempts; last: {attempts[-1]['error'] if attempts else '?'}")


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

    # exact slug -> ordered provider list. Pinned: Qwen3-14B -> DeepInfra fp8; gpt-oss-20b -> DeepInfra bf16.
    PINNED_PROVIDERS = {
        "qwen/qwen3-14b": ["DeepInfra"],
        "openai/gpt-oss-20b": ["DeepInfra"],
    }
    EFFORT_LEVELS = ("low", "medium", "high")

    TIMEOUT_S = 180.0  # per-request HTTP timeout; a timed-out attempt counts as one retry

    def __init__(self, model: str, api_key: str | None = None, max_retries: int = 3, timeout_s: float | None = None):
        from openai import OpenAI
        self.model = model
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
        order = self.PINNED_PROVIDERS.get(self.model)
        if order:
            extra["provider"] = {"order": list(order), "allow_fallbacks": False}
        return extra

    def complete(self, system: str, user: str, *, temperature: float = 1.0,
                 reasoning_budget: int | str | None = None, seed: int | None = None) -> ModelResponse:
        from openai import APITimeoutError
        extra = self._extra_body(reasoning_budget)
        failed: list[dict] = []
        for attempt in range(self.max_retries):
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
                return ModelResponse(
                    text=r.choices[0].message.content or "",
                    reasoning_tokens=details.get("reasoning_tokens"),
                    output_tokens=usage.get("completion_tokens"),
                    latency_ms=(time.time() - t0) * 1000,
                    provider=provider,
                    raw={"usage": usage, "model": r.model, "id": r.id, "provider": provider},
                    failed_attempts=failed,
                )
            except Exception as e:  # noqa: BLE001
                body = getattr(e, "body", None)   # provider detail behind e.g. "429 - Provider returned error"
                failed.append({"attempt": attempt, "kind": "timeout" if isinstance(e, APITimeoutError) else "error",
                               "error": f"{type(e).__name__}: {str(e)[:500]}" + (f" | body: {str(body)[:1000]}" if body else ""),
                               "elapsed_ms": (time.time() - t0) * 1000})
                if attempt < self.max_retries - 1:
                    time.sleep(2 ** attempt)
        raise ModelCallFailed(self.model, failed)
