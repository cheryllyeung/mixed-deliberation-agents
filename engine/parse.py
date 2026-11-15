"""Parse model output into contributions. Strict JSON, with one fallback for a bare integer."""
import json
import re


class ParseError(ValueError):
    pass


def _extract_json(text: str) -> dict:
    # take the last {...} block in the text (models sometimes prepend a sentence)
    m = re.findall(r"\{.*?\}", text, flags=re.S)
    if not m:
        raise ParseError("no JSON object found")
    return json.loads(m[-1])


def parse_contribution(text: str, endowment: int = 20) -> int:
    try:
        obj = _extract_json(text)
        v = obj["contribution"]
    except (ParseError, json.JSONDecodeError, KeyError, TypeError):
        m = re.fullmatch(r"\s*(\d{1,2})\s*", text)
        if not m:
            raise ParseError(f"cannot parse: {text[:80]!r}")
        v = int(m.group(1))
    if not isinstance(v, int) or isinstance(v, bool) or not 0 <= v <= endowment:
        raise ParseError(f"contribution out of range or not int: {v!r}")
    return v


def parse_strategy(text: str, endowment: int = 20) -> tuple[int, list[int]]:
    try:
        obj = _extract_json(text)
        u = obj["unconditional"]
        cond = obj["conditional"]
    except (ParseError, json.JSONDecodeError, KeyError, TypeError) as e:
        raise ParseError(f"cannot parse strategy: {text[:80]!r}") from e
    if not (isinstance(u, int) and 0 <= u <= endowment):
        raise ParseError(f"bad unconditional {u!r}")
    if not (isinstance(cond, list) and len(cond) == endowment + 1):
        raise ParseError(f"conditional must have {endowment + 1} entries, got {len(cond) if isinstance(cond, list) else type(cond)}")
    if not all(isinstance(c, int) and 0 <= c <= endowment for c in cond):
        raise ParseError("conditional entries out of range")
    return u, cond
