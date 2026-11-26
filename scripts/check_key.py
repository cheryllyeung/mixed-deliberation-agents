"""Print the OpenRouter key's limit, usage and limit_remaining (USD). Never prints the key.

    python scripts/check_key.py            # prints the three numbers
    python scripts/check_key.py --min 7    # also exits with status 1 if limit_remaining is under 7

The key is loaded the same way the driver loads it (scripts/run_experiment.py): .env at the repo root,
then the OPENROUTER_API_KEY environment variable.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "https://openrouter.ai/api/v1/auth/key"
FIELDS = ("limit", "usage", "limit_remaining")


def key_status() -> dict:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    req = urllib.request.Request(URL, headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.load(r).get("data") or {}
    return {k: data.get(k) for k in FIELDS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min", type=float, default=None, help="exit 1 if limit_remaining is under this many USD")
    a = ap.parse_args()
    try:
        s = key_status()
    except Exception as e:  # noqa: BLE001  (the error text of urllib does not contain the header)
        print(f"key check failed: {type(e).__name__}")
        sys.exit(3)
    for k in FIELDS:
        print(f"{k}: {s[k]}")
    if a.min is not None and s["limit_remaining"] is not None and s["limit_remaining"] < a.min:
        print(f"STOP: limit_remaining is under {a.min}")
        sys.exit(1)


if __name__ == "__main__":
    main()
