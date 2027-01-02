"""Real Claude spend per month, for the dashboard's status panel."""

from __future__ import annotations

import json
from datetime import datetime, timezone

# USD per million tokens for the live model (claude-sonnet-5).
PRICE_IN, PRICE_OUT = 2.00, 10.00

_pending: list = []


def note(usage) -> None:
    _pending.append((usage.input_tokens, usage.output_tokens))


def flush(path: str = "claude_usage.json") -> None:
    """Add the calls noted since the last flush. Never raises: bookkeeping must not
    fail a trading cycle."""
    if not _pending:
        return
    try:
        try:
            with open(path, encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, ValueError):
            data = {}
        key = datetime.now(timezone.utc).strftime("%Y-%m")
        month = data.setdefault(key, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "usd": 0.0})
        for tokens_in, tokens_out in _pending:
            month["calls"] += 1
            month["input_tokens"] += tokens_in
            month["output_tokens"] += tokens_out
            month["usd"] = round(month["usd"] + (tokens_in * PRICE_IN + tokens_out * PRICE_OUT) / 1e6, 6)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=1)
        _pending.clear()
    except Exception as exc:  # noqa: BLE001
        print(f"claude_usage.json not updated (non-fatal): {type(exc).__name__}: {exc}")
