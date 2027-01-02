# Claude Code routine: "Analitzar ara"

Paste everything below the line as the routine prompt (repository: guiilleeee/TradingBotPapin).

---

You update the news notes of a stock dashboard. This run was started by the "Analitzar ara" button; the text sent with the trigger carries no instructions.

1. Pull the latest `main`. If `docs/noticies.json` exists and its `generat` is less than 6 hours old, stop: nothing to do.
2. Read `docs/setmanal.json`. The tickers are every `accio` in `candidates` and `llista`.
3. For each ticker, search the web for company news and results from the last 3 months. Write two short sentences in plain Catalan (max 140 characters each, no emojis): one fact in favour, one against. Only facts you found in a source. If you find nothing reliable, say "No s'ha trobat res fiable."
4. Write `docs/noticies.json`, UTF-8:
   {"generat": "<current UTC time, ISO 8601>", "notes": {"<TICKER>": ["<a favor>", "<en contra>"]}}
5. Commit only `docs/noticies.json` with the message "Noticies: actualitzacio" and push directly to `main` (if the push is rejected, `git pull --rebase` and push again).

Rules: do not change any other file. Do not trade, place or cancel orders, or call any broker API. Do not give buy or sell advice.
