"""One trading cycle, end to end.

Run order matters and is deliberate:

  1. resolve the mode (live vs simulation) -- structurally, not by config accident
  2. sweep open bot-managed positions for stop/take crossings, booking realised P&L
  3. compute equity from what is left open, so a swept position is never counted
     as both realised and unrealised
  4. snapshot equity + QQQ for the benchmark
  5. choose symbols: explicit --trigger-symbols, or the funnel over the universe
     (every held symbol plus the top-N ranked candidates -- see funnel.py)
  6. per symbol: circuit breaker, data, model, risk manager, execution, log
  7. export the dashboard CSV, positions.json, benchmark.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

import benchmark
import market_context
import claude_usage
import data_fetcher
import execution
import funnel
import notifications
from secrets_redaction import sanitize
import portfolio
import position_metrics
import risk_manager
import symbol_config
from logger import BotLogger, parse_utc
from mode import ModeSettings, resolve_is_live, resolve_mode_settings
from models import EntryRules, ExistingPosition, SignalInput, TradeSignal

DEFAULT_CONFIG_PATH = "config.yaml"
DEFAULT_SYMBOLS_PATH = "symbols.yaml"
# Written only by clear_history.yml (the dashboard's "Esborrar historial" button).
DEFAULT_HISTORY_RESET_PATH = "docs/history_reset.json"


# --------------------------------------------------------------------- config


def default_symbols_path(config_path: str) -> str:
    """Where symbols.yaml lives for a given config.yaml, absent an explicit override.

    Scoped to `config_path`'s own directory rather than a bare "symbols.yaml"
    resolved against the current working directory -- a fixed cwd-relative
    default meant every test using an isolated tmp_path config was actually
    picking up the real, committed repo-root symbols.yaml in CI (whatever cwd
    happened to be pytest's), silently overriding each test's own symbol list.
    """
    directory = os.path.dirname(config_path)
    return os.path.join(directory, DEFAULT_SYMBOLS_PATH) if directory else DEFAULT_SYMBOLS_PATH


def _opt_float(value: Any) -> Optional[float]:
    return None if value is None else float(value)


def load_config(
    path: str = DEFAULT_CONFIG_PATH, symbols_path: Optional[str] = None
) -> Dict[str, Any]:
    """Load config.yaml, then let symbols.yaml (if present) override its symbol list.

    This is a one-way, single-key merge on purpose: symbols_path can only ever
    replace the `symbols` key, never anything else. The weekly screening job that
    writes symbols.yaml has no way to touch risk parameters, thresholds, or
    provider settings even if its own logic were somehow wrong -- that guarantee
    holds structurally here, not by convention in screening.py.

    The bot trades US equities only. Any crypto entry (asset_class: crypto, or a
    "-USD" symbol) found in config.yaml or symbols.yaml is dropped here, so a
    stale file can never put crypto back into the universe.

    A missing or empty symbols.yaml is not an error: config.yaml's own `symbols`
    (hand-tuned, checked into the repo) stands in for it, so the 4h cycle never
    ends up with nothing to trade because the weekly job hasn't run yet, or broke.

    The one other thing read from symbols.yaml is `pool`, the full non-financial
    S&P 500. It goes into `config["prefilter_pool"]` and only ever feeds
    funnel.prefilter's list of symbols it *may* analyse on a breakout. It has
    the same limit as `symbols`: it names symbols and can set nothing else.

    `symbols_path` defaults to `default_symbols_path(path)` -- i.e. scoped next
    to whichever config.yaml is actually in use -- rather than a fixed cwd-relative
    path, so an isolated (e.g. tmp_path-based) config can never pick up the real
    project's committed symbols.yaml just because pytest's cwd happens to be the
    repo root.
    """
    import yaml  # imported here so importing this module needs no config deps

    if symbols_path is None:
        symbols_path = default_symbols_path(path)

    with open(path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}

    if os.path.exists(symbols_path):
        with open(symbols_path, "r", encoding="utf-8") as handle:
            screened = yaml.safe_load(handle) or {}
        screened_symbols = screened.get("symbols")
        if screened_symbols:
            config["symbols"] = list(screened_symbols)
        pool = screened.get("pool")
        if isinstance(pool, list):
            config["prefilter_pool"] = [str(s).strip().upper() for s in pool if str(s).strip()]

    config["symbols"] = [
        e for e in config.get("symbols", []) or []
        if not symbol_config.is_crypto(e["symbol"] if isinstance(e, dict) else str(e), {"symbols": [e]})
    ]
    return config


def infer_asset_class(symbol: str, config: Dict[str, Any]) -> str:
    """Asset class for a symbol: "crypto" for the fixed "-USD" pairs, else "equity"."""
    return symbol_config.asset_class(symbol, config)


def get_provider(config: Dict[str, Any]) -> Tuple[str, Any]:
    """Return (name, generate_signal) for the configured provider."""
    name = str(config.get("signal_provider", "claude")).strip().lower()
    if name == "gemini":
        import signal_generator_gemini

        return name, signal_generator_gemini.generate_signal
    if name == "claude":
        import signal_generator

        return name, signal_generator.generate_signal
    raise ValueError(f"unknown signal_provider {name!r}; expected 'claude' or 'gemini'")


# ---------------------------------------------------------------------- sweep


@dataclass
class Closure:
    symbol: str
    reason: str
    price: float
    qty: float
    pnl: float
    entry_price: float
    order_id: Optional[str] = None


@dataclass
class SweepResult:
    closed_symbols: Set[str] = field(default_factory=set)
    closures: List[Closure] = field(default_factory=list)
    unrealized_pnl: float = 0.0
    # Dollar value of each position the sweep left open (at cost if unpriced).
    market_values: Dict[str, float] = field(default_factory=dict)


@dataclass
class CircuitBreakerTracker:
    """Tracks whether the circuit breaker alert has already been sent.

    "Tripping" is the transition from not-tripped to tripped, not the tripped
    state itself. `already_tripped_at_cycle_start` is computed once, before any
    symbol is processed, from the same persisted realised-P&L data every other
    circuit-breaker check already reads -- so a breaker still tripped from an
    earlier cycle *today* (UTC) correctly sends no new alert, while a breaker
    that trips for the first time mid-cycle sends exactly one.
    """

    already_tripped_at_cycle_start: bool
    alerted_this_cycle: bool = False

    def note_tripped(self, is_live: bool, today_loss_pct: float, threshold_pct: float) -> None:
        if self.already_tripped_at_cycle_start or self.alerted_this_cycle:
            return
        notifications.send_circuit_breaker_alert(is_live, today_loss_pct, threshold_pct)
        self.alerted_this_cycle = True


@dataclass
class CycleBook:
    """What this cycle holds and has left to spend, kept current as orders fill.

    `cash` None means it could not be read; buys then fall back to equity-only
    sizing and the broker's own buying-power check is the backstop.

    `exposures` (symbol -> dollar value held) feeds portfolio.check_buy. None
    means "not tracked" and skips the portfolio rules -- only callers that
    predate them (tests) leave it unset. A cycle that tried and failed to read
    the positions sets `portfolio_error` instead, and every buy is held.
    `closes` are the funnel download's daily closes, for the correlation rule.
    """

    cash: Optional[float] = None
    exposures: Optional[Dict[str, float]] = None
    portfolio_error: Optional[str] = None
    closes: Dict[str, Any] = field(default_factory=dict)
    closes_tried: Set[str] = field(default_factory=set)

    def note_fill(self, symbol: str, action: str, qty: Optional[float], price: float) -> None:
        if not qty:
            return
        amount = float(qty) * float(price)
        if self.cash is not None:
            self.cash += -amount if action == "buy" else amount
        if self.exposures is not None:
            if action == "buy":
                self.exposures[symbol] = self.exposures.get(symbol, 0.0) + amount
            else:
                self.exposures.pop(symbol, None)


# Brackets are matched by their parent's submission time, so this must cover the
# longest a bracketed position is ever held.
BRACKET_RECONCILE_LOOKBACK_DAYS = 90
# A broker exit discovered later than this is booked and logged, but not alerted
# (the first run after deploy would otherwise replay months of exits to Telegram).
BRACKET_EXIT_ALERT_WINDOW = timedelta(hours=24)


def reconcile_bracket_exits(bot_logger: BotLogger, equity: float) -> List[Closure]:
    """Book every live bracket leg the broker filled since we last looked.

    A whole-share entry's stop and target live at Alpaca, so a stop-out there
    runs none of our code. Without this the loss never reached the pnl table and
    the circuit breaker could not see the most common way a live trade loses.
    Each leg is booked once (BotLogger.record_broker_exit dedupes on its id), at
    its real fill time, so it counts toward the UTC day it actually happened.
    """
    after = (datetime.now(timezone.utc) - timedelta(days=BRACKET_RECONCILE_LOOKBACK_DAYS)).isoformat()
    try:
        fills = execution.fetch_bracket_exit_fills(after)
    except Exception as exc:  # noqa: BLE001 - the next cycle retries; nothing is lost
        print(f"  [reconcile] broker order history unavailable ({type(exc).__name__}: {exc})")
        return []

    booked: List[Closure] = []
    now = datetime.now(timezone.utc)
    for fill in fills:
        pnl = bot_logger.record_broker_exit(fill)
        if pnl is None:
            continue
        label = "Take-profit" if fill["kind"] == "take_profit" else "Stop-loss"
        reason = (
            f"{label} executat pel broker a {fill['exit_price']:.6g} "
            f"(entrada {fill['entry_price']:.6g}). Posicio tancada per l'ordre bracket."
        )
        filled_at = parse_utc(fill["filled_at"])
        bot_logger.log_auto_close_signal(
            symbol=fill["symbol"], reason=reason, price=fill["exit_price"], qty=fill["qty"],
            pnl=pnl, equity=equity, is_live=True, entry_price=fill["entry_price"],
            timestamp=filled_at.isoformat() if filled_at else None, order_id=fill["leg_id"],
        )
        if filled_at is not None and now - filled_at <= BRACKET_EXIT_ALERT_WINDOW:
            notifications.send_auto_close_alert(True, fill["symbol"], fill["qty"], fill["exit_price"])
        booked.append(Closure(symbol=fill["symbol"], reason=reason, price=fill["exit_price"],
                              qty=fill["qty"], pnl=pnl, entry_price=fill["entry_price"]))
        print(f"  [reconcile] {fill['symbol']}: bracket {fill['kind']} filled at "
              f"{fill['exit_price']:.6g}, P&L {pnl:+.2f} USD booked")
    return booked


def available_cash(bot_logger: BotLogger, is_live: bool, fallback_equity: float) -> Optional[float]:
    """Spendable cash right now. Live asks Alpaca; simulation derives it from
    the ledger: starting equity plus everything realised, minus the cost of
    what is still open."""
    if is_live:
        return execution.read_live_cash()
    open_cost = sum(
        float(r["qty"]) * float(r["avg_entry_price"])
        for r in bot_logger.get_all_simulated_positions()
        if float(r["qty"]) > 0
    )
    return fallback_equity + bot_logger.get_all_time_realized_pnl() - open_cost


TIME_EXIT_DEFAULTS: Dict[str, Any] = {"enabled": True, "max_holding_days": 10.0, "min_move_pct": 2.0}


def time_exit_settings(config: Dict[str, Any]) -> Dict[str, Any]:
    """`time_exit` merged over TIME_EXIT_DEFAULTS; a malformed value keeps its default."""
    raw = (config or {}).get("time_exit") or {}
    out = dict(TIME_EXIT_DEFAULTS)
    if not isinstance(raw, dict):
        return out
    out["enabled"] = raw.get("enabled", True) is not False
    for key in ("max_holding_days", "min_move_pct"):
        try:
            out[key] = max(float(raw.get(key, out[key])), 0.0)
        except (TypeError, ValueError):
            pass
    return out


def days_since(opened_at: Any, now: Optional[datetime] = None) -> Optional[float]:
    opened = parse_utc(opened_at) if opened_at else None
    if opened is None:
        return None
    return ((now or datetime.now(timezone.utc)) - opened).total_seconds() / 86400.0


def time_exit_reason(
    opened_at: Any, entry: float, price: float, settings: Dict[str, Any],
    now: Optional[datetime] = None,
) -> Optional[str]:
    """The closing reason if a position has been held max_holding_days and has
    moved less than min_move_pct either way; None otherwise (or if unknown).
    A position going nowhere ties up cash and a slot a better setup could use."""
    if not settings["enabled"] or entry <= 0 or settings["max_holding_days"] <= 0:
        return None
    held = days_since(opened_at, now)
    if held is None or held < settings["max_holding_days"]:
        return None
    move_pct = (price / entry - 1.0) * 100.0
    if abs(move_pct) >= settings["min_move_pct"]:
        return None
    return (
        f"Sortida per temps: {held:.1f} dies oberta i el preu {price:.6g} s'ha mogut "
        f"{move_pct:+.2f}% (menys de +/-{settings['min_move_pct']:g}%). "
        "Posicio tancada automaticament."
    )


def sweep_stale_bracketed_positions(
    bot_logger: BotLogger, config: Dict[str, Any], equity: float, skip: Set[str],
) -> SweepResult:
    """The time exit for live positions whose exits live at the broker.

    sweep_open_positions only sees the bot-managed ledger. A whole-share bracket
    entry is not in it, so this pass walks the broker's positions instead. The
    open time comes from the logged buy; a position with none (bought outside
    the bot) is never touched. execution's sell path cancels the bracket legs
    first.
    """
    result = SweepResult()
    settings = time_exit_settings(config)
    if not settings["enabled"]:
        return result
    try:
        positions = execution.fetch_all_live_positions()
    except Exception as exc:  # noqa: BLE001
        print(f"  [time-exit] live position list unavailable ({type(exc).__name__}: {exc})")
        return result
    ledger = {str(r["symbol"]) for r in bot_logger.get_all_simulated_positions()}

    for symbol, position in sorted(positions.items()):
        if symbol in skip or symbol in ledger:
            continue
        opened_at = bot_logger.get_position_opened_at(symbol)
        if opened_at is None:
            continue
        try:
            price = data_fetcher.latest_price(data_fetcher.fetch_ohlcv(symbol))
        except Exception as exc:  # noqa: BLE001
            print(f"  [time-exit] {symbol}: price unavailable ({exc})")
            continue
        reason = time_exit_reason(opened_at, position.avg_entry_price, price, settings)
        if reason is None:
            continue
        exit_signal = TradeSignal(
            symbol=symbol, action="sell", confidence=1.0, position_size_pct=0.0,
            stop_loss_price=None, take_profit_price=None, reasoning=reason,
            override_reason="automatic exit", raw_action="sell",
        )
        exec_result = execution.execute_trade(
            signal=exit_signal, current_price=price, live_equity=equity, is_live=True,
            existing_position=position,
        )
        if exec_result.status != "success":
            print(f"  [time-exit] {symbol}: exit did not fill ({exec_result.message})")
            continue
        fill = float(exec_result.fill_price or price)
        qty = float(exec_result.qty or position.qty)
        pnl = (
            float(exec_result.realized_pnl_usd) if exec_result.realized_pnl_usd is not None
            else (fill - position.avg_entry_price) * qty
        )
        bot_logger.record_pnl(symbol, pnl)
        result.closed_symbols.add(symbol)
        result.closures.append(Closure(symbol=symbol, reason=reason, price=fill, qty=qty,
                                       pnl=pnl, entry_price=position.avg_entry_price,
                                       order_id=exec_result.order_id))
        print(f"  [time-exit] {symbol}: closed at {fill:.6g}, P&L {pnl:+.2f} USD")
    return result


def sweep_open_positions(
    bot_logger: BotLogger,
    config: Dict[str, Any],
    is_live: bool,
    equity_hint: float,
) -> SweepResult:
    """Close any bot-managed position whose price has crossed its stop or target.

    One pass, before any new symbol is considered. It does two jobs at once on
    purpose: a position it closes books its P&L as realised via `record_pnl`, and
    only the positions it leaves open contribute to `unrealized_pnl`. Splitting
    these into two passes is how the same dollar ends up counted twice.

    Synthetic log rows are not written here -- the caller writes them once equity
    is known, so every row carries a real "Patrimoni total" value.
    """
    result = SweepResult()
    time_settings = time_exit_settings(config)

    for row in bot_logger.get_all_simulated_positions():
        symbol = str(row["symbol"])
        qty = float(row["qty"])
        entry = float(row["avg_entry_price"])
        stop = row["stop_loss_price"]
        take = row["take_profit_price"]

        if qty <= 0:
            bot_logger.close_simulated_position(symbol)
            continue

        try:
            price = data_fetcher.latest_price(data_fetcher.fetch_ohlcv(symbol))
        except Exception as exc:  # noqa: BLE001
            print(f"  [sweep] {symbol}: price unavailable ({exc}); leaving position open")
            result.unrealized_pnl += 0.0
            result.market_values[symbol] = entry * qty
            continue

        # Long-only, so a stop is crossed from above and a target from below.
        # If a gap crosses both in one bar, assume the worse of the two.
        hit_stop = stop is not None and price <= float(stop)
        hit_take = take is not None and price >= float(take)

        stale_reason = None
        if not (hit_stop or hit_take):
            stale_reason = time_exit_reason(row.get("opened_at"), entry, price, time_settings)
            if stale_reason is None:
                result.unrealized_pnl += (price - entry) * qty
                result.market_values[symbol] = price * qty
                continue

        if hit_stop:
            reason = (
                f"Stop-loss activat: el preu {price:.6g} ha creuat el nivell "
                f"{float(stop):.6g}. Posicio tancada automaticament."
            )
        elif hit_take:
            reason = (
                f"Take-profit assolit: el preu {price:.6g} ha superat l'objectiu "
                f"{float(take):.6g}. Posicio tancada automaticament."
            )
        else:
            reason = stale_reason

        fill = price
        if is_live:
            # Live managed exits place a real closing order. If it does not fill,
            # the position stays on the books and stays unrealised.
            exit_signal = TradeSignal(
                symbol=symbol,
                action="sell",
                confidence=1.0,
                position_size_pct=0.0,
                stop_loss_price=None,
                take_profit_price=None,
                reasoning=reason,
                override_reason="automatic exit",
                raw_action="sell",
            )
            exec_result = execution.execute_trade(
                signal=exit_signal,
                current_price=price,
                live_equity=equity_hint,
                is_live=True,
                existing_position=ExistingPosition(qty=qty, avg_entry_price=entry),
            )
            if exec_result.status != "success":
                print(f"  [sweep] {symbol}: managed exit did not fill ({exec_result.message})")
                result.unrealized_pnl += (price - entry) * qty
                result.market_values[symbol] = price * qty
                continue
            fill = float(exec_result.fill_price or price)
            qty = float(exec_result.qty or qty)
            order_id = exec_result.order_id
        else:
            order_id = None

        pnl = (fill - entry) * qty
        bot_logger.record_pnl(symbol, pnl)
        bot_logger.close_simulated_position(symbol)
        result.closed_symbols.add(symbol)
        result.closures.append(
            Closure(symbol=symbol, reason=reason, price=fill, qty=qty, pnl=pnl, entry_price=entry,
                    order_id=order_id)
        )
        print(f"  [sweep] {symbol}: closed at {fill:.6g}, P&L {pnl:+.2f} USD")

    return result


# ----------------------------------------------------------------------- cycle


def run_cycle(
    config_path: str = DEFAULT_CONFIG_PATH,
    symbols_path: Optional[str] = None,
    trigger_symbols: Optional[List[str]] = None,
    trigger_reason: str = "scheduled",
) -> int:
    # Safe default for the failure alert's mode label if resolution itself
    # fails before is_live is known -- mirrors mode.py's own philosophy
    # ("failing safe is the point"), applied here to a notification rather
    # than a trading decision. Updated below the instant the real value is
    # known, so a failure any time after that point alerts with the true mode.
    is_live = False
    try:
        config = load_config(config_path, symbols_path)
        is_live = resolve_is_live(config)
        return _run_cycle_body(config, is_live, trigger_symbols, trigger_reason)
    except Exception as exc:
        # A cycle-level failure -- distinct from a single symbol's
        # _process_symbol call raising, which is already caught in the
        # per-symbol loop below and never reaches this level.
        notifications.send_cycle_failure_alert(is_live, f"{type(exc).__name__}: {exc}")
        raise


def _run_cycle_body(
    config: Dict[str, Any],
    is_live: bool,
    trigger_symbols: Optional[List[str]] = None,
    trigger_reason: str = "scheduled",
) -> int:
    settings: ModeSettings = resolve_mode_settings(is_live, config)

    if config.get("approval_mode") is True:
        # Manual approval was removed; refuse rather than trade unapproved while
        # the config claims every order waits for a human.
        raise ValueError("approval_mode: true is no longer supported (manual approval was "
                         "removed); set approval_mode: false in config.yaml")

    bot_logger = BotLogger(config.get("db_path", "trading_bot.db"))
    provider_name, generate_signal = get_provider(config)

    fallback_equity = float(config.get("fallback_equity_usd", 1000.0))
    circuit_breaker_loss_pct = float(config.get("circuit_breaker_loss_pct", 3.0))
    # Absent keys mean "no limit" (None), not a default: see config.yaml.
    max_risk_pct = _opt_float(config.get("max_risk_pct"))
    max_absolute_position_pct = _opt_float(config.get("max_absolute_position_pct"))
    min_reward_risk_ratio = float(
        config.get("min_reward_risk_ratio", risk_manager.DEFAULT_MIN_REWARD_RISK_RATIO)
    )

    print(f"=== TradingBot cycle | mode={settings.label} | provider={provider_name}"
          f" | trigger={trigger_reason} ===")
    def _pct(v: Optional[float]) -> str:
        return "none" if v is None else f"{v:.2f}%"

    print(f"min_confidence={settings.min_confidence:.2f}  max_risk={_pct(max_risk_pct)}  "
          f"cap={_pct(max_absolute_position_pct)}  breaker=-{circuit_breaker_loss_pct:.2f}%  "
          f"min_reward_risk={min_reward_risk_ratio:.2f}")

    # --- equity + sweep ---------------------------------------------------
    if is_live:
        funding_threshold = float(config.get("funding_threshold_usd", 10.0))
        equity = _live_equity(bot_logger, fallback_equity, funding_threshold)
        sweep = sweep_open_positions(bot_logger, config, is_live, equity)
        stale = sweep_stale_bracketed_positions(bot_logger, config, equity, sweep.closed_symbols)
        sweep.closed_symbols |= stale.closed_symbols
        sweep.closures += stale.closures
        if sweep.closures:
            equity = _live_equity(bot_logger, fallback_equity, funding_threshold)
    else:
        sweep = sweep_open_positions(bot_logger, config, is_live, fallback_equity)
        # Realised P&L already includes anything the sweep just booked, and only
        # still-open positions contributed unrealised. No dollar is counted twice.
        equity = (
            fallback_equity
            + bot_logger.get_all_time_realized_pnl()
            + sweep.unrealized_pnl
        )

    equity = max(equity, 0.01)  # keep downstream gt=0 validators satisfiable

    # The breaker's state as of *before* any symbol in this cycle is processed,
    # and before this cycle books any broker-side exit -- so a stop-out found
    # just now that trips the breaker still counts as the transition and alerts.
    breaker_tracker = CircuitBreakerTracker(
        already_tripped_at_cycle_start=(
            bot_logger.get_today_realized_loss_pct(equity) <= -abs(circuit_breaker_loss_pct)
        )
    )
    if is_live:
        reconcile_bracket_exits(bot_logger, equity)

    for closure in sweep.closures:
        bot_logger.log_auto_close_signal(
            symbol=closure.symbol,
            reason=closure.reason,
            price=closure.price,
            qty=closure.qty,
            pnl=closure.pnl,
            equity=equity,
            is_live=is_live,
            entry_price=closure.entry_price,
            order_id=closure.order_id,
        )
        notifications.send_auto_close_alert(is_live, closure.symbol, closure.qty, closure.price)

    print(f"Equity: ${equity:,.2f}  (auto-closed this cycle: "
          f"{sorted(sweep.closed_symbols) or 'none'})")

    # Same instant as the equity figure above, before any trade this cycle moves it.
    try:
        benchmark.record_snapshot(bot_logger, equity, is_live)
    except Exception as exc:  # noqa: BLE001 - dashboard data never fails a cycle
        print(f"benchmark snapshot failed (non-fatal): {type(exc).__name__}: {exc}")

    # breaker_tracker (above) goes into _process_symbol so the breaker alert
    # fires exactly once, on the transition into the tripped state -- never for
    # a breaker already tripped entering this cycle, never once per symbol after.
    book = CycleBook(cash=available_cash(bot_logger, is_live, fallback_equity))
    _load_exposures(book, is_live, sweep)
    print("Cash available: " + ("unknown" if book.cash is None else f"${book.cash:,.2f}")
          + f" | open positions: {len(book.exposures or {})}"
          + (f" | portfolio unknown: {book.portfolio_error}" if book.portfolio_error else ""))

    # --- per symbol -------------------------------------------------------
    configured_symbols = config.get("symbols", []) or []

    # When --trigger-symbols is set (volume-wake), restrict to just those symbols.
    # They still go through the exact same path: sweep, circuit breaker, data,
    # model, risk_manager.validate, execute_trade. No shortcuts.
    if trigger_symbols:
        trigger_set = {s.upper() for s in trigger_symbols}
        matched = [
            entry for entry in configured_symbols
            if (entry["symbol"] if isinstance(entry, dict) else str(entry)).upper() in trigger_set
        ]
        if trigger_reason in ("manual", "wake_sell"):
            # A manual, dashboard-triggered analysis (the Cercador tab's "Executar
            # analisi ara") is allowed to target any symbol the user searched for,
            # not just one already in the configured watchlist. wake_sell only
            # ever fires for a symbol already held, which may have rotated out of
            # the universe since it was bought -- it must still be reviewable.
            # wake_buy stays scoped to the watchlist. Synthesize entries for the rest.
            matched_upper = {
                (entry["symbol"] if isinstance(entry, dict) else str(entry)).upper()
                for entry in matched
            }
            for sym in sorted(trigger_set - matched_upper):
                if symbol_config.is_crypto(sym, config):
                    print(f"  {sym}: crypto is not traded any more; ignored")
                    continue
                matched.append({"symbol": sym, "asset_class": symbol_config.asset_class(sym, config)})
        configured_symbols = matched
        if not configured_symbols:
            print(f"  No configured symbols match --trigger-symbols {trigger_symbols}")
    elif funnel.funnel_enabled(config):
        configured_symbols = _funnel_symbols(config, configured_symbols, is_live, bot_logger, book)

    # A cycle that tried to analyse symbols and logged not one signal did not work,
    # whatever the reason (model credit gone, bad key, outage). Counted here so the
    # end of the cycle can say so instead of reporting a quiet success.
    signals_before = bot_logger.count_signals()
    attempted = 0
    failed_symbols = 0
    first_error: Optional[str] = None

    for entry in configured_symbols:
        symbol = entry["symbol"] if isinstance(entry, dict) else str(entry)

        if symbol in sweep.closed_symbols:
            print(f"- {symbol}: auto-closed this cycle, not re-evaluating")
            continue

        attempted += 1
        try:
            _process_symbol(
                symbol=symbol,
                config=config,
                settings=settings,
                bot_logger=bot_logger,
                generate_signal=generate_signal,
                equity=equity,
                circuit_breaker_loss_pct=circuit_breaker_loss_pct,
                max_risk_pct=max_risk_pct,
                max_absolute_position_pct=max_absolute_position_pct,
                min_reward_risk_ratio=min_reward_risk_ratio,
                breaker_tracker=breaker_tracker,
                book=book,
                # A pre-filter promotion is tagged "prefilter" on its own row.
                trigger_reason=(entry.get("trigger_reason") if isinstance(entry, dict) else None)
                or trigger_reason,
            )
        except Exception as exc:  # noqa: BLE001 - one symbol never kills the cycle
            print(f"- {symbol}: FAILED: {type(exc).__name__}: {exc}")
            traceback.print_exc(file=sys.stdout)
            failed_symbols += 1
            if first_error is None:
                first_error = sanitize(f"{symbol}: {type(exc).__name__}: {exc}")

    claude_usage.flush()

    # --- export -----------------------------------------------------------
    csv_path = config.get("csv_path", "signals.csv")
    cleared_at = history_cleared_at(config.get("history_reset_path", DEFAULT_HISTORY_RESET_PATH))
    rows = bot_logger.export_signals_csv(csv_path, since=cleared_at)
    print(f"Exported {rows} signal rows to {csv_path}")

    # Holdings-list data for the dashboard: open positions only, never the full
    # screening universe. Soft-fail like every other dashboard-facing export here --
    # a broken return calculation or a broker hiccup must not fail the cycle itself.
    try:
        positions_path = config.get("positions_path", position_metrics.DEFAULT_POSITIONS_PATH)
        position_rows = position_metrics.compute_position_metrics(
            bot_logger, config, is_live, infer_asset_class
        )
        position_metrics.export_positions_json(position_rows, positions_path, is_live=is_live)
        print(f"Exported {len(position_rows)} open positions to {positions_path}")
    except Exception as exc:  # noqa: BLE001
        print(f"positions.json export failed (non-fatal): {type(exc).__name__}: {exc}")

    try:
        benchmark_path = config.get("benchmark_path", benchmark.DEFAULT_BENCHMARK_PATH)
        points = benchmark.export_benchmark_json(bot_logger, benchmark_path)
        print(f"Exported {points} benchmark points to {benchmark_path}")
    except Exception as exc:  # noqa: BLE001
        print(f"benchmark.json export failed (non-fatal): {type(exc).__name__}: {exc}")

    # Last, so the dashboard exports above still happen on a failed cycle.
    if attempted and bot_logger.count_signals() == signals_before:
        reason = (
            f"no signal was logged: {failed_symbols}/{attempted} symbols failed"
            f" (first error: {first_error})" if first_error
            else f"no signal was logged for {attempted} symbols analysed"
        )
        notifications.send_cycle_failure_alert(is_live, reason)
        # Final line on purpose: job_status.py records the last line of the log.
        print(f"CYCLE FAILED: {reason}")
        return 1

    return 0


def _live_equity(bot_logger: BotLogger, fallback: float, funding_threshold: float) -> float:
    """Alpaca equity (fallback only on a failed read); marks the first funding."""
    real = execution.read_live_equity()
    started = bot_logger.record_funding_if_first(real, funding_threshold)
    if started:
        print(f"Account funded: equity curve starts at {started} (${real:,.2f})")
    return fallback if real is None else real


def history_cleared_at(path: str) -> Optional[str]:
    """`cleared_at` from the dashboard's history-reset file, or None. Never raises:
    a missing or broken file just means nothing has been cleared."""
    try:
        with open(path, encoding="utf-8") as handle:
            value = json.load(handle).get("cleared_at")
    except (OSError, ValueError, AttributeError):
        return None
    return value if isinstance(value, str) and parse_utc(value) else None


def _held_symbols(is_live: bool, bot_logger: BotLogger) -> List[str]:
    """Every symbol with an open position, universe member or not.

    Live asks the broker for the full list (so a position in a symbol the weekly
    screen has since rotated out is still reviewed) and adds the bot-managed
    ledger. If the broker can't be reached, the ledger alone stands in -- this
    cycle may then skip reviewing a bracket-protected equity, which the broker's
    own stop still covers.
    """
    held = {str(r["symbol"]) for r in bot_logger.get_all_simulated_positions() if float(r["qty"]) > 0}
    if is_live:
        try:
            held |= set(execution.fetch_all_live_positions().keys())
        except Exception as exc:  # noqa: BLE001
            print(f"  [funnel] live position list unavailable ({type(exc).__name__}: {exc}); "
                  "using the bot-managed ledger only")
    return sorted(held)


def _funnel_symbols(
    config: Dict[str, Any],
    configured_symbols: List[Any],
    is_live: bool,
    bot_logger: BotLogger,
    book: Optional[CycleBook] = None,
) -> List[Dict[str, Any]]:
    """Rank the universe locally (no LLM) and keep held + top-N. See funnel.py."""
    universe = [e["symbol"] if isinstance(e, dict) else str(e) for e in configured_symbols]
    entries = {s.upper(): e for s, e in zip(universe, configured_symbols)}
    top_n = funnel.top_n_from_config(config)
    held = _held_symbols(is_live, bot_logger)

    # A new equity entry while NYSE is closed would be skipped by execution
    # anyway, so don't pay the model to propose one; crypto trades 24/7.
    equities_open = execution._is_market_open()

    def eligible(symbol: str) -> bool:
        return equities_open or symbol_config.is_crypto(symbol, config)

    # Pre-filter: pool symbols outside the universe ride along in the same
    # download. They are equities, so they only matter while NYSE is open.
    universe_upper = {s.upper() for s in universe}
    prefilter_settings = funnel.prefilter_config(config)
    pool = [
        s for s in config.get("prefilter_pool") or []
        if s.upper() not in universe_upper and not symbol_config.is_crypto(s, config)
    ] if equities_open and prefilter_settings["enabled"] else []

    # Held symbols outside the universe ride along too: the portfolio
    # correlation rule compares every candidate against every holding.
    download = universe + pool
    download += [s for s in held if s.upper() not in {d.upper() for d in download}]
    data = funnel.fetch_funnel_data(download)
    if book is not None:
        book.closes.update(getattr(data, "closes", {}) or {})
        book.closes_tried.update(s.upper() for s in download)
    result = funnel.select(universe, held, data, top_n=top_n, eligible=eligible)

    print(f"Funnel: {len(universe)} ranked locally, {len(data)} with data; "
          f"equity market {'open' if equities_open else 'closed (crypto-only candidates)'}")
    for row in result.scored[: top_n + 4]:
        if row["has_data"]:
            print(f"  {row['symbol']:<9} score {row['score']:.3f}  vol x{row['volume_ratio']:.2f}  "
                  f"move {row['last_return_pct']:+.2f}% ({row['move_z']:.1f} sigma)")
    print(f"  held (always reviewed): {result.held or 'none'}")
    print(f"  top {top_n} candidates:   {result.candidates or 'none'}")

    selected = []
    for symbol in result.selected:
        entry = entries.get(symbol.upper())
        if entry is None:
            entry = {"symbol": symbol, "asset_class": symbol_config.asset_class(symbol, config)}
        selected.append(entry)

    signalled_today = _symbols_signalled_today(bot_logger) if pool else None
    if pool and signalled_today is not None:
        already = {s.upper() for s in result.selected} | signalled_today
        promoted = funnel.prefilter(pool, data, prefilter_settings, exclude=already)
        print(f"Pre-filter: {len(pool)} pool symbols checked, "
              f"{sum(1 for s in pool if s in data)} with data; "
              f"thresholds vol x{prefilter_settings['volume_ratio']:g} and "
              f"{prefilter_settings['move_z']:g} sigma up, max {prefilter_settings['max_extra']}")
        for row in promoted:
            print(f"  promoted {row['symbol']:<9} vol x{row['volume_ratio']:.2f}  "
                  f"move {row['last_return_pct']:+.2f}% ({row['move_z']:.1f} sigma)")
            selected.append({
                "symbol": row["symbol"],
                "asset_class": symbol_config.EQUITY,
                "trigger_reason": "prefilter",
            })
        if not promoted:
            print("  no breakouts")
    return selected


DEFAULT_EARNINGS_BLACKOUT_DAYS = 2
DEFAULT_STOP_ATR_BOUNDS = (1.0, 4.0)


def _stop_atr_bounds(config: Dict[str, Any]) -> Tuple[float, float]:
    """(min, max) stop distance in ATR multiples; 0 disables a bound."""
    out = []
    for key, default in zip(("min_stop_atr_multiple", "max_stop_atr_multiple"), DEFAULT_STOP_ATR_BOUNDS):
        try:
            out.append(max(float(config.get(key, default)), 0.0))
        except (TypeError, ValueError):
            out.append(default)
    return out[0], out[1]


def _with_position_context(
    position: ExistingPosition, symbol: str, current_price: float, bot_logger: BotLogger
) -> ExistingPosition:
    """Add days held and unrealised P&L %, so the model can judge a position
    that is going nowhere rather than only one that hit a level."""
    try:
        opened_at = bot_logger.get_position_opened_at(symbol)
    except Exception:  # noqa: BLE001 - context only; never fails the symbol
        opened_at = None
    held = days_since(opened_at)
    return position.model_copy(update={
        "days_held": round(held, 2) if held is not None else None,
        "unrealized_pnl_pct": round((current_price / position.avg_entry_price - 1.0) * 100.0, 3),
    })


def _earnings_blackout_days(config: Dict[str, Any]) -> int:
    """`earnings_blackout_days` from config; a malformed value keeps the default."""
    try:
        return max(int(config.get("earnings_blackout_days", DEFAULT_EARNINGS_BLACKOUT_DAYS)), 0)
    except (TypeError, ValueError):
        return DEFAULT_EARNINGS_BLACKOUT_DAYS


def _load_exposures(book: CycleBook, is_live: bool, sweep: SweepResult) -> None:
    """What is held right now, in dollars. Live asks the broker (every position,
    bracketed or not); simulation uses the sweep's fresh prices of the ledger."""
    if not is_live:
        book.exposures = dict(sweep.market_values)
        return
    try:
        book.exposures = execution.fetch_live_exposures()
    except Exception as exc:  # noqa: BLE001 - fail closed: no new buys this cycle
        book.exposures = {}
        book.portfolio_error = f"{type(exc).__name__}: {exc}"


def _buy_impossible(
    symbol: str, days_to_earnings: Optional[int], blackout_days: int,
    book: CycleBook, config: Dict[str, Any],
) -> Optional[Tuple[str, str]]:
    """(Catalan reason, log reason) when risk_manager or portfolio would turn any
    buy of `symbol` into a hold, else None."""
    if blackout_days > 0 and days_to_earnings is not None and 0 <= days_to_earnings <= blackout_days:
        return ("Presenta resultats aviat i les normes no deixen comprar.",
                f"earnings in {days_to_earnings} day(s), inside the {blackout_days}-day blackout")
    if book.exposures is not None and not book.portfolio_error:
        limit = int(portfolio.settings_from_config(config)["max_open_positions"])
        others = [s for s in book.exposures if s.upper() != symbol.upper()]
        if limit and len(others) >= limit:
            return ("Ja hi ha el màxim d'accions obertes.",
                    f"portfolio: at the max_open_positions limit of {limit}")
    return None


def _portfolio_check(
    final: TradeSignal, book: CycleBook, equity: float, config: Dict[str, Any]
) -> TradeSignal:
    """portfolio.check_buy for a buy, fetching closes this cycle doesn't have yet
    (a wake-up or manual cycle never ran the funnel's download)."""
    if book.portfolio_error:
        return portfolio._to_hold(final, f"portfolio: open positions unknown ({book.portfolio_error})")
    settings = portfolio.settings_from_config(config)
    held = book.exposures or {}
    if settings["correlation"]["enabled"] and held:
        missing = [s for s in [final.symbol, *held]
                   if s not in book.closes and s.upper() not in book.closes_tried]
        if missing:
            data = funnel.fetch_funnel_data(missing)
            book.closes.update(getattr(data, "closes", {}) or {})
            book.closes_tried.update(s.upper() for s in missing)
    return portfolio.check_buy(final, held, equity, settings, config, book.closes)


def _symbols_signalled_today(bot_logger: BotLogger) -> Optional[Set[str]]:
    """None if the ledger can't be read. The caller then promotes nothing, because
    without it the once-per-day cap can't be enforced."""
    try:
        return bot_logger.symbols_signalled_today()
    except Exception as exc:  # noqa: BLE001 - fail closed: no promotions, cycle goes on
        print(f"  [prefilter] could not read today's signals ({type(exc).__name__}: {exc}); "
              "skipping promotions")
        return None


def _process_symbol(
    symbol: str,
    config: Dict[str, Any],
    settings: ModeSettings,
    bot_logger: BotLogger,
    generate_signal: Any,
    equity: float,
    circuit_breaker_loss_pct: float,
    max_risk_pct: Optional[float],
    max_absolute_position_pct: Optional[float],
    min_reward_risk_ratio: float,
    breaker_tracker: CircuitBreakerTracker,
    trigger_reason: str = "scheduled",
    book: Optional[CycleBook] = None,
) -> None:
    is_live = settings.is_live
    book = book or CycleBook()
    max_absolute_position_pct = symbol_config.max_position_pct(
        config, symbol, max_absolute_position_pct
    )

    df = data_fetcher.fetch_ohlcv(symbol)
    indicators = data_fetcher.compute_indicators(df)
    current_price = data_fetcher.latest_price(df)

    existing_position: Optional[ExistingPosition] = execution.fetch_existing_position(
        symbol=symbol, is_live=is_live, bot_logger=bot_logger
    )
    if existing_position is not None:
        existing_position = _with_position_context(existing_position, symbol, current_price, bot_logger)
    stop_atr_min, stop_atr_max = _stop_atr_bounds(config)

    asset_class = symbol_config.asset_class(symbol, config)
    earnings_blackout_days = _earnings_blackout_days(config)
    signal_input = SignalInput(
        symbol=symbol,
        asset_class=asset_class,
        current_price=current_price,
        account_equity_usd=equity,
        existing_position=existing_position,
        technical_indicators=indicators,
        recent_headlines=data_fetcher.fetch_headlines(symbol),
        days_to_earnings=(
            None if asset_class == symbol_config.CRYPTO
            else data_fetcher.fetch_days_to_earnings(symbol)
        ),
        entry_rules=EntryRules(
            min_reward_risk_ratio=min_reward_risk_ratio,
            earnings_blackout_days=earnings_blackout_days,
            stop_atr_min=stop_atr_min or None,
            stop_atr_max=stop_atr_max or None,
        ),
        market_context=market_context.summary() if config.get("market_context") else None,
    )

    # Recomputed per symbol so a loss taken earlier in this cycle can still trip
    # the breaker for the symbols that follow.
    today_loss_pct = bot_logger.get_today_realized_loss_pct(equity)

    breaker_tripped = today_loss_pct <= -abs(circuit_breaker_loss_pct)
    if breaker_tripped:
        # The alert itself only actually sends once -- see CircuitBreakerTracker.
        breaker_tracker.note_tripped(is_live, today_loss_pct, circuit_breaker_loss_pct)

    if breaker_tripped and existing_position is None:
        # A tripped breaker blocks new buys only. With nothing held there is no
        # sell to make either, so skip the model call -- it costs money and no
        # answer it gives could be acted on. A held symbol still goes to the
        # model: cutting a loser is exactly what a bad day may call for.
        blocked = TradeSignal(
            symbol=symbol,
            action="hold",
            confidence=0.0,
            position_size_pct=0.0,
            stop_loss_price=None,
            take_profit_price=None,
            reasoning=(
                f"Circuit breaker actiu: la perdua realitzada d'avui ({today_loss_pct:.2f}%) "
                f"supera el limit de -{abs(circuit_breaker_loss_pct):.2f}%. "
                "No s'ha consultat el model."
            ),
            override_reason=(
                f"circuit breaker tripped at {today_loss_pct:.2f}%; model call skipped"
            ),
            raw_action="hold",
        )
        bot_logger.log_signal(symbol, signal_input, None, blocked, None, is_live=is_live, trigger_reason=trigger_reason)
        print(f"- {symbol}: circuit breaker tripped ({today_loss_pct:.2f}%); skipped")
        return

    # Nothing held and a buy would be refused by the rules whatever the answer:
    # same outcome without paying for the call. A held symbol always goes to the model.
    why = None
    if existing_position is None:
        why = _buy_impossible(symbol, signal_input.days_to_earnings, earnings_blackout_days, book, config)
    if why is None and existing_position is None and _falling_market_block(symbol, config):
        why = ("El mercat va a la baixa i ara no es compra.",
               "falling market: S&P 500 below its 50-day average")
    if why:
        skipped = TradeSignal(
            symbol=symbol, action="hold", confidence=0.0, position_size_pct=0.0,
            stop_loss_price=None, take_profit_price=None,
            reasoning=f"{why[0]} No s'ha consultat el model.",
            override_reason=f"{why[1]}; model call skipped", raw_action="hold",
        )
        bot_logger.log_signal(symbol, signal_input, None, skipped, None, is_live=is_live, trigger_reason=trigger_reason)
        print(f"- {symbol}: {why[1]}; model call skipped")
        return

    raw = generate_signal(signal_input, system_prompt=settings.system_prompt)

    final = risk_manager.validate(
        raw=raw,
        current_price=current_price,
        today_realized_loss_pct=today_loss_pct,
        circuit_breaker_loss_pct=circuit_breaker_loss_pct,
        max_risk_pct=max_risk_pct,
        max_absolute_position_pct=max_absolute_position_pct,
        min_confidence=settings.min_confidence,
        min_reward_risk_ratio=min_reward_risk_ratio,
        days_to_earnings=signal_input.days_to_earnings,
        earnings_blackout_days=earnings_blackout_days,
        atr=indicators.atr_14,
        stop_atr_min=stop_atr_min,
        stop_atr_max=stop_atr_max,
        min_position_size_pct=_opt_float(config.get("min_position_size_pct")),
        full_size_position_pct=_opt_float(config.get("full_size_position_pct")),
        full_size_confidence=float(
            config.get("full_size_confidence", risk_manager.DEFAULT_FULL_SIZE_CONFIDENCE)
        ),
    )

    final = _new_rules(final, symbol, config, bot_logger)

    if final.action == "buy" and existing_position is None and book.exposures is not None:
        final = _portfolio_check(final, book, equity, config)

    exec_result = None
    if final.action != "hold":
        exec_result = execution.execute_trade(
            signal=final,
            current_price=current_price,
            live_equity=equity,
            is_live=is_live,
            existing_position=existing_position,
            cash_available=book.cash,
        )

    bot_logger.log_signal(symbol, signal_input, raw, final, exec_result, is_live=is_live, trigger_reason=trigger_reason)

    if exec_result and exec_result.status in ("success", "dry_run"):
        if exec_result.realized_pnl_usd is not None:
            # Without this call the circuit breaker never sees a loss and is inert.
            bot_logger.record_pnl(symbol, float(exec_result.realized_pnl_usd))

        _update_ledger(bot_logger, final, exec_result, current_price, is_live)
        book.note_fill(symbol, final.action, exec_result.qty,
                       float(exec_result.fill_price or current_price))

        notifications.send_trade_alert(
            is_live=is_live,
            symbol=symbol,
            action=final.action,
            qty=exec_result.qty,
            price=float(exec_result.fill_price or current_price),
        )

    print(
        f"- {symbol}: {final.raw_action} -> {final.action} "
        f"(conf {final.confidence:.2f}, size {final.position_size_pct:.2f}%)"
        + (f" | override: {final.override_reason}" if final.override_reason else "")
        + (f" | exec: {exec_result.status} - {exec_result.message}" if exec_result else "")
    )


def _falling_market_block(symbol: str, config: Dict[str, Any]) -> bool:
    return bool(config.get("block_buys_in_falling_market")
                and symbol_config.asset_class(symbol, config) != symbol_config.CRYPTO
                and market_context.is_falling())


def _new_rules(final: TradeSignal, symbol: str, config: Dict[str, Any], bot_logger: BotLogger) -> TradeSignal:
    """Two switches in config.yaml. Both can only turn an order into a hold."""
    why = None
    if final.action == "buy" and _falling_market_block(symbol, config):
        why = "falling market: S&P 500 below its 50-day average"
    elif final.action == "sell" and config.get("model_sells") is False:
        # Only where the bot itself watches a stop. A position without one keeps
        # the model's sell: it would otherwise have no way out.
        if any(str(r["symbol"]) == symbol and r["stop_loss_price"] is not None
               for r in bot_logger.get_all_simulated_positions()):
            why = "model sells are off: this position exits by its stop or target"
    if why is None:
        return final
    return final.model_copy(update={
        "action": "hold", "position_size_pct": 0.0, "stop_loss_price": None,
        "take_profit_price": None, "override_reason": why,
    })


def _update_ledger(
    bot_logger: BotLogger,
    final: TradeSignal,
    exec_result: Any,
    current_price: float,
    is_live: bool,
) -> None:
    """Keep the bot-managed ledger in step with what just happened.

    In simulation it tracks every position. In live it tracks only fills with no
    broker-side bracket, which are the ones the sweep has to exit.
    """
    if final.action == "sell":
        bot_logger.close_simulated_position(final.symbol)
        return

    if final.action != "buy":
        return

    if is_live and not execution.needs_managed_exit(exec_result):
        # A live bracket order already carries its own stop and target at the
        # broker; tracking it here would double up the exit.
        return

    bot_logger.open_simulated_position(
        symbol=final.symbol,
        qty=float(exec_result.qty or 0.0),
        avg_entry_price=float(exec_result.fill_price or current_price),
        stop_loss_price=final.stop_loss_price,
        take_profit_price=final.take_profit_price,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one TradingBot cycle.")
    parser.add_argument("--config", default=os.environ.get("BOT_CONFIG", DEFAULT_CONFIG_PATH))
    parser.add_argument("--symbols", default=os.environ.get("BOT_SYMBOLS"))
    parser.add_argument(
        "--trigger-symbols",
        default=None,
        help="Comma-separated list of symbols to restrict this cycle to (e.g. AAPL,MSFT). "
             "Used by volume_watch.py to trigger a cycle for specific symbols only.",
    )
    parser.add_argument(
        "--trigger-reason",
        default="scheduled",
        help="Why this cycle was triggered: 'scheduled' (normal 8h cron), 'wake_buy' "
             "(off-schedule, buy-side trigger), 'wake_sell' (off-schedule, sell-side "
             "trigger), or 'manual' (dashboard-triggered one-off analysis). "
             "Individual pre-filter promotions inside a scheduled cycle are "
             "logged as 'prefilter'.",
    )
    args = parser.parse_args()

    trigger_symbols = None
    if args.trigger_symbols:
        trigger_symbols = [s.strip() for s in args.trigger_symbols.split(",") if s.strip()]

    return run_cycle(
        args.config,
        args.symbols,
        trigger_symbols=trigger_symbols,
        trigger_reason=args.trigger_reason,
    )


if __name__ == "__main__":
    raise SystemExit(main())
