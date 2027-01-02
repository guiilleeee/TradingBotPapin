import main
import market_context
from models import TradeSignal


class Log:
    def __init__(self, rows=()):
        self.rows = list(rows)

    def get_all_simulated_positions(self):
        return self.rows


def senyal(action):
    return TradeSignal(symbol="AAPL", action=action, confidence=0.7, position_size_pct=20,
                       stop_loss_price=90, take_profit_price=120, reasoning="x", raw_action=action)


def test_falling_market_blocks_buy(monkeypatch):
    monkeypatch.setattr(market_context, "is_falling", lambda: True)
    cfg = {"block_buys_in_falling_market": True}
    assert main._new_rules(senyal("buy"), "AAPL", cfg, Log()).action == "hold"
    assert main._new_rules(senyal("buy"), "AAPL", {}, Log()).action == "buy"
    assert main._new_rules(senyal("sell"), "AAPL", cfg, Log()).action == "sell"


def test_model_sell_ignored_only_with_a_watched_stop():
    cfg = {"model_sells": False}
    watched = Log([{"symbol": "AAPL", "stop_loss_price": 90.0}])
    assert main._new_rules(senyal("sell"), "AAPL", cfg, watched).action == "hold"
    assert main._new_rules(senyal("sell"), "AAPL", cfg, Log()).action == "sell"
    assert main._new_rules(senyal("sell"), "AAPL", {}, watched).action == "sell"


def test_unknown_market_blocks_nothing(monkeypatch):
    market_context.state.cache_clear()
    monkeypatch.setattr(market_context.data_fetcher, "fetch_ohlcv", lambda s: 1 / 0)
    assert market_context.is_falling() is False and market_context.summary() is None
    market_context.state.cache_clear()


def test_stop_moves_to_entry_only_after_the_gain(monkeypatch, tmp_path):
    import sqlite3
    import volume_watch
    db = str(tmp_path / "t.db")
    c = sqlite3.connect(db)
    c.execute("create table simulated_positions (symbol text, qty real, avg_entry_price real, stop_loss_price real)")
    c.executemany("insert into simulated_positions values (?,1,100,90)", [("UP",), ("FLAT",)])
    c.commit()
    prices = {"UP": 106.0, "FLAT": 102.0}
    monkeypatch.setattr(volume_watch.data_fetcher, "fetch_ohlcv", lambda s, **k: s)
    monkeypatch.setattr(volume_watch.data_fetcher, "latest_price", lambda s: prices[s])
    assert volume_watch.raise_stops_to_entry(db, 5) == ["UP"]
    assert dict(c.execute("select symbol,stop_loss_price from simulated_positions")) == {"UP": 100, "FLAT": 90}
    assert volume_watch.raise_stops_to_entry(db, 5) == []
    assert volume_watch.raise_stops_to_entry(db, 0) == []


def test_one_stock_is_capped_at_a_quarter():
    import yaml
    with open("config.yaml", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    assert config["max_absolute_position_pct"] == 25.0


def test_falling_market_skips_only_equities(monkeypatch):
    monkeypatch.setattr(market_context, "is_falling", lambda: True)
    cfg = {"block_buys_in_falling_market": True}
    assert main._falling_market_block("AAPL", cfg) is True
    assert main._falling_market_block("AAPL", {}) is False
