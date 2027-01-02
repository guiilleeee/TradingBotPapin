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
