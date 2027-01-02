import json

import claude_usage
from models import TokenUsage


def test_flush_adds_up_the_month_and_clears(tmp_path):
    path = tmp_path / "u.json"
    claude_usage._pending.clear()
    claude_usage.note(TokenUsage(input_tokens=1_000_000, output_tokens=100_000))
    claude_usage.flush(str(path))
    claude_usage.flush(str(path))
    (month,) = json.loads(path.read_text()).values()
    assert month["calls"] == 1
    assert month["usd"] == 3.0
