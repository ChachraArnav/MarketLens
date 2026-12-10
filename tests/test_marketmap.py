import json

import numpy as np
import pytest

from marketlens import config, marketmap


def test_build_on_synthetic_prices(prices):
    m = marketmap.build(prices, window=60)
    assert m["tickers"] == ["AAA.TO", "BBB.TO"]
    assert m["names"]["AAA.TO"] == ["AAA.TO", "Other"]
    assert m["corr"]["AAA.TO"]["AAA.TO"] == 1.0
    # One frame per month once a full window of history exists.
    assert len(m["frames"]) >= 10
    assert set(m["frames"][-1]["p"]) == {"AAA.TO", "BBB.TO"}
    # Growth starts at $100 and ends at 100 plus the total return.
    for t in m["tickers"]:
        assert m["growth"][t][0] == pytest.approx(100, abs=0.2)
        assert m["growth"][t][-1] == pytest.approx(100 + m["stats"][t]["total"], abs=0.2)
    json.dumps(m)


def test_frame_matches_a_direct_calculation(prices):
    m = marketmap.build(prices, window=60)
    wide = prices.pivot(index="Date", columns="Ticker", values="Close").sort_index()
    last = wide.iloc[-61:]
    ret, vol = m["frames"][-1]["p"]["AAA.TO"]
    expected = (last["AAA.TO"].iloc[-1] / last["AAA.TO"].iloc[0] - 1) * 100
    assert ret == pytest.approx(expected, abs=0.06)
    assert vol == pytest.approx(last["AAA.TO"].pct_change().std() * np.sqrt(252) * 100, abs=0.06)


def test_every_configured_fund_has_a_name_and_group():
    assert set(marketmap.FUNDS) == set(config.TICKERS)
