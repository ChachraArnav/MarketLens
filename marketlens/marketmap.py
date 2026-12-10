"""Data for the 3D market map on the Overview page.

Every number comes from the saved daily prices: whole-period statistics per
ETF, the correlation of daily returns, a growth-of-$100 line, and one frame
per month of trailing one-year return and volatility for the replay.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .analytics import TRADING_DAYS, price_table

# Plain-language name and asset group for each fund, used for labels and colour.
FUNDS: dict[str, tuple[str, str]] = {
    "VFV.TO": ("S&P 500", "US equity"),
    "ZNQ.TO": ("Nasdaq 100", "US equity"),
    "XIC.TO": ("TSX composite", "Canadian equity"),
    "XEQT.TO": ("All-equity portfolio", "Global equity"),
    "XEF.TO": ("Developed markets ex-North America", "Global equity"),
    "XEC.TO": ("Emerging markets", "Global equity"),
    "XFN.TO": ("Canadian financials", "Sector"),
    "XEG.TO": ("Canadian energy", "Sector"),
    "XIT.TO": ("Canadian tech", "Sector"),
    "XRE.TO": ("Canadian REITs", "Sector"),
    "XGD.TO": ("Gold miners", "Gold"),
    "CGL.TO": ("Gold bullion", "Gold"),
    "XBB.TO": ("Canadian bonds", "Bonds"),
}


def build(prices: pd.DataFrame, window: int = TRADING_DAYS) -> dict:
    """Everything the map draws, as plain JSON-ready values."""
    tickers = sorted(prices["Ticker"].unique())
    wide = price_table(prices, tickers)
    returns = wide.pct_change().dropna()
    years = (wide.index[-1] - wide.index[0]).days / 365.25

    stats = {}
    for t in tickers:
        close = wide[t]
        stats[t] = {
            "cagr": round(((close.iloc[-1] / close.iloc[0]) ** (1 / years) - 1) * 100, 1),
            "vol": round(float(returns[t].std() * np.sqrt(TRADING_DAYS) * 100), 1),
            "dd": round(float((close / close.cummax() - 1).min() * 100), 1),
            "total": round(float((close.iloc[-1] / close.iloc[0] - 1) * 100), 1),
        }

    corr = returns.corr()
    frames = []
    for month_end in wide.resample("ME").last().index:
        upto = wide.loc[:month_end]
        if len(upto) <= window:
            continue
        span = upto.iloc[-(window + 1):]
        daily = span.pct_change().dropna()
        frames.append({
            "d": upto.index[-1].strftime("%Y-%m"),
            "p": {
                t: [
                    round(float((span[t].iloc[-1] / span[t].iloc[0] - 1) * 100), 1),
                    round(float(daily[t].std() * np.sqrt(TRADING_DAYS) * 100), 1),
                ]
                for t in tickers
            },
        })

    indexed = wide / wide.iloc[0] * 100
    growth = pd.concat([indexed.iloc[:1], indexed.resample("W").last()]).round(1)
    return {
        "tickers": tickers,
        "names": {t: list(FUNDS.get(t, (t, "Other"))) for t in tickers},
        "stats": stats,
        "corr": {a: {b: round(float(corr.loc[a, b]), 2) for b in tickers} for a in tickers},
        "frames": frames,
        "growth": {t: growth[t].tolist() for t in tickers},
        "start": wide.index[0].strftime("%b %Y"),
        "end": wide.index[-1].strftime("%b %Y"),
    }
