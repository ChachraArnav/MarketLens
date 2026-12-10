"""The 3D market map as a Streamlit component (a static page, no build step)."""

from __future__ import annotations

from pathlib import Path

import streamlit.components.v1 as components

_component = components.declare_component("market_map", path=str(Path(__file__).parent))


def market_map(data: dict, key: str = "market_map"):
    """Draws the map.

    Returns {"ticker", "at"} after a fund's "show in the chart" button is pressed.
    """
    return _component(data=data, key=key, default=None)
