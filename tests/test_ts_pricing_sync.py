"""A16 (Python side): the TypeScript price table and its cost fixture match the YAML and the Python math."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parent.parent


def generator() -> ModuleType:
    spec = importlib.util.spec_from_file_location("gen_ts_pricing", ROOT / "scripts" / "gen_ts_pricing.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_typescript_price_table_is_up_to_date():
    gen = generator()
    assert gen.TS_PATH.read_text() == gen.render_ts(), "run: make pricing-sync"


def test_cost_fixture_is_up_to_date():
    gen = generator()
    assert gen.FIXTURE_PATH.read_text() == gen.render_fixture(), "run: make pricing-sync"
