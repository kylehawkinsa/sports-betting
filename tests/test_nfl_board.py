"""NFL board (offline): odds parsing, window, fair pricing, never-PLAY rule."""
import pytest

import adapters.odds_adapter as odds_adapter
from adapters.odds_adapter import fetch_odds
from core.manifest import Manifest, SourceRecord
from reports.board import render_board
from reports.pipeline_nfl import ev_at_fair, run_nfl

CONFIG = {"odds": {"provider": "the_odds_api", "book_priority": ["pinnacle"]},
          "nfl": {"window_days": 7}}

API_PAYLOAD = [
    {"id": "g1", "commence_time": "2026-12-20T18:00:00Z",
     "home_team": "Philadelphia Eagles", "away_team": "Seattle Seahawks",
     "bookmakers": [
         {"key": "pinnacle", "markets": [
             {"key": "h2h", "outcomes": [{"name": "Philadelphia Eagles", "price": -150},
                                         {"name": "Seattle Seahawks", "price": 135}]},
             {"key": "spreads", "outcomes": [
                 {"name": "Philadelphia Eagles", "price": -108, "point": -3.0},
                 {"name": "Seattle Seahawks", "price": -102, "point": 3.0}]},
             {"key": "totals", "outcomes": [{"name": "Over", "price": -110, "point": 44.5},
                                            {"name": "Under", "price": -110, "point": 44.5}]}]},
         {"key": "fanduel", "markets": [
             {"key": "spreads", "outcomes": [
                 {"name": "Philadelphia Eagles", "price": -115, "point": -3.0},
                 {"name": "Seattle Seahawks", "price": 105, "point": 3.0}]}]}]},
    {"id": "g2", "commence_time": "2027-01-10T18:00:00Z",   # outside 7-day window
     "home_team": "Buffalo Bills", "away_team": "Miami Dolphins", "bookmakers": []},
]


@pytest.fixture(autouse=True)
def _sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(odds_adapter, "OPENERS_DIR", tmp_path / "openers")
    monkeypatch.setenv("THE_ODDS_API_KEY", "test-key")

    def fake_fetch(name, url, params=None, headers=None, row_counter=None):
        assert "americanfootball_nfl" in url
        return API_PAYLOAD, SourceRecord(name=name, endpoint=url, status="OK", rows=2)
    monkeypatch.setattr(odds_adapter, "fetch_json", fake_fetch)


def test_nfl_odds_parse_and_board():
    manifest = Manifest()
    events = fetch_odds("nfl", CONFIG, manifest)
    assert {"ml", "spread", "total"} <= set(events[0].markets)
    cards = run_nfl("2026-12-18", CONFIG, manifest, events)
    assert [c.event.event_id for c in cards] == ["g1"]          # window filter
    c = cards[0]
    assert c.spread_line == -3.0
    sea = next(e for e in c.evals if e.market == "spread" and e.side == "Seattle Seahawks")
    assert sea.line == 3.0 and sea.ref_book == "pinnacle"       # mirrored line paired
    assert sea.best.book == "fanduel" and sea.best.price == 105
    assert ev_at_fair(sea) > 0                                  # +105 beats fair ~50.7%
    assert all(e.gate.verdict != "PLAY" for e in c.evals)       # no model -> never PLAY

    board = render_board("2026-12-18", manifest, [], [], True, True,
                         nfl_cards=cards, sports=("nfl",))
    assert board.startswith("# EDGE HUB — 2026-12-18 | NFL: 1 games (next 7 days)")
    assert "MLB:" not in board.splitlines()[0] and "TEN:" not in board.splitlines()[0]
    assert "Seahawks +3 +105 (fanduel)" in board
    assert "PASS (no model)" in board and "No plays today" in board
    assert "[NFL] Seattle Seahawks @ Philadelphia Eagles" in board   # deep dive
    assert "EV@FAIR" in board


def test_nfl_odds_unavailable_banner():
    board = render_board("2026-12-18", Manifest(), [], [], True, True,
                         nfl_cards=[], nfl_odds_ok=False, sports=("nfl",))
    assert "ODDS UNAVAILABLE (NFL)" in board
    assert "No NFL games with odds in the window" in board
