"""NFL pipeline: line shopping against the de-vig fair price. No model.

No NFL model has passed validation (the spreads/totals audit of Dec 2026
found no edge), so no model probability is produced and the gate can never
return PLAY. Each market shows the best price at any book, the fair
probability from the de-vig reference (Pinnacle, else the sharpest listed
book, else consensus), and the EV of the best price *at that fair
probability* — a positive number means the best price beats the sharp
fair line, which is a line-shopping signal, not a model edge.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date as date_cls
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from adapters.odds_adapter import OddsEvent, consensus_line, record_openers
from core.manifest import Manifest
from reports.marketeval import MarketEval, eval_two_way, ev_per_unit

ET = ZoneInfo("America/New_York")
NO_MODEL = "no validated NFL model — line shopping only"


@dataclass
class NFLCard:
    event: OddsEvent
    kickoff_et: str = ""
    evals: list[MarketEval] = field(default_factory=list)
    spread_line: float | None = None      # home handicap, e.g. -3.5
    total_line: float | None = None
    openers: dict = field(default_factory=dict)
    books: int = 0

    @property
    def matchup(self) -> str:
        return f"{self.event.away} @ {self.event.home}"

    @property
    def odds_available(self) -> bool:
        return bool(self.evals)


def ev_at_fair(e: MarketEval) -> float | None:
    """EV per unit of the best price if the fair (de-vigged) probability is
    the truth. Positive = the best price beats the reference fair line."""
    return ev_per_unit(e.fair_prob, e.best.price if e.best else None)


def _kickoff(ev: OddsEvent) -> datetime | None:
    try:
        return datetime.fromisoformat(ev.start_utc.replace("Z", "+00:00"))
    except ValueError:
        return None


def run_nfl(date_str: str, config: dict, manifest: Manifest,
            odds_events: list[OddsEvent] | None) -> list[NFLCard]:
    ncfg = config.get("nfl", {}) or {}
    window = int(ncfg.get("window_days", 7))
    book_priority = (config.get("odds", {}) or {}).get("book_priority", ["pinnacle"])
    if not odds_events:
        return []
    start = datetime.combine(date_cls.fromisoformat(date_str), datetime.min.time(),
                             tzinfo=timezone.utc)
    end = start + timedelta(days=window)
    upcoming = [(ev, k) for ev in odds_events
                if (k := _kickoff(ev)) is not None and start <= k < end]
    upcoming.sort(key=lambda x: x[1])

    # openers keyed by kickoff date so they persist across daily runs
    by_day: dict[str, list[OddsEvent]] = {}
    for ev, k in upcoming:
        by_day.setdefault(k.astimezone(ET).date().isoformat(), []).append(ev)
    openers: dict = {}
    for day, evs in by_day.items():
        openers.update(record_openers("nfl", day, evs))

    cards = []
    for ev, k in upcoming:
        card = NFLCard(event=ev, kickoff_et=k.astimezone(ET).strftime("%a %m/%d %-I:%M%p ET"),
                       openers=openers,
                       books=len({q.book for qs in ev.markets.values() for q in qs}))
        ml = ev.markets.get("ml", [])
        if ml:
            card.evals += list(eval_two_way("ml", ml, ev.home, ev.away, None,
                                            book_priority, config=config))
        sp = ev.markets.get("spread", [])
        line = consensus_line(sp, ev.home)
        if line is not None:
            card.spread_line = line
            card.evals += list(eval_two_way("spread", sp, ev.home, ev.away, None,
                                            book_priority, line=line, line_b=-line,
                                            config=config))
        tot = ev.markets.get("total", [])
        tline = consensus_line(tot, "over")
        if tline is not None:
            card.total_line = tline
            card.evals += list(eval_two_way("total", tot, "over", "under", None,
                                            book_priority, line=tline, config=config))
        cards.append(card)
    return cards
