"""Handicap markets quote each side at its own line (fav -1.5 / dog +1.5).
The fair price must pair those two quotes, not drop the dog side."""
from adapters.odds_adapter import Quote
from reports.marketeval import eval_two_way

QUOTES = [
    Quote("pinnacle", "FAV", -120, -1.5), Quote("pinnacle", "DOG", 100, 1.5),
    Quote("draftkings", "FAV", -110, -1.5), Quote("draftkings", "DOG", -110, 1.5),
    Quote("fanduel", "FAV", -150, -2.5), Quote("fanduel", "DOG", 125, 2.5),
]


def test_fair_price_pairs_mirrored_lines():
    a, b = eval_two_way("spread", QUOTES, "FAV", "DOG", None, ["pinnacle"],
                        line=-1.5, line_b=1.5)
    assert a.ref_book == "pinnacle" and a.fair_prob is not None
    assert abs(a.fair_prob + b.fair_prob - 1) < 1e-9
    assert a.best.price == -110 and a.best.line == -1.5     # other line ignored
    assert b.best.price == 100 and b.line == 1.5


def test_consensus_fallback_pairs_mirrored_lines():
    a, b = eval_two_way("spread", QUOTES, "FAV", "DOG", None, ["circa"],
                        line=-1.5, line_b=1.5)
    assert a.ref_book == "consensus(2)" and b.fair_prob is not None


def test_same_line_markets_unchanged():
    tq = [Quote("pinnacle", "over", -105, 45.5), Quote("pinnacle", "under", -115, 45.5)]
    o, u = eval_two_way("total", tq, "over", "under", 0.5, ["pinnacle"], line=45.5)
    assert o.ref_book == "pinnacle" and u.line == 45.5
