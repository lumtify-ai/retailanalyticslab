"""The rules written before the headline was measured: the limit, the headline network, a tie, the price of a day. The rest of the code is shown equal to the
Turkish code by `test_parity.py`."""

import pytest

from network_design import arms, choice
from network_design import constants as s


def test_the_limit_is_the_largest_within_two_per_cent_of_the_cheapest():
    t = dict.fromkeys(s.LIMIT_GRID, 200.0) | {350: 100.0, 450: 101.0, 500: 102.0, 600: 102.1}
    assert choice.choose_limit(t) == 500
    assert choice.choose_limit(t | {500: 103.0}) == 450
    assert choice.choose_limit(dict.fromkeys(s.LIMIT_GRID, 7.0)) == 830
    with pytest.raises(ValueError):
        choice.choose_limit({350: 1.0})


def test_the_headline_network_has_the_least_net_cost_and_an_equal_goes_to_the_first():
    t = dict.fromkeys(arms.CANDIDATES, 40.0)
    assert choice.choose_network(t) == "A2"
    assert choice.choose_network(t | {"A4_cheap": 39.0, "A6_fast": 39.5}) == "A4_cheap"
    with pytest.raises(ValueError):
        choice.choose_network(t | {"A4x_fast": 1.0})


def test_a_tie_has_two_reasons():
    """Under two per cent of the baseline, or not the same direction on every path."""
    assert choice.tie([30, 31, 32], [35, 36, 37], 100.0) == (False, [])
    small, sign = (choice.tie(*x, 100.0)[1] for x in (([30, 31, 32], [31, 32, 33]), ([30, 31, 40], [35, 36, 37])))
    assert len(small) == len(sign) == 1 and small != sign
    assert choice.tie([30, 31, 32], [30, 32, 31], 100.0) == (True, small + sign)
    assert choice.tie([30, 30], [32, 32], 100.0)[0] is False  # exactly two per cent is enough
    with pytest.raises(ValueError):
        choice.tie([1, 2], [1], 100.0)


def test_a_network_that_gains_no_days_has_no_price_for_a_day():
    assert choice.day_price(8.0, 1.5, 0.25) == {"days": 0.25, "price": 32.0, "return": 6.0}
    for days in (0.0, 0.0049, -0.0, -0.3):
        assert choice.day_price(8.0, 1.5, days) is None
