"""The sensitivity rule: the repeat order takes room from what is left of the supplier's season capacity; the expected load fits the
capacity in the assignment."""

from types import SimpleNamespace

import numpy as np

from supplier_performance.capacity import CapacityRepeat, assign_loaded


def rule(remaining, request, moq=300):
    k = object.__new__(CapacityRepeat)
    k.inner, k.decision = (lambda view: request), np.array([True, True, True, False])
    k.supplier, k.season, k.moq = np.array([0, 0, 1, 0]), np.zeros(4, dtype=int), np.array([moq, moq])
    k.remaining = np.array([remaining])
    return k


def test_what_is_left_of_capacity_is_given_and_outside_the_decision_is_untouched():
    k = rule([1505, 5000], {0: 1000, 1: 1000, 2: 1000, 3: 9999})
    assert k(SimpleNamespace()) == {0: 1000, 1: 500, 2: 1000, 3: 9999}
    assert k.remaining.tolist() == [[5, 4000]]


def test_what_is_left_under_the_minimum_order_is_not_ordered():
    assert rule([1200, 0], {0: 1000, 1: 1000, 2: 1000})(None) == {0: 1000}


def test_the_assignment_fits_the_expected_load():
    # The cheap supplier 1 takes the initial order of both products, but with the repeat order its load doubles: only one fits.
    x, one = np.array([[1.0, 0.5], [1.0, 0.8]]), np.ones(2)
    cap, lum, z = np.array([10.0, 2.0]), np.zeros(2, dtype=int), np.zeros(2)
    assert assign_loaded(x, one, np.array([[1.0, 1.0], [1.0, 1.0]]), z, cap, lum).tolist() == [1, 1]
    assert assign_loaded(x, one, np.array([[1.0, 2.0], [1.0, 2.0]]), z, cap, lum).tolist() == [1, 0]
