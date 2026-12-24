import pytest

from forceres.eval.stats import wilson


def test_wilson_reference_values():
    assert wilson(5, 10) == pytest.approx((0.2366, 0.7634), abs=1e-4)
    assert wilson(50, 50) == pytest.approx((0.9287, 1.0), abs=1e-4)
    assert wilson(0, 50) == pytest.approx((0.0, 0.0713), abs=1e-4)


def test_wilson_without_data_says_nothing():
    assert wilson(0, 0) == (0.0, 1.0)
