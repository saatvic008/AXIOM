import pytest

from axiom.analysis.metrics import gini, max_drawdown, simple_returns, top_share, volatility


def test_gini_known_values():
    assert gini([]) == gini([0, 0]) == gini([5, 5, 5]) == 0
    assert gini([0, 0, 0, 1]) == pytest.approx(0.75)
    assert gini([1, 3]) == pytest.approx(0.25)
    with pytest.raises(ValueError):
        gini([-1, 2])


def test_drawdown():
    assert max_drawdown([100, 120, 90, 130]) == pytest.approx(0.25)
    assert max_drawdown([1, 2, 3]) == max_drawdown([]) == 0


def test_volatility_and_returns():
    assert simple_returns([100, 110, 99]) == pytest.approx([0.1, -0.1])
    assert volatility([100, 110, 99]) == pytest.approx(0.141421, abs=1e-5)
    assert volatility([100]) == 0


def test_top_share():
    assert top_share([1] * 9 + [11]) == pytest.approx(0.55)
    assert top_share([]) == 0
