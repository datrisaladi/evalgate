import numpy as np
import pytest
from scipy import stats as sps

from evalgate import stats


def test_mcnemar_matches_scipy_binomtest():
    for losses, wins in [(0, 0), (1, 0), (10, 3), (5, 5), (0, 9), (40, 21)]:
        n = losses + wins
        expected = sps.binomtest(losses, n, 0.5).pvalue if n else 1.0
        assert stats.mcnemar_exact(losses, wins) == pytest.approx(expected)


def test_binary_interval_has_width_when_nothing_flips():
    low, high = stats.paired_binary_ci(0, 0, 30)
    assert low < 0 < high
    assert low == pytest.approx(-high)
    assert low < -0.02


def test_binary_interval_by_hand():
    pl, pw = 11 / 102, 4 / 102
    d = pw - pl
    half = 1.959964 * ((pl + pw - d * d) / 102) ** 0.5
    assert stats.paired_binary_ci(10, 3, 100) == pytest.approx((d - half, d + half), abs=1e-6)


def test_permutation_exact_small_case():
    # All three differences share a sign: 2 of the 8 patterns are as extreme.
    assert stats.permutation_test([1.0, 2.0, 3.0]) == pytest.approx(0.25)
    assert stats.permutation_test([0.0, 0.0]) == 1.0


def test_permutation_monte_carlo_close_to_t_test():
    d = np.random.default_rng(1).normal(0.1, 0.4, 80)
    p = stats.permutation_test(d, 20000, np.random.default_rng(2))
    assert p == pytest.approx(sps.ttest_1samp(d, 0).pvalue, abs=0.02)


def test_bootstrap_close_to_normal_interval_and_seeded():
    d = np.random.default_rng(3).normal(0.1, 0.4, 300)
    low, high = stats.bootstrap_ci(d, rng=np.random.default_rng(4))
    half = 1.96 * d.std(ddof=1) / 300 ** 0.5
    assert (low, high) == pytest.approx((d.mean() - half, d.mean() + half), abs=0.006)
    assert (low, high) == stats.bootstrap_ci(d, rng=np.random.default_rng(4))


def test_holm_known_values():
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert stats.holm([0.6, 0.9]) == pytest.approx([1.0, 1.0])


@pytest.mark.parametrize("args,expected", [
    ((0.0, -0.01, 1.0, 0.02, 0.05, 500, 20), "PASS"),
    ((-0.005, -0.01, 0.001, 0.02, 0.05, 9000, 20), "PASS"),  # real but within margin
    ((-0.05, -0.08, 0.01, 0.02, 0.05, 500, 20), "FAIL"),
    ((-0.05, -0.12, 0.2, 0.02, 0.05, 50, 20), "INCONCLUSIVE"),
    ((0.0, 0.0, 1.0, 0.02, 0.05, 5, 20), "INCONCLUSIVE"),  # too few examples
])
def test_decide(args, expected):
    assert stats.decide(*args) == expected


def test_mcnemar_power_agrees_with_simulation():
    rng = np.random.default_rng(5)
    draws = rng.multinomial(200, [0.125, 0.075, 0.8], size=4000)
    hits = np.mean([l > w and stats.mcnemar_exact(l, w) < 0.05 for l, w, _ in draws])
    assert stats.mcnemar_power(200, 0.05, 0.2) == pytest.approx(hits, abs=0.03)


def test_numeric_sample_size():
    n = stats.smallest_n(lambda k: stats.numeric_power(k, 0.05, 0.25), 0.8)
    assert 196 <= n <= 200  # textbook normal answer is 197, the t version is a little larger


def test_power_rejects_impossible_effect():
    with pytest.raises(ValueError):
        stats.mcnemar_power(100, 0.3, 0.2)
