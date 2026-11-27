import numpy as np
import pytest
from sklift import metrics as sk

from uplift import metrics as m


@pytest.fixture(params=[0, 1, 2])
def sample(request):
    """Синтетика с настоящим неоднородным эффектом и с повторяющимися прогнозами."""
    rng = np.random.default_rng(request.param)
    n = 5000
    x = rng.normal(size=n)
    t = rng.integers(0, 2, n)
    p = 0.3 + 0.1 * t * (x > 0) - 0.05 * t * (x < -1)
    y = rng.binomial(1, p)
    uplift = np.round(x + rng.normal(scale=0.5, size=n), 1)
    return y, uplift, t


def test_qini_curve_matches_sklift(sample):
    x, y = m.qini_curve(*sample)
    x_sk, y_sk = sk.qini_curve(*sample)
    np.testing.assert_array_equal(x, x_sk)
    np.testing.assert_allclose(y, y_sk)


def test_uplift_curve_matches_sklift(sample):
    x, y = m.uplift_curve(*sample)
    x_sk, y_sk = sk.uplift_curve(*sample)
    np.testing.assert_array_equal(x, x_sk)
    np.testing.assert_allclose(y, y_sk)


def test_auc_scores_match_sklift(sample):
    assert m.qini_auc_score(*sample) == pytest.approx(sk.qini_auc_score(*sample))
    assert m.uplift_auc_score(*sample) == pytest.approx(sk.uplift_auc_score(*sample))


@pytest.mark.parametrize("k", [0.1, 0.2, 0.3, 0.5])
def test_uplift_at_k_matches_sklift(sample, k):
    expected = sk.uplift_at_k(*sample, strategy="overall", k=k)
    assert m.uplift_at_k(*sample, k=k) == pytest.approx(expected)


def test_perfect_ranking_scores_one(sample):
    y, _, t = sample
    perfect = y * t - y * (1 - t)
    assert m.qini_auc_score(y, perfect, t) == pytest.approx(1.0)


def test_good_ranking_beats_random(sample):
    y, uplift, t = sample
    noise = np.random.default_rng(10).normal(size=len(y))
    assert m.qini_auc_score(y, uplift, t) > m.qini_auc_score(y, noise, t)


def test_uplift_by_bins_is_decreasing_for_good_model(sample):
    table = m.uplift_by_bins(*sample, bins=5)
    assert table["n_t"].sum() + table["n_c"].sum() == len(sample[0])
    assert table["uplift"].iloc[0] > table["uplift"].iloc[-1]


def test_bootstrap_is_centered_on_point_estimate(sample):
    y, uplift, t = sample
    values = m.bootstrap(m.qini_auc_score, y, t, {"model": uplift}, n_boot=100)["model"]
    point = m.qini_auc_score(y, uplift, t)
    assert np.quantile(values, 0.025) < point < np.quantile(values, 0.975)


def test_bootstrap_is_paired(sample):
    y, uplift, t = sample
    boot = m.bootstrap(m.qini_auc_score, y, t, {"a": uplift, "b": uplift}, n_boot=20)
    np.testing.assert_array_equal(boot["a"], boot["b"])


def test_downsample_keeps_endpoints(sample):
    x, y = m.qini_curve(*sample)
    grid, values = m.downsample_curve(x, y, n_points=11)
    assert grid[0] == 0 and grid[-1] == 1
    assert values[0] == 0 and values[-1] == pytest.approx(y[-1])


def test_rejects_non_binary_input():
    with pytest.raises(ValueError, match="бинарными"):
        m.qini_auc_score([0, 2], [0.1, 0.2], [0, 1])
