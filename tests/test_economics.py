import numpy as np
import pytest

from uplift.economics import CampaignParams, evaluate, optimal_share, profit_curve


@pytest.fixture
def curve():
    share = np.linspace(0, 1, 101)
    # эффект сосредоточен в первых 30% базы, дальше кривая плоская
    uplift = np.minimum(share, 0.3) * 0.1
    return share, uplift


def test_evaluate_counts(curve):
    params = CampaignParams(base_size=10_000, sms_cost=2.0, buyer_value=100.0)
    res = evaluate(*curve, share=0.2, params=params)
    assert res.n_sms == 2000
    assert res.extra_buyers == pytest.approx(200)
    assert res.profit == pytest.approx(200 * 100 - 2000 * 2)


def test_optimum_stops_where_effect_ends(curve):
    params = CampaignParams(sms_cost=2.0, buyer_value=100.0)
    assert optimal_share(*curve, params) == pytest.approx(0.3)


def test_expensive_sms_means_send_nobody(curve):
    params = CampaignParams(sms_cost=50.0, buyer_value=100.0)
    assert optimal_share(*curve, params) == 0
    assert profit_curve(*curve, params).max() == 0
