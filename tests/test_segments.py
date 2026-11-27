import numpy as np
import pandas as pd
import pytest

from uplift import segments


@pytest.fixture
def frame():
    rng = np.random.default_rng(0)
    n = 4000
    X = pd.DataFrame(
        {
            "n_trn": rng.integers(1, 50, n).astype(float),
            "age": np.where(rng.random(n) < 0.1, np.nan, rng.integers(18, 80, n)),
            "has_redeemed": rng.random(n) < 0.8,
            "gender": rng.choice(["F", "M", "U"], n),
        }
    )
    t = rng.integers(0, 2, n)
    effect = np.where(X["n_trn"] < 10, 0.2, 0.0)
    y = rng.binomial(1, 0.4 + t * effect)
    return X, y, t, effect


def test_assign_segments_rules():
    uplift = np.array([0.3, 0.2, 0.01, 0.01, -0.05, 0.02, 0.0, 0.01, 0.015, 0.005])
    p_control = np.array([0.9, 0.1, 0.8, 0.2, 0.5, 0.6, 0.3, 0.7, 0.4, 0.55])
    seg = segments.assign_segments(uplift, p_control, top_share=0.2)
    assert list(seg[:2]) == ["persuadable", "persuadable"]
    assert seg[4] == "sleeping_dog"
    assert seg[2] == "sure_thing" and seg[3] == "lost_cause"


def test_segment_table_shares_sum_to_one(frame):
    X, y, t, effect = frame
    seg = segments.assign_segments(effect + 0.01, np.full(len(y), 0.4))
    table = segments.segment_table(seg, y, t, effect, np.full(len(y), 0.4))
    assert table["share"].sum() == pytest.approx(1)


def test_surrogate_rules_cover_everyone_and_find_effect(frame):
    X, y, t, effect = frame
    leaves = segments.surrogate_rules(X, effect, X, y, t, max_depth=2)
    assert sum(leaf["n"] for leaf in leaves) == len(X)
    top = leaves[0]
    assert any("Число чеков <=" in r for r in top["rules"])
    assert top["uplift"] > 0.1


def test_condition_text():
    assert segments._condition("age", 35.5, True) == "Возраст <= 35,5"
    assert segments._condition("age", 35.5, False, with_missing=True).endswith("или нет данных")
    assert segments._condition("has_redeemed", 0.5, True) == "Списывал баллы: нет"
    assert segments._condition("weekend_share", 0.0659, False) == "Доля покупок в выходные > 6,6%"
    assert segments._condition("gender_F", 0.5, False) == "Пол женский: да"
    assert segments._condition("sum_total", 12345.0, True) == "Сумма покупок <= 12 345"
    assert segments._condition("sum_total", 12345.5, True) == "Сумма покупок <= 12 345,5"


def test_shap_importance_direction(frame):
    X, _, _, _ = frame
    shap = np.zeros((len(X), X.shape[1]))
    shap[:, 0] = -0.01 * (X["n_trn"] - X["n_trn"].mean())
    imp = segments.shap_importance(shap, X, top=2)
    assert imp.loc[0, "feature"] == "n_trn"
    assert imp.loc[0, "direction"] < -0.99
