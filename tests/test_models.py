import numpy as np
import pandas as pd
import pytest

from uplift.metrics import qini_auc_score
from uplift.models import REGISTRY, SEnsemble, UpliftModel

FAST = {"iterations": 150, "learning_rate": 0.1, "depth": 4, "early_stopping_rounds": 30}


def make_rct(n: int, seed: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """RCT с известным эффектом: SMS помогает только при x1 > 0 и вредит при x2 > 1.5."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
            "x3": rng.normal(size=n),
            "gender": rng.choice(["F", "M", "U"], size=n),
        }
    )
    t = rng.integers(0, 2, n)
    effect = 0.2 * (X["x1"] > 0) - 0.15 * (X["x2"] > 1.5)
    base = 0.3 + 0.2 * (X["x3"] > 0)
    y = rng.binomial(1, np.clip(base + t * effect, 0, 1))
    return X, y, t, effect.to_numpy()


@pytest.fixture(scope="module")
def data():
    train, valid, test = make_rct(8000, 0), make_rct(3000, 1), make_rct(6000, 2)
    return train, valid, test


@pytest.fixture(scope="module")
def fitted(data):
    (X, y, t, _), (Xv, yv, tv, _), _ = data
    return {
        kind: cls(params=FAST, cat_features=["gender"]).fit(X, y, t, eval_set=(Xv, yv, tv))
        for kind, cls in REGISTRY.items()
    }


@pytest.mark.parametrize(
    "kind",
    ["s_learner", "t_learner", "class_transformation", "x_learner", "s_ensemble", "dr_learner"],
)
def test_uplift_models_find_true_effect(fitted, data, kind):
    X, y, t, effect = data[2]
    uplift = fitted[kind].predict_uplift(X)
    assert np.corrcoef(uplift, effect)[0, 1] > 0.8
    # ранжирование по истинному эффекту дает потолок, достижимый на этой выборке
    assert qini_auc_score(y, uplift, t) > 0.75 * qini_auc_score(y, effect, t)


def test_response_model_ranks_by_base_rate_not_effect(fitted, data):
    X, y, t, effect = data[2]
    score = fitted["response"].predict_uplift(X)
    best_uplift = fitted["t_learner"].predict_uplift(X)
    assert qini_auc_score(y, score, t) < qini_auc_score(y, best_uplift, t)


@pytest.mark.parametrize("kind", list(REGISTRY))
def test_save_load_roundtrip(fitted, data, tmp_path, kind):
    X = data[2][0]
    model = fitted[kind]
    model.save(tmp_path / kind)
    loaded = UpliftModel.load(tmp_path / kind)
    np.testing.assert_allclose(loaded.predict_uplift(X), model.predict_uplift(X))


def test_outcomes_consistent_with_uplift(fitted, data):
    X = data[2][0]
    for model in fitted.values():
        if model.has_outcomes and model.kind != "x_learner":
            p_t, p_c = model.predict_outcomes(X)
            np.testing.assert_allclose(p_t - p_c, model.predict_uplift(X))


def test_x_learner_shap_sums_to_prediction(fitted, data):
    X = data[2][0].head(200)
    model = fitted["x_learner"]
    shap, base = model.shap_uplift(X)
    assert shap.shape == (len(X), len(model.features))
    np.testing.assert_allclose(shap.sum(axis=1) + base, model.predict_uplift(X), atol=1e-6)


def test_s_ensemble_selects_effect_features(data):
    """С шумовыми признаками отбор оставляет признак, от которого зависит эффект."""
    (X, y, t, _), (Xv, yv, tv, _), (Xt, yt, tt, effect) = data
    rng = np.random.default_rng(3)

    def noisy(df: pd.DataFrame) -> pd.DataFrame:
        noise = rng.normal(size=(len(df), 30))
        return df.join(pd.DataFrame(noise, index=df.index, columns=[f"n{i}" for i in range(30)]))

    model = SEnsemble(params=FAST, cat_features=["gender"])
    model.fit(noisy(X), y, t, eval_set=(noisy(Xv), yv, tv))
    assert set(model.subsets) == {"all", "top20", "top25", "top30"}
    assert all("x1" in cols for cols in model.subsets.values())
    uplift = model.predict_uplift(noisy(Xt))
    assert np.corrcoef(uplift, effect)[0, 1] > 0.7
