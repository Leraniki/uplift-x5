"""Тесты API на настоящих артефактах (нужен предварительный запуск scripts/train.py)."""

import subprocess
import sys

import pytest
from fastapi.testclient import TestClient

from app.main import ARTIFACTS, app

pytestmark = pytest.mark.skipif(
    not (ARTIFACTS / "report.json").exists(), reason="нет артефактов, запустите scripts/train.py"
)


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_index_and_static(client):
    assert "Uplift X5" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200


def test_overview(client):
    data = client.get("/api/overview").json()
    assert data["dataset"]["n_clients"] == 200_039
    assert data["best_model"] in data["titles"]


def test_models_have_all_metrics_with_intervals(client):
    models = client.get("/api/models").json()["models"]
    assert {m["model"] for m in models} >= {"random", "response", "t_learner"}
    for m in models:
        for v in m["metrics"].values():
            assert v["low"] <= v["value"] <= v["high"] or abs(v["value"] - v["low"]) < 1e-9


def test_curves_share_grid(client):
    curves = client.get("/api/curves").json()
    grid = curves["share"]["value"]
    assert grid[0] == 0 and grid[-1] == 1
    assert len(curves["t_learner"]["qini"]) == len(grid)


def test_bins_unknown_model(client):
    assert client.get("/api/bins?model=nope").status_code == 404
    assert len(client.get("/api/bins").json()) == 10


def test_campaign_numbers_are_consistent(client):
    r = client.get(
        "/api/campaign",
        params={"share": 0.2, "sms_cost": 3, "buyer_value": 100, "base_size": 50_000},
    ).json()
    s = r["selected"]["at_share"]
    assert s["n_sms"] == 10_000
    assert s["profit"] == pytest.approx(s["extra_buyers"] * 100 - 10_000 * 3)
    opt = r["selected"]["optimum"]
    assert opt["n_sms"] == round(opt["share"] * 50_000)


def test_default_optimum_matches_report(client):
    overview = client.get("/api/overview").json()
    best = overview["best_model"]
    r = client.get("/api/campaign").json()
    assert r["selected"]["optimum"]["share"] == pytest.approx(overview["optimal_share"][best])


def test_campaign_validates_input(client):
    assert client.get("/api/campaign", params={"share": 1.5}).status_code == 422


def test_random_client_by_segment(client):
    card = client.get("/api/clients/random", params={"segment": "persuadable"}).json()
    assert card["segment"] == "persuadable"
    assert len(card["contributions"]) == 6
    same = client.get(f"/api/clients/{card['client_id']}").json()
    assert same["uplift"] == pytest.approx(card["uplift"])


def test_unknown_client(client):
    assert client.get("/api/clients/xxxxxxxx").status_code == 404


def test_score_matches_stored_prediction(client):
    card = client.get("/api/clients/random").json()
    scored = client.post("/api/score", json=card["features"]).json()
    assert scored["uplift"] == pytest.approx(card["uplift"], abs=1e-6)
    assert scored["p_control"] == pytest.approx(card["p_control"], abs=1e-6)


def test_score_accepts_partial_input(client):
    r = client.post("/api/score", json={"age": 35, "gender": "F", "n_trn": 10})
    assert r.status_code == 200
    assert -1 <= r.json()["uplift"] <= 1


def test_pairwise_orientation_matches_metrics(client):
    data = client.get("/api/models").json()
    qini = {m["model"]: m["metrics"]["qini_auc"]["value"] for m in data["models"]}
    pw = data["pairwise_qini"]
    for a in pw:
        for b in pw:
            if a != b:
                assert pw[a][b] + pw[b][a] == pytest.approx(1, abs=0.02)
                if abs(qini[a] - qini[b]) > 0.002:
                    # на исходной выборке a лучше b, значит и в бутстрэпе чаще лучше
                    assert (pw[a][b] > 0.5) == (qini[a] > qini[b])


def test_cache_headers(client):
    assert client.get("/static/app.js").headers["cache-control"] == "no-cache"
    assert "immutable" in client.get("/static/vendor/plotly-basic.min.js").headers["cache-control"]


def test_card_probabilities_consistent_with_uplift(client):
    card = client.get("/api/clients/random").json()
    if card["outcome_model"] == client.get("/api/overview").json()["best_model"]:
        assert card["p_treated"] - card["p_control"] == pytest.approx(card["uplift"], abs=1e-6)
    assert len(card["contributions"]) == 6


def test_models_include_cv_when_available(client):
    cv = client.get("/api/models").json()["cv"]
    if (ARTIFACTS / "cv.json").exists():
        assert cv["folds"] >= 2
        assert "s_learner" in cv["summary"]
    else:
        assert cv is None


def test_api_imports_without_training_dependencies():
    """В образе API нет scikit-learn: приложение не должно импортировать его при запуске."""
    code = (
        "import sys, importlib.abc\n"
        "class Block(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, name, path, target=None):\n"
        "        if name.split('.')[0] == 'sklearn':\n"
        "            raise ImportError(name)\n"
        "sys.meta_path.insert(0, Block())\n"
        "import app.main\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
