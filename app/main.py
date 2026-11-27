"""API и страница проекта.

Сервер ничего не обучает: читает артефакты из ``artifacts/`` (их создает
``scripts/train.py``) и считает экономику кампании на лету.
"""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, create_model

from uplift.economics import CampaignParams, evaluate, optimal_share, profit_curve
from uplift.models import UpliftModel, XLearner

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = Path(os.environ.get("ARTIFACTS_DIR", ROOT / "artifacts"))
STATIC = Path(__file__).resolve().parent / "static"
TOP_CONTRIBUTIONS = 6


@dataclass
class State:
    report: dict[str, Any]
    curves: dict[str, Any]
    curves_valid: dict[str, list[float]]
    cv: dict[str, Any] | None
    bins: dict[str, Any]
    clients: pd.DataFrame
    shap: np.ndarray
    best: UpliftModel
    explainer: XLearner
    features_model: type[BaseModel]

    @property
    def features(self) -> list[str]:
        return self.report["features"]

    @property
    def labels(self) -> dict[str, str]:
        return self.report["labels"]

    @property
    def best_kind(self) -> str:
        return self.report["best_model"]


def _features_model(features: list[str], labels: dict[str, str]) -> type[BaseModel]:
    """Схема входа /api/score: все признаки необязательны, кроме пола со значением по умолчанию."""
    fields: dict[str, Any] = {}
    for f in features:
        if f == "gender":
            fields[f] = (str, Field("U", description="F, M или U"))
        else:
            fields[f] = (float | None, Field(None, description=labels[f]))
    return create_model("ClientFeatures", **fields)


def load_state(path: Path = ARTIFACTS) -> State:
    report = json.loads((path / "report.json").read_text("utf-8"))
    explainer = UpliftModel.load(path / "models" / report["explainer"])
    assert isinstance(explainer, XLearner)
    return State(
        features_model=_features_model(report["features"], report["labels"]),
        report=report,
        curves=json.loads((path / "curves.json").read_text("utf-8")),
        curves_valid=json.loads((path / "curves_valid.json").read_text("utf-8")),
        cv=json.loads((path / "cv.json").read_text("utf-8"))
        if (path / "cv.json").exists()
        else None,
        bins=json.loads((path / "bins.json").read_text("utf-8")),
        clients=pd.read_parquet(path / "test_clients.parquet"),
        shap=np.load(path / "test_shap.npy"),
        best=UpliftModel.load(path / "models" / report["best_model"]),
        explainer=explainer,
    )


state: State


@asynccontextmanager
async def lifespan(_: FastAPI):
    global state
    state = load_state()
    yield


app = FastAPI(
    title="Uplift X5: кому отправлять SMS",
    description="Сравнение uplift-моделей на данных X5 RetailHero и планировщик кампании.",
    version="1.0.0",
    lifespan=lifespan,
)


def _jsonable(value: Any) -> Any:
    if isinstance(value, float | np.floating):
        return None if np.isnan(value) else float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _model_or_404(kind: str) -> str:
    if kind not in state.curves or kind in ("share", "perfect"):
        raise HTTPException(404, f"нет модели {kind}")
    return kind


# обзор и модели


@app.get("/api/overview", tags=["отчет"], summary="Данные, разбиение, лучшая модель")
def overview() -> dict[str, Any]:
    r = state.report
    keys = (
        "dataset",
        "split",
        "best_model",
        "titles",
        "campaign_defaults",
        "valid_qini",
        "optimal_share",
    )
    return {k: r[k] for k in keys}


@app.get("/api/labels", tags=["отчет"], summary="Подписи признаков")
def labels() -> dict[str, str]:
    return state.labels


@app.get("/api/models", tags=["отчет"], summary="Метрики всех моделей на test с 95% интервалами")
def models() -> dict[str, Any]:
    table: dict[str, dict[str, Any]] = {}
    for row in state.report["metrics"]:
        entry = table.setdefault(
            row["model"],
            {
                "model": row["model"],
                "title": state.report["titles"][row["model"]],
                "is_best": row["model"] == state.best_kind,
                "metrics": {},
            },
        )
        entry["metrics"][row["metric"]] = {
            k: _jsonable(row[k]) for k in ("value", "low", "high", "p_better")
        }
    cv = None
    if state.cv:
        cv = {"folds": state.cv["folds"], "summary": state.cv["summary"], "wins": state.cv["wins"]}
    return {
        "models": list(table.values()),
        "pairwise_qini": state.report["pairwise_qini"],
        "cv": cv,
    }


@app.get("/api/curves", tags=["отчет"], summary="Qini и uplift-кривые по доле базы")
def curves() -> dict[str, Any]:
    return state.curves


@app.get("/api/bins", tags=["отчет"], summary="Фактический uplift по децилям прогноза")
def bins(model: str = Query(None, description="Модель; по умолчанию лучшая")) -> list[dict]:
    return state.bins[_model_or_404(model or state.best_kind)]


@app.get("/api/segments", tags=["отчет"], summary="Типы клиентов, правила, важность признаков")
def segments() -> dict[str, Any]:
    r = state.report
    return {k: r[k] for k in ("segments", "rules", "importance", "portrait")}


# кампания


@app.get("/api/campaign", tags=["кампания"], summary="Экономика рассылки по модели")
def campaign(
    model: str = Query(None, description="Модель ранжирования; по умолчанию лучшая"),
    share: Annotated[float, Query(ge=0, le=1, description="Доля базы для рассылки")] = 0.3,
    sms_cost: Annotated[float, Query(ge=0, le=100, description="Цена SMS, руб.")] = 2.5,
    buyer_value: Annotated[
        float, Query(ge=0, le=10_000, description="Маржа с доп. покупателя, руб.")
    ] = 125.0,
    base_size: Annotated[int, Query(ge=1000, le=10_000_000, description="Размер базы")] = 100_000,
) -> dict[str, Any]:
    kind = _model_or_404(model or state.best_kind)
    params = CampaignParams(base_size=base_size, sms_cost=sms_cost, buyer_value=buyer_value)
    grid = np.array(state.curves["share"]["value"])

    def summary(k: str) -> dict[str, Any]:
        curve = np.array(state.curves[k]["uplift"])
        # доля выбирается по valid, результат на test
        best_share = optimal_share(grid, np.array(state.curves_valid[k]), params)
        return {
            "model": k,
            "title": state.report["titles"][k],
            "at_share": evaluate(grid, curve, share, params).as_dict(),
            "optimum": evaluate(grid, curve, best_share, params).as_dict(),
            "profit_curve": profit_curve(grid, curve, params).round(1).tolist(),
        }

    selected = summary(kind)
    return {
        "params": params.__dict__,
        "share_grid": grid.tolist(),
        "selected": selected,
        "response": summary("response"),
        "send_all": evaluate(grid, np.array(state.curves[kind]["uplift"]), 1.0, params).as_dict(),
    }


# клиенты


class Contribution(BaseModel):
    feature: str
    label: str
    value: Any
    shap: float


class ClientScore(BaseModel):
    uplift: float = Field(description="Прогноз эффекта SMS по лучшей модели")
    p_treated: float = Field(description="P(покупка | SMS)")
    p_control: float = Field(description="P(покупка | без SMS)")
    outcome_model: str = Field(description="Модель, оценившая вероятности")
    explainer_uplift: float = Field(description="Прогноз эффекта X-learner, который объясняет SHAP")
    percentile: float = Field(description="Доля клиентов test с меньшим прогнозом")
    send: bool = Field(
        description="Попадает ли в оптимальную долю базы при параметрах по умолчанию"
    )
    contributions: list[Contribution]


class ClientCard(ClientScore):
    client_id: str
    segment: str
    treatment: int = Field(description="Получил ли SMS в эксперименте")
    target: int = Field(description="Купил ли в эксперименте")
    features: dict[str, Any]


def _decision(uplift: float) -> tuple[float, bool]:
    """Доля клиентов test с меньшим прогнозом и попадание в оптимальную долю рассылки."""
    scores = state.clients[f"score_{state.best_kind}"].to_numpy()
    share = state.report["optimal_share"][state.best_kind]
    above = float((scores > uplift).mean())
    return float((scores < uplift).mean()), share > 0 and above < share


def _contributions(shap_row: np.ndarray, values: pd.Series) -> list[Contribution]:
    top = np.argsort(-np.abs(shap_row))[:TOP_CONTRIBUTIONS]
    return [
        Contribution(
            feature=state.features[j],
            label=state.labels[state.features[j]],
            value=_jsonable(values.iloc[j]),
            shap=float(shap_row[j]),
        )
        for j in top
    ]


def _card(i: int) -> ClientCard:
    row = state.clients.iloc[i]
    uplift = float(row[f"score_{state.best_kind}"])
    percentile, send = _decision(uplift)
    values = row[state.features]
    return ClientCard(
        client_id=row["client_id"],
        segment=row["segment"],
        treatment=int(row["treatment_flg"]),
        target=int(row["target"]),
        features={f: _jsonable(v) for f, v in values.items()},
        uplift=uplift,
        p_treated=float(row["p_treated"]),
        p_control=float(row["p_control"]),
        outcome_model=state.report["outcome_model"],
        explainer_uplift=float(row[f"score_{state.report['explainer']}"]),
        percentile=percentile,
        send=send,
        contributions=_contributions(state.shap[i], values),
    )


@app.get("/api/clients/random", tags=["клиенты"], summary="Случайный клиент из test")
def random_client(
    segment: str | None = Query(
        None, description="persuadable, sure_thing, lost_cause, sleeping_dog"
    ),
) -> ClientCard:
    pool = state.clients.index
    if segment:
        pool = state.clients.index[state.clients["segment"] == segment]
        if len(pool) == 0:
            raise HTTPException(404, f"нет сегмента {segment}")
    return _card(int(np.random.default_rng().choice(pool)))


@app.get("/api/clients/{client_id}", tags=["клиенты"], summary="Клиент из test по id")
def client(client_id: str) -> ClientCard:
    found = np.flatnonzero(state.clients["client_id"].to_numpy() == client_id)
    if found.size == 0:
        raise HTTPException(404, "клиента нет в отложенной выборке")
    return _card(int(found[0]))


@app.post("/api/score", tags=["клиенты"], summary="Скоринг клиента по признакам")
def score(features: dict[str, Any]) -> ClientScore:
    """Принимает признаки клиента (как в `features` карточки), пропуски допустимы."""
    parsed = state.features_model.model_validate(features)
    X = pd.DataFrame([parsed.model_dump()])[state.features]
    numeric = [f for f in state.features if f != "gender"]
    X[numeric] = X[numeric].astype(float)
    uplift = float(state.best.predict_uplift(X)[0])
    outcome = state.best if state.best.has_outcomes else state.explainer
    p_t, p_c = outcome.predict_outcomes(X)
    shap, _ = state.explainer.shap_uplift(X)
    percentile, send = _decision(uplift)
    return ClientScore(
        uplift=uplift,
        p_treated=float(p_t[0]),
        p_control=float(p_c[0]),
        outcome_model=outcome.kind,
        explainer_uplift=float(state.explainer.predict_uplift(X)[0]),
        percentile=percentile,
        send=send,
        contributions=_contributions(shap[0], X.iloc[0]),
    )


@app.middleware("http")
async def cache_headers(request: Request, call_next):
    """Страница и свои скрипты перепроверяются при каждом заходе, библиотеки кэшируются надолго."""
    response = await call_next(request)
    path = request.url.path
    if path.startswith("/static/vendor/"):
        response.headers["Cache-Control"] = "public, max-age=604800, immutable"
    elif path == "/" or path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


@app.get("/api/health", include_in_schema=False)
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
