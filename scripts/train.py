"""Полный пайплайн: признаки -> обучение всех моделей -> оценка на test -> артефакты для API.

Запуск из корня проекта:
    python scripts/train.py            # обучить и оценить все модели
    python scripts/train.py --reuse    # взять уже обученные модели из artifacts/models
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from uplift import evaluation, segments
from uplift import metrics as m
from uplift.config import (
    ARTIFACTS_DIR,
    BEST_MODEL,
    ID,
    MODEL_PARAMS,
    PROCESSED_DIR,
    SEED,
    TARGET,
    TREATMENT,
)
from uplift.economics import CampaignParams, optimal_share
from uplift.features import CATEGORICAL, LABELS, build, feature_names
from uplift.models import DEFAULT_PARAMS, MODELS, TITLES, UpliftModel, XLearner

log = logging.getLogger("train")

MODELS_DIR = ARTIFACTS_DIR / "models"
UPLIFT_KINDS = [k for k in MODELS if k != "response"]


def to_json(obj: Any) -> str:
    """JSON без NaN: браузерный JSON.parse их не принимает, пропуск пишется как null."""

    def clean(x: Any) -> Any:
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, list | tuple):
            return [clean(v) for v in x]
        if isinstance(x, np.generic):
            x = x.item()
        if isinstance(x, float) and not np.isfinite(x):
            return None
        return x

    return json.dumps(clean(obj), ensure_ascii=False, allow_nan=False)


def load_features() -> pd.DataFrame:
    path = PROCESSED_DIR / "features.parquet"
    if not path.exists():
        log.info("строю признаки")
        build().write_parquet(path)
    return pl.read_parquet(path).to_pandas()


def xyt(df: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    return df[features], df[TARGET].to_numpy(), df[TREATMENT].to_numpy()


def balance(df: pd.DataFrame, features: list[str]) -> list[dict[str, Any]]:
    """Стандартизованная разность средних между группами: проверка рандомизации."""
    t = df[TREATMENT] == 1
    rows = []
    for f in features:
        x = pd.to_numeric(df[f], errors="coerce") if f != "gender" else None
        if x is None:
            continue
        a, b = x[t], x[~t]
        pooled = np.sqrt((a.var() + b.var()) / 2)
        rows.append(
            {"feature": f, "label": LABELS[f], "smd": float((a.mean() - b.mean()) / pooled)}
        )
    return sorted(rows, key=lambda r: -abs(r["smd"]))


def dataset_summary(df: pd.DataFrame, features: list[str]) -> dict[str, Any]:
    y, t = df[TARGET].to_numpy(), df[TREATMENT].to_numpy()
    ate, se = m.average_treatment_effect(y, t)
    purchases = pl.scan_parquet(PROCESSED_DIR / "purchases.parquet")
    period = purchases.select(
        pl.col("transaction_datetime").min().alias("start"),
        pl.col("transaction_datetime").max().alias("end"),
        pl.len().alias("rows"),
    ).collect()
    smd = balance(df, features)
    return {
        "n_clients": len(df),
        "n_purchase_rows": int(period["rows"][0]),
        "history_start": str(period["start"][0].date()),
        "history_end": str(period["end"][0].date()),
        "n_features": len(features),
        "treatment_share": float(t.mean()),
        "rate_treatment": float(y[t == 1].mean()),
        "rate_control": float(y[t == 0].mean()),
        "ate": ate,
        "ate_low": ate - 1.96 * se,
        "ate_high": ate + 1.96 * se,
        "max_abs_smd": max(abs(r["smd"]) for r in smd),
        "balance": smd[:10],
    }


def fit_models(parts: dict[str, pd.DataFrame], features: list[str], reuse: bool) -> dict:
    X, y, t = xyt(parts["train"], features)
    eval_set = xyt(parts["valid"], features)
    fitted: dict[str, UpliftModel] = {}
    for kind, cls in MODELS.items():
        path = MODELS_DIR / kind
        if reuse and path.exists():
            fitted[kind] = UpliftModel.load(path)
            continue
        start = time.time()
        model = cls(params=MODEL_PARAMS.get(kind), cat_features=CATEGORICAL)
        model.fit(X, y, t, eval_set=eval_set)
        model.save(path)
        fitted[kind] = model
        log.info("%s: %.0f с, итерации %s", kind, time.time() - start, model.best_iterations)
    return fitted


def main(n_boot: int, reuse: bool) -> None:
    df = load_features()
    features = feature_names(pl.from_pandas(df))
    parts = evaluation.holdout_split(df)
    log.info("размеры: %s", {k: len(v) for k, v in parts.items()})

    fitted = fit_models(parts, features, reuse)

    Xv, yv, tv = xyt(parts["valid"], features)
    Xt, yt, tt = xyt(parts["test"], features)
    rng = np.random.default_rng(SEED)
    valid_scores = {k: mod.predict_uplift(Xv) for k, mod in fitted.items()}
    test_scores = {"random": rng.random(len(Xt))}
    test_scores |= {k: mod.predict_uplift(Xt) for k, mod in fitted.items()}

    # основная модель выбрана кросс-валидацией без test, test только для итоговых цифр
    valid_qini = {k: m.qini_auc_score(yv, s, tv) for k, s in valid_scores.items()}
    best = BEST_MODEL
    log.info("valid qini: %s, основная модель: %s", valid_qini, best)

    log.info("бутстрэп на test")
    table = evaluation.compare(yt, tt, test_scores, n_boot=n_boot, seed=SEED)
    pairwise = evaluation.pairwise_better(
        yt, tt, {k: test_scores[k] for k in UPLIFT_KINDS}, n_boot=n_boot, seed=SEED
    )
    curves = evaluation.curves(yt, tt, test_scores)
    # оптимальную долю рассылки выбираем по valid, а прибыль считаем на test,
    # иначе максимум шумной кривой на test завышает результат
    curves_valid = evaluation.curves(yv, tv, {"random": rng.random(len(Xv))} | valid_scores)
    bins = evaluation.bins(yt, tt, test_scores)

    log.info("интерпретация")
    explainer: XLearner = fitted["x_learner"]  # type: ignore[assignment]
    # вероятности берем из той же модели, что и эффект, чтобы p_t - p_c совпадало с uplift
    outcome_model = fitted[best] if fitted[best].has_outcomes else explainer
    p_treated, p_control = outcome_model.predict_outcomes(Xt)
    best_test = test_scores[best]
    seg = segments.assign_segments(best_test, p_control)
    seg_table = segments.segment_table(seg, yt, tt, best_test, p_control)
    rules = segments.surrogate_rules(Xv, valid_scores[best], Xt, yt, tt)

    shap, shap_base = explainer.shap_uplift(Xt)
    importance = segments.shap_importance(shap, Xt)
    portrait = segments.decile_portrait(
        Xt, yt, tt, best_test, importance["feature"].head(8).tolist()
    )

    share_grid = np.array(curves["share"]["value"])
    campaign = CampaignParams()
    optimum = {
        k: optimal_share(share_grid, np.array(curves_valid[k]["uplift"]), campaign)
        for k in test_scores
    }

    # данные для API
    test = parts["test"].reset_index(drop=True)
    clients = test[[ID, TARGET, TREATMENT, *features]].copy()
    for k, s in test_scores.items():
        clients[f"score_{k}"] = s
    clients["p_treated"], clients["p_control"], clients["segment"] = p_treated, p_control, seg
    clients.to_parquet(ARTIFACTS_DIR / "test_clients.parquet", index=False)
    np.save(ARTIFACTS_DIR / "test_shap.npy", shap.astype(np.float32))

    report = {
        "dataset": dataset_summary(df, features),
        "split": {k: len(v) for k, v in parts.items()},
        "best_model": best,
        "explainer": "x_learner",
        "outcome_model": outcome_model.kind,
        "titles": TITLES,
        "valid_qini": valid_qini,
        "best_iterations": {k: mod.best_iterations for k, mod in fitted.items()},
        "params": {"default": DEFAULT_PARAMS, "overrides": MODEL_PARAMS},
        "metrics": table.to_dict("records"),
        "pairwise_qini": pairwise.to_dict(orient="index"),  # строка лучше столбца
        "segments": seg_table.to_dict("records"),
        "rules": rules,
        "importance": importance.to_dict("records"),
        "shap_base": shap_base,
        "portrait": portrait.to_dict("records"),
        "campaign_defaults": campaign.__dict__,
        "optimal_share": optimum,
        "features": features,
        "labels": LABELS,
    }
    curves_valid = {k: v["uplift"] for k, v in curves_valid.items() if "uplift" in v}
    artifacts = [
        ("report", report),
        ("curves", curves),
        ("curves_valid", curves_valid),
        ("bins", bins),
    ]
    for name, obj in artifacts:
        (ARTIFACTS_DIR / f"{name}.json").write_text(to_json(obj), "utf-8")

    summary = table.pivot_table(index="model", columns="metric", values="value")
    log.info("test:\n%s", summary.round(4).to_string())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-boot", type=int, default=300)
    parser.add_argument("--reuse", action="store_true", help="не обучать заново")
    args = parser.parse_args()
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    main(args.n_boot, args.reuse)
