"""Устойчивость сравнения: 5-fold кросс-валидация Qini AUC для всех моделей.

Бутстрэп в train.py показывает шум оценки на одной выборке test. Кросс-валидация
добавляет шум самого обучения: модели переобучаются на каждом фолде.
Внутри фолда 20% обучающей части уходит на early stopping.

    python scripts/cv.py --folds 5
    python scripts/cv.py --only s_ensemble   # досчитать одну модель, остальные взять из cv.json
"""

from __future__ import annotations

import argparse
import json
import logging

import pandas as pd
import polars as pl
from sklearn.model_selection import StratifiedKFold, train_test_split

from uplift import metrics as m
from uplift.config import ARTIFACTS_DIR, MODEL_PARAMS, PROCESSED_DIR, SEED, TARGET, TREATMENT
from uplift.features import CATEGORICAL, feature_names
from uplift.models import MODELS

log = logging.getLogger("cv")


def main(folds: int, only: list[str] | None = None) -> None:
    out_path = ARTIFACTS_DIR / "cv.json"
    kinds = list(MODELS)
    rows = []
    if only:
        previous = json.loads(out_path.read_text("utf-8"))
        if previous["folds"] != folds:
            raise ValueError("число фолдов не совпадает с cv.json, пересчитайте все модели")
        rows = [r for r in previous["per_fold"] if r["model"] not in only]
        kinds = only

    table = pl.read_parquet(PROCESSED_DIR / "features.parquet")
    features = feature_names(table)
    df = table.to_pandas()
    strata = df[TREATMENT].astype(str) + df[TARGET].astype(str)

    splitter = StratifiedKFold(folds, shuffle=True, random_state=SEED)
    for fold, (fit_idx, test_idx) in enumerate(splitter.split(df, strata)):
        fit, test = df.iloc[fit_idx], df.iloc[test_idx]
        train, valid = train_test_split(
            fit, test_size=0.2, stratify=strata.iloc[fit_idx], random_state=SEED
        )
        args = (train[features], train[TARGET].to_numpy(), train[TREATMENT].to_numpy())
        eval_set = (valid[features], valid[TARGET].to_numpy(), valid[TREATMENT].to_numpy())
        y, t = test[TARGET].to_numpy(), test[TREATMENT].to_numpy()
        for kind in kinds:
            model = MODELS[kind](params=MODEL_PARAMS.get(kind), cat_features=CATEGORICAL)
            uplift = model.fit(*args, eval_set=eval_set).predict_uplift(test[features])
            rows.append(
                {
                    "fold": fold,
                    "model": kind,
                    "qini_auc": m.qini_auc_score(y, uplift, t),
                    "uplift@10": m.uplift_at_k(y, uplift, t, 0.1),
                    "uplift@30": m.uplift_at_k(y, uplift, t, 0.3),
                }
            )
            log.info("fold %d %s qini=%.4f", fold, kind, rows[-1]["qini_auc"])

    result = pd.DataFrame(rows).sort_values(["fold", "model"], kind="stable")
    summary = result.groupby("model")[["qini_auc", "uplift@10", "uplift@30"]].agg(["mean", "std"])
    # сколько раз модель была лучшей по Qini среди uplift-моделей на фолде
    uplift_only = result[result["model"] != "response"]
    wins = uplift_only.loc[uplift_only.groupby("fold")["qini_auc"].idxmax(), "model"].value_counts()
    log.info("\n%s\nпобеды по фолдам:\n%s", summary.round(4).to_string(), wins.to_string())

    out = {
        "folds": folds,
        "per_fold": result.to_dict("records"),
        "summary": {
            model: {
                metric: {"mean": float(g[metric].mean()), "std": float(g[metric].std())}
                for metric in ("qini_auc", "uplift@10", "uplift@30")
            }
            for model, g in result.groupby("model")
        },
        "wins": {k: int(v) for k, v in wins.items()},
    }
    out_path.write_text(json.dumps(out, indent=1, default=float), "utf-8")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument(
        "--only", nargs="+", choices=list(MODELS), help="досчитать только эти модели"
    )
    args = parser.parse_args()
    main(args.folds, args.only)
