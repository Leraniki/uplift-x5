"""Эксперименты по улучшению модели: признаки, параметры, бэггинг, ансамбли.

Все сравнения идут 5-fold кросс-валидацией на train+valid (160 тыс. клиентов),
test из train.py не используется вообще: иначе выбор лучшего варианта подгонялся бы
под test и итоговые цифры на нем были бы завышены. Внутри фолда 20% обучающей части
уходят на early stopping.

Прогнозы каждого фолда кэшируются в data/experiments, поэтому варианты можно
досчитывать по одному, а ансамбли собираются из готовых прогнозов без обучения.

    python scripts/experiments.py run s_base ct_base x_base
    python scripts/experiments.py report
"""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from sklearn.model_selection import StratifiedKFold, train_test_split

from uplift import evaluation
from uplift import metrics as m
from uplift.config import ARTIFACTS_DIR, DATA_DIR, ID, PROCESSED_DIR, SEED, TARGET, TREATMENT
from uplift.features import CATEGORICAL, feature_names
from uplift.models import REGISTRY

log = logging.getLogger("experiments")

CACHE_DIR = DATA_DIR / "experiments"
FOLDS = 5


@dataclass(frozen=True)
class Variant:
    kind: str
    features: str = "base"
    params: dict[str, Any] = field(default_factory=dict)
    seeds: int = 1
    #: оставить столько признаков, важнейших для class transformation на обучающей части фолда
    select: int = 0


VARIANTS: dict[str, Variant] = {
    "s_base": Variant("s_learner"),
    "ct_base": Variant("class_transformation"),
    "x_base": Variant("x_learner"),
    "t_base": Variant("t_learner"),
    "dr_base": Variant("dr_learner"),
    # новые признаки
    "s_ext": Variant("s_learner", "ext"),
    "ct_ext": Variant("class_transformation", "ext"),
    "x_ext": Variant("x_learner", "ext"),
    "s_prod": Variant("s_learner", "prod"),
    "ct_prod": Variant("class_transformation", "prod"),
    "s_ext_prod": Variant("s_learner", "ext_prod"),
    "ct_ext_prod": Variant("class_transformation", "ext_prod"),
    "x_ext_prod": Variant("x_learner", "ext_prod"),
    # S-learner: сильнее штраф за сплиты без флага SMS, чтобы бустинг не игнорировал флаг
    "s_tw3": Variant("s_learner", params={"feature_weights": {"treatment": 3}}),
    # class transformation: медленнее и с большей регуляризацией, сигнал слабый
    "ct_slow": Variant("class_transformation", params={"learning_rate": 0.01, "iterations": 6000}),
    "ct_reg": Variant("class_transformation", params={"depth": 4, "l2_leaf_reg": 10}),
    # бэггинг по seed: среднее нескольких моделей снижает дисперсию прогноза
    "ct_bag5": Variant("class_transformation", seeds=5),
    "s_bag3": Variant("s_learner", seeds=3),
    # отбор признаков: слабый сигнал uplift тонет в шумных признаках
    "s_sel15": Variant("s_learner", select=15),
    "s_sel25": Variant("s_learner", select=25),
    "ct_sel15": Variant("class_transformation", select=15),
    "x_sel15": Variant("x_learner", select=15),
    "s_ext_prod_sel20": Variant("s_learner", "ext_prod", select=20),
    "s_prod_sel20": Variant("s_learner", "prod", select=20),
    "s_prod_sel25": Variant("s_learner", "prod", select=25),
    "s_sel20": Variant("s_learner", select=20),
    "s_sel30": Variant("s_learner", select=30),
    "x_sel25": Variant("x_learner", select=25),
    "ct_sel25": Variant("class_transformation", select=25),
    "x_prod": Variant("x_learner", "prod"),
    "s_prod_bag3": Variant("s_learner", "prod", seeds=3),
    # итоговая модель: то же, что ens_s_sel_base_raw, но одной моделью из models.py
    "s_ensemble": Variant("s_ensemble"),
}

# ансамбли: среднее рангов прогнозов внутри фолда
ENSEMBLES: dict[str, list[str]] = {
    "ens_base": ["s_base", "ct_base", "x_base"],
    "ens_s": ["s_base", "s_prod", "s_sel15"],
    "ens_prod": ["s_prod", "ct_prod", "x_base"],
    "ens_wide": ["s_base", "s_prod", "s_sel15", "ct_prod", "ct_sel15", "x_base"],
    # S-learner на разных наборах признаков: отбор без выбора одного удачного k
    "ens_s_sel": ["s_sel20", "s_sel25", "s_sel30"],
    "ens_s_sel_base": ["s_base", "s_sel20", "s_sel25", "s_sel30"],
    "ens_s_all": ["s_base", "s_prod", "s_sel15", "s_sel20", "s_sel25", "s_sel30"],
    "ens_s_sel_x": ["s_sel20", "s_sel25", "s_sel30", "x_base"],
}


def load_dev() -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """train+valid из основного разбиения и наборы признаков."""
    table = pl.read_parquet(PROCESSED_DIR / "features.parquet")
    sets = {"base": feature_names(table)}
    groups = {}
    for group in ("extra", "products"):
        path = PROCESSED_DIR / f"features_{group}.parquet"
        if path.exists():
            extra = pl.read_parquet(path)
            table = table.join(extra, on=ID, how="left").sort(ID)
            groups[group] = [c for c in extra.columns if c != ID]
    if "extra" in groups:
        sets["ext"] = sets["base"] + groups["extra"]
    if "products" in groups:
        sets["prod"] = sets["base"] + groups["products"]
        sets["ext_prod"] = sets.get("ext", sets["base"]) + groups["products"]
    parts = evaluation.holdout_split(table.to_pandas())
    dev = pd.concat([parts["train"], parts["valid"]]).sort_values(ID).reset_index(drop=True)
    return dev, sets


def folds(dev: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    splitter = StratifiedKFold(FOLDS, shuffle=True, random_state=SEED)
    return list(splitter.split(dev, evaluation.strata(dev)))


def fit_predict(
    variant: Variant,
    train: pd.DataFrame,
    valid: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
) -> np.ndarray:
    def xyt(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        return df[features], df[TARGET].to_numpy(), df[TREATMENT].to_numpy()

    if variant.select:
        # отбор внутри фолда, по той же обучающей части: оценка на test-части фолда честная
        selector = REGISTRY["class_transformation"](cat_features=CATEGORICAL)
        selector.fit(*xyt(train), eval_set=xyt(valid))
        importance = selector.models["model"].get_feature_importance()
        features = [features[i] for i in np.argsort(-importance)[: variant.select]]

    preds = []
    for i in range(variant.seeds):
        params = {**variant.params, "random_seed": SEED + i}
        model = REGISTRY[variant.kind](params=params, cat_features=CATEGORICAL)
        model.fit(*xyt(train), eval_set=xyt(valid))
        preds.append(model.predict_uplift(test[features]))
    return np.mean(preds, axis=0)


def run(names: list[str]) -> None:
    dev, sets = load_dev()
    split = folds(dev)
    s = evaluation.strata(dev)
    for name in names:
        variant = VARIANTS[name]
        out_dir = CACHE_DIR / name
        out_dir.mkdir(parents=True, exist_ok=True)
        for k, (fit_idx, test_idx) in enumerate(split):
            path = out_dir / f"fold{k}.npy"
            if path.exists():
                continue
            fit = dev.iloc[fit_idx]
            train, valid = train_test_split(
                fit, test_size=0.2, stratify=s.iloc[fit_idx], random_state=SEED
            )
            start = time.time()
            test = dev.iloc[test_idx]
            uplift = fit_predict(variant, train, valid, test, sets[variant.features])
            np.save(path, uplift)
            qini = m.qini_auc_score(test[TARGET].to_numpy(), uplift, test[TREATMENT].to_numpy())
            log.info("%s fold %d qini=%.4f (%.0f с)", name, k, qini, time.time() - start)


def _rank(x: np.ndarray) -> np.ndarray:
    return pd.Series(x).rank(pct=True).to_numpy()


def report(reference: str) -> pd.DataFrame:
    dev, _ = load_dev()
    split = folds(dev)
    preds: dict[str, list[np.ndarray]] = {}
    for name in VARIANTS:
        paths = [CACHE_DIR / name / f"fold{k}.npy" for k in range(FOLDS)]
        if all(p.exists() for p in paths):
            preds[name] = [np.load(p) for p in paths]
    for name, members in ENSEMBLES.items():
        if all(mem in preds for mem in members):
            preds[name] = [
                np.mean([_rank(preds[mem][k]) for mem in members], axis=0) for k in range(FOLDS)
            ]
            # среднее самих прогнозов: все модели оценивают эффект в долях, шкала общая
            preds[f"{name}_raw"] = [
                np.mean([preds[mem][k] for mem in members], axis=0) for k in range(FOLDS)
            ]

    rows = []
    for name, by_fold in preds.items():
        for k, (_, test_idx) in enumerate(split):
            y, t = dev[TARGET].to_numpy()[test_idx], dev[TREATMENT].to_numpy()[test_idx]
            rows.append(
                {
                    "variant": name,
                    "fold": k,
                    "qini": m.qini_auc_score(y, by_fold[k], t),
                    "uplift@10": m.uplift_at_k(y, by_fold[k], t, 0.1),
                    "uplift@30": m.uplift_at_k(y, by_fold[k], t, 0.3),
                }
            )
    result = pd.DataFrame(rows)
    # Qini по всем 160 тыс. клиентам сразу: прогнозы фолдов переводятся в ранги внутри фолда,
    # чтобы разные модели фолдов были в одной шкале. Шум меньше, чем у среднего по фолдам
    order = np.concatenate([idx for _, idx in split])
    y_all, t_all = dev[TARGET].to_numpy()[order], dev[TREATMENT].to_numpy()[order]
    oof = {name: np.concatenate([_rank(p) for p in by_fold]) for name, by_fold in preds.items()}
    pooled = {name: m.qini_auc_score(y_all, s, t_all) for name, s in oof.items()}
    # парный бутстрэп по клиентам: доля выборок, где вариант лучше эталона
    boot = m.bootstrap(m.qini_auc_score, y_all, t_all, oof, n_boot=200, seed=SEED)
    p_better = (
        boot.gt(boot[reference], axis=0).mean() if reference in boot else boot.iloc[0] * np.nan
    )
    wide = result.pivot_table(index="fold", columns="variant", values="qini")
    diff = wide.sub(wide[reference], axis=0) if reference in wide else wide * np.nan
    table = pd.DataFrame(
        {
            "qini_pooled": pd.Series(pooled),
            "p_better": p_better,
            "qini": wide.mean(),
            "qini_std": wide.std(),
            f"diff_vs_{reference}": diff.mean(),
            "diff_std": diff.std(),
            "folds_better": (diff > 0).sum(),
            "uplift@10": result.groupby("variant")["uplift@10"].mean(),
            "uplift@30": result.groupby("variant")["uplift@30"].mean(),
        }
    ).sort_values("qini", ascending=False)
    log.info("\n%s", table.round(4).to_string())
    table.to_csv(ARTIFACTS_DIR / "experiments.csv")
    return table


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    run_p = sub.add_parser("run")
    run_p.add_argument("names", nargs="+", choices=list(VARIANTS))
    rep_p = sub.add_parser("report")
    rep_p.add_argument("--reference", default="s_base")
    args = parser.parse_args()
    if args.cmd == "run":
        run(args.names)
    else:
        report(args.reference)
