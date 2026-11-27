"""Сравнение моделей на отложенной выборке: метрики с интервалами, кривые, бины."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from uplift import metrics as m
from uplift.config import SEED, TARGET, TREATMENT

K_VALUES = (0.1, 0.2, 0.3)


def strata(df: pd.DataFrame) -> pd.Series:
    """Страты группа x отклик для стратифицированных разбиений."""
    return df[TREATMENT].astype(str) + df[TARGET].astype(str)


def holdout_split(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """60/20/20 со стратификацией по группе и отклику."""
    s = strata(df)
    train, rest = train_test_split(df, test_size=0.4, stratify=s, random_state=SEED)
    valid, test = train_test_split(
        rest, test_size=0.5, stratify=s.loc[rest.index], random_state=SEED
    )
    return {"train": train, "valid": valid, "test": test}


def _metric_fns() -> dict[str, m.Metric]:
    fns: dict[str, m.Metric] = {"qini_auc": m.qini_auc_score, "uplift_auc": m.uplift_auc_score}
    for k in K_VALUES:
        fns[f"uplift@{int(k * 100)}"] = lambda y, u, t, k=k: m.uplift_at_k(y, u, t, k)
    return fns


def compare(
    y: np.ndarray,
    t: np.ndarray,
    scores: Mapping[str, np.ndarray],
    reference: str = "response",
    n_boot: int = 300,
    seed: int = 0,
) -> pd.DataFrame:
    """Таблица: модель x метрика, с 95% интервалами и парным сравнением с ``reference``.

    ``p_better`` для метрики: доля бутстрэп-выборок, где модель лучше ``reference``.
    """
    rows = []
    for metric_name, fn in _metric_fns().items():
        boot = m.bootstrap(fn, y, t, scores, n_boot=n_boot, seed=seed)
        for name, score in scores.items():
            diff = boot[name] - boot[reference] if reference in boot else None
            rows.append(
                {
                    "model": name,
                    "metric": metric_name,
                    "value": fn(y, score, t),
                    "low": boot[name].quantile(0.025),
                    "high": boot[name].quantile(0.975),
                    "p_better": None if diff is None or name == reference else (diff > 0).mean(),
                }
            )
    return pd.DataFrame(rows)


def pairwise_better(
    y: np.ndarray,
    t: np.ndarray,
    scores: Mapping[str, np.ndarray],
    n_boot: int = 300,
    seed: int = 0,
) -> pd.DataFrame:
    """Матрица P(строка лучше столбца) по Qini AUC на парном бутстрэпе."""
    boot = m.bootstrap(m.qini_auc_score, y, t, scores, n_boot=n_boot, seed=seed)
    names = list(scores)
    return pd.DataFrame(
        [[(boot[a] > boot[b]).mean() for b in names] for a in names], index=names, columns=names
    )


def curves(
    y: np.ndarray, t: np.ndarray, scores: Mapping[str, np.ndarray], n_points: int = 201
) -> dict[str, dict[str, list[float]]]:
    """Qini и uplift-кривые по сетке долей базы, плюс идеальная модель.

    Uplift-кривая нормирована на размер выборки: значение в точке s равно
    доле дополнительных покупателей от всей базы при рассылке топ-s клиентам.
    """
    n = len(y)
    out: dict[str, dict[str, list[float]]] = {}
    share = None
    for name, score in scores.items():
        share, qini = m.downsample_curve(*m.qini_curve(y, score, t), n_points)
        _, upl = m.downsample_curve(*m.uplift_curve(y, score, t), n_points)
        out[name] = {"qini": (qini / n).tolist(), "uplift": (upl / n).tolist()}
    _, perfect = m.downsample_curve(*m.perfect_qini_curve(y, t), n_points)
    out["perfect"] = {"qini": (perfect / n).tolist()}
    out["share"] = {"value": share.tolist()}
    return out


def bins(
    y: np.ndarray, t: np.ndarray, scores: Mapping[str, np.ndarray], n_bins: int = 10
) -> dict[str, list[dict]]:
    return {
        name: m.uplift_by_bins(y, s, t, n_bins).to_dict("records") for name, s in scores.items()
    }
