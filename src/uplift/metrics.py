"""Метрики качества uplift-моделей.

Реализации совпадают по определению с scikit-uplift (это проверяется в тестах),
но не зависят от него: sklift давно не обновляется и использует удаленные в
новых версиях scikit-learn функции.

Обозначения: ``y`` бинарный отклик, ``uplift`` предсказанный эффект
(чем больше, тем выше клиент в списке), ``t`` флаг коммуникации (1 = получил SMS).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

ArrayLike = np.ndarray | pd.Series


@dataclass(frozen=True)
class _Cumulative:
    """Накопленные суммы по клиентам, отсортированным по убыванию uplift."""

    n_all: np.ndarray
    n_t: np.ndarray
    n_c: np.ndarray
    y_t: np.ndarray
    y_c: np.ndarray


def _as_arrays(y: ArrayLike, uplift: ArrayLike, t: ArrayLike) -> tuple[np.ndarray, ...]:
    y, uplift, t = np.asarray(y), np.asarray(uplift, dtype=float), np.asarray(t)
    if not (len(y) == len(uplift) == len(t)):
        raise ValueError("y, uplift и t должны быть одной длины")
    if not (np.isin(y, (0, 1)).all() and np.isin(t, (0, 1)).all()):
        raise ValueError("y и t должны быть бинарными")
    return y.astype(np.int64), uplift, t.astype(np.int64)


def _cumulative(y: np.ndarray, uplift: np.ndarray, t: np.ndarray) -> _Cumulative:
    order = np.argsort(uplift, kind="mergesort")[::-1]
    y, uplift, t = y[order], uplift[order], t[order]

    # точки кривой только там, где меняется значение uplift: при равных
    # прогнозах порядок клиентов произволен и не должен влиять на метрику
    thresholds = np.r_[np.flatnonzero(np.diff(uplift)), uplift.size - 1]

    n_t = np.cumsum(t)[thresholds]
    y_t = np.cumsum(y * t)[thresholds]
    y_c = np.cumsum(y * (1 - t))[thresholds]
    n_all = thresholds + 1
    return _Cumulative(n_all=n_all, n_t=n_t, n_c=n_all - n_t, y_t=y_t, y_c=y_c)


def _safe_div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a.astype(float)
    return np.divide(a, b, out=np.zeros_like(a), where=b != 0)


def _start_at_zero(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if x.size == 0 or x[0] != 0 or y[0] != 0:
        x, y = np.r_[0, x], np.r_[0.0, y]
    return x, y


def qini_curve(y: ArrayLike, uplift: ArrayLike, t: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Qini-кривая: число дополнительных откликов в топ-n (в масштабе группы treatment)."""
    c = _cumulative(*_as_arrays(y, uplift, t))
    values = c.y_t - c.y_c * _safe_div(c.n_t, c.n_c)
    return _start_at_zero(c.n_all, values)


def uplift_curve(y: ArrayLike, uplift: ArrayLike, t: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Uplift-кривая: (rate_t - rate_c) в топ-n, умноженный на n.

    Значение в точке n читается как ожидаемое число дополнительных покупателей,
    если отправить SMS n клиентам с наибольшим прогнозом.
    """
    c = _cumulative(*_as_arrays(y, uplift, t))
    values = (_safe_div(c.y_t, c.n_t) - _safe_div(c.y_c, c.n_c)) * c.n_all
    return _start_at_zero(c.n_all, values)


def perfect_qini_curve(y: ArrayLike, t: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Qini-кривая идеального ранжирования с учетом отрицательного эффекта."""
    y, t = np.asarray(y), np.asarray(t)
    return qini_curve(y, y * t - y * (1 - t), t)


def perfect_uplift_curve(y: ArrayLike, t: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Uplift-кривая идеального ранжирования."""
    y, t = np.asarray(y), np.asarray(t)
    control_responders = np.sum((y == 1) & (t == 0))
    treated_non_responders = np.sum((y == 0) & (t == 1))
    summand = y if control_responders > treated_non_responders else t
    return uplift_curve(y, 2 * (y == t) + summand, t)


def _normalized_auc(
    actual: tuple[np.ndarray, np.ndarray], perfect: tuple[np.ndarray, np.ndarray]
) -> float:
    """Площадь между кривой и диагональью случайного выбора, деленная на ту же площадь у идеала."""
    x_p, y_p = perfect
    baseline = np.trapezoid([0, y_p[-1]], [0, x_p[-1]])
    return float(
        (np.trapezoid(actual[1], actual[0]) - baseline) / (np.trapezoid(y_p, x_p) - baseline)
    )


def qini_auc_score(y: ArrayLike, uplift: ArrayLike, t: ArrayLike) -> float:
    """Нормированная площадь под Qini-кривой: 0 = случайный выбор, 1 = идеал."""
    return _normalized_auc(qini_curve(y, uplift, t), perfect_qini_curve(y, t))


def uplift_auc_score(y: ArrayLike, uplift: ArrayLike, t: ArrayLike) -> float:
    """Нормированная площадь под uplift-кривой."""
    return _normalized_auc(uplift_curve(y, uplift, t), perfect_uplift_curve(y, t))


def uplift_at_k(y: ArrayLike, uplift: ArrayLike, t: ArrayLike, k: float = 0.3) -> float:
    """Разница конверсий treatment и control среди топ-k доли клиентов по прогнозу."""
    if not 0 < k < 1:
        raise ValueError("k должно быть в интервале (0, 1)")
    y, uplift, t = _as_arrays(y, uplift, t)
    top = np.argsort(uplift, kind="mergesort")[::-1][: int(len(y) * k)]
    y_top, t_top = y[top], t[top]
    return float(y_top[t_top == 1].mean() - y_top[t_top == 0].mean())


def uplift_by_bins(y: ArrayLike, uplift: ArrayLike, t: ArrayLike, bins: int = 10) -> pd.DataFrame:
    """Фактический uplift в каждом бине прогноза (бин 1 = самые высокие прогнозы).

    Хорошая модель дает монотонно убывающий фактический uplift по бинам.
    Стандартная ошибка считается как для разности двух долей.
    """
    y, uplift, t = _as_arrays(y, uplift, t)
    order = np.argsort(uplift, kind="mergesort")[::-1]
    rows = []
    for i, idx in enumerate(np.array_split(order, bins), start=1):
        yt, yc = y[idx][t[idx] == 1], y[idx][t[idx] == 0]
        rate_t, rate_c = yt.mean(), yc.mean()
        se = np.sqrt(rate_t * (1 - rate_t) / len(yt) + rate_c * (1 - rate_c) / len(yc))
        rows.append(
            {
                "bin": i,
                "n_t": len(yt),
                "n_c": len(yc),
                "rate_t": rate_t,
                "rate_c": rate_c,
                "uplift": rate_t - rate_c,
                "se": se,
                "pred_uplift": uplift[idx].mean(),
            }
        )
    return pd.DataFrame(rows)


def average_treatment_effect(y: ArrayLike, t: ArrayLike) -> tuple[float, float]:
    """Средний эффект коммуникации и его стандартная ошибка."""
    y, t = np.asarray(y), np.asarray(t)
    yt, yc = y[t == 1], y[t == 0]
    ate = yt.mean() - yc.mean()
    se = np.sqrt(yt.var(ddof=1) / len(yt) + yc.var(ddof=1) / len(yc))
    return float(ate), float(se)


Metric = Callable[[np.ndarray, np.ndarray, np.ndarray], float]


def bootstrap(
    metric: Metric,
    y: ArrayLike,
    t: ArrayLike,
    scores: Mapping[str, ArrayLike],
    n_boot: int = 300,
    seed: int = 0,
) -> pd.DataFrame:
    """Значения метрики на бутстрэп-выборках, по столбцу на модель.

    Все модели оцениваются на одних и тех же выборках, поэтому разности
    столбцов дают парный бутстрэп для сравнения моделей между собой.
    Выборка стратифицирована по группе, чтобы доля SMS не прыгала.
    """
    y, t = np.asarray(y), np.asarray(t)
    scores = {name: np.asarray(s, dtype=float) for name, s in scores.items()}
    rng = np.random.default_rng(seed)
    idx_t, idx_c = np.flatnonzero(t == 1), np.flatnonzero(t == 0)
    rows = []
    for _ in range(n_boot):
        idx = np.r_[rng.choice(idx_t, idx_t.size), rng.choice(idx_c, idx_c.size)]
        rows.append({name: metric(y[idx], s[idx], t[idx]) for name, s in scores.items()})
    return pd.DataFrame(rows)


def downsample_curve(
    x: np.ndarray, y: np.ndarray, n_points: int = 201
) -> tuple[np.ndarray, np.ndarray]:
    """Значения кривой в равномерной сетке по доле базы от 0 до 1 (для графиков и API)."""
    grid = np.linspace(0, 1, n_points)
    return grid, np.interp(grid * x[-1], x, y)
