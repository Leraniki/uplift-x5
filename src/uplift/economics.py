"""Экономика SMS-кампании по uplift-кривой.

Зависит только от numpy: используется и при обучении, и в API.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class CampaignParams:
    """Допущения о кампании. Значения по умолчанию ориентировочные, их меняют в интерфейсе."""

    base_size: int = 100_000
    sms_cost: float = 2.5
    """Цена одного SMS, руб."""
    buyer_value: float = 125.0
    """Маржа с одного дополнительного покупателя, руб. (средний чек ~500 руб. x маржа 25%)."""


@dataclass(frozen=True)
class CampaignResult:
    share: float
    n_sms: int
    extra_buyers: float
    cost: float
    revenue: float
    profit: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def evaluate(
    share_grid: np.ndarray, uplift_share: np.ndarray, share: float, params: CampaignParams
) -> CampaignResult:
    """Результат рассылки доле ``share`` клиентов с наибольшим прогнозом.

    ``uplift_share``: uplift-кривая, нормированная на размер выборки (см. ``evaluation.curves``),
    то есть доля дополнительных покупателей от всей базы.
    """
    extra = float(np.interp(share, share_grid, uplift_share)) * params.base_size
    n_sms = round(share * params.base_size)
    cost = n_sms * params.sms_cost
    revenue = extra * params.buyer_value
    return CampaignResult(share, n_sms, extra, cost, revenue, revenue - cost)


def profit_curve(
    share_grid: np.ndarray, uplift_share: np.ndarray, params: CampaignParams
) -> np.ndarray:
    return params.base_size * (
        np.asarray(uplift_share) * params.buyer_value - np.asarray(share_grid) * params.sms_cost
    )


def optimal_share(
    share_grid: np.ndarray, uplift_share: np.ndarray, params: CampaignParams
) -> float:
    """Доля базы, при которой прибыль максимальна."""
    return float(share_grid[int(np.argmax(profit_curve(share_grid, uplift_share, params)))])
