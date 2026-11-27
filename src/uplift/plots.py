"""Графики для ноутбуков (matplotlib). Цвета моделей те же, что на странице проекта."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.ticker import PercentFormatter

from uplift.models import TITLES

COLORS = {
    "s_learner": "#2a78d6",
    "response": "#eb6834",
    "t_learner": "#1baf7a",
    "class_transformation": "#eda100",
    "x_learner": "#e87ba4",
    "s_ensemble": "#6250d6",
    "random": "#898781",
}
INK_2, GRID = "#52514e", "#e1e0d9"


def style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#c3c2b7",
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.labelcolor": INK_2,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "axes.titleweight": "bold",
            "legend.frameon": False,
        }
    )


def qini(
    curves: Mapping[str, Mapping[str, Sequence[float]]],
    models: Sequence[str],
    best: str | None = None,
    ax: Axes | None = None,
) -> Axes:
    ax = ax or plt.subplots(figsize=(7, 4.5))[1]
    share = curves["share"]["value"]
    ax.plot(
        [0, 1],
        [0, curves["random"]["qini"][-1]],
        color=COLORS["random"],
        lw=1.2,
        label=TITLES["random"],
    )
    for k in models:
        ax.plot(
            share, curves[k]["qini"], color=COLORS[k], lw=2.6 if k == best else 1.8, label=TITLES[k]
        )
    ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, 1))
    ax.set(
        xlabel="Доля базы по убыванию прогноза",
        ylabel="Доп. покупки, % базы",
        title="Qini-кривые на test",
    )
    ax.legend(loc="upper left", fontsize=9)
    return ax


def bins(table: pd.DataFrame, model: str, ax: Axes | None = None) -> Axes:
    ax = ax or plt.subplots(figsize=(7, 4))[1]
    ax.bar(
        table["bin"],
        table["uplift"],
        width=0.6,
        color=COLORS.get(model, "#2a78d6"),
        yerr=1.96 * table["se"],
        ecolor="#898781",
        capsize=3,
    )
    ax.axhline(0, color="#c3c2b7", lw=1)
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.set_xticks(table["bin"])
    ax.set(
        xlabel="Дециль прогноза (1 = самый высокий)",
        ylabel="Фактический эффект",
        title=TITLES.get(model, model),
    )
    return ax


def balance(rows: pd.DataFrame, ax: Axes | None = None) -> Axes:
    rows = rows.sort_values("smd", key=np.abs)
    ax = ax or plt.subplots(figsize=(7, 0.32 * len(rows) + 1))[1]
    ax.barh(rows["label"], rows["smd"], color="#2a78d6", height=0.5)
    for x in (-0.1, 0.1):
        ax.axvline(x, color="#e34948", lw=1)
    ax.set(
        xlim=(-0.12, 0.12),
        xlabel="SMD между группами с SMS и без",
        title="Баланс признаков после рандомизации",
    )
    return ax
