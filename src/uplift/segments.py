"""Интерпретация: типы клиентов, портреты децилей, правила "кому слать".

Все выводы проверяются на фактических откликах отложенной выборки:
прогноз модели только делит клиентов на группы, а эффект в группе
считается как разность конверсий получивших и не получивших SMS.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor

from uplift.features import LABELS

SEGMENTS = {
    "persuadable": "Убеждаемые",
    "sure_thing": "Купят и так",
    "lost_cause": "Безнадежные",
    "sleeping_dog": "Не беспокоить",
}


def _effect(y: np.ndarray, t: np.ndarray) -> dict[str, float]:
    yt, yc = y[t == 1], y[t == 0]
    rate_t, rate_c = yt.mean(), yc.mean()
    se = np.sqrt(rate_t * (1 - rate_t) / len(yt) + rate_c * (1 - rate_c) / len(yc))
    return {"rate_t": rate_t, "rate_c": rate_c, "uplift": rate_t - rate_c, "se": se}


def assign_segments(
    uplift: np.ndarray, p_control: np.ndarray, top_share: float = 0.3
) -> np.ndarray:
    """Четыре типа клиентов по прогнозу.

    Убеждаемые: верхние ``top_share`` по uplift. Не беспокоить: прогноз эффекта
    отрицательный. Остальные делятся по вероятности купить без SMS.
    """
    threshold = np.quantile(uplift, 1 - top_share)
    return np.select(
        [uplift >= threshold, uplift < 0, p_control >= 0.5],
        ["persuadable", "sleeping_dog", "sure_thing"],
        default="lost_cause",
    )


def segment_table(
    segments: np.ndarray, y: np.ndarray, t: np.ndarray, uplift: np.ndarray, p_control: np.ndarray
) -> pd.DataFrame:
    rows = []
    for key, title in SEGMENTS.items():
        mask = segments == key
        if mask.sum() == 0:
            continue
        rows.append(
            {
                "segment": key,
                "title": title,
                "n": int(mask.sum()),
                "share": mask.mean(),
                "pred_uplift": uplift[mask].mean(),
                "pred_p_control": p_control[mask].mean(),
                **_effect(y[mask], t[mask]),
            }
        )
    return pd.DataFrame(rows)


def decile_portrait(
    X: pd.DataFrame, y: np.ndarray, t: np.ndarray, uplift: np.ndarray, features: list[str]
) -> pd.DataFrame:
    """Средние значения признаков и фактический эффект по децилям прогноза (1 = лучший)."""
    order = np.argsort(-uplift, kind="mergesort")
    rows = []
    for i, idx in enumerate(np.array_split(order, 10), start=1):
        row = {"decile": i, "pred_uplift": uplift[idx].mean(), **_effect(y[idx], t[idx])}
        row.update(X.iloc[idx][features].mean(numeric_only=True).to_dict())
        rows.append(row)
    return pd.DataFrame(rows)


def _numeric(X: pd.DataFrame) -> pd.DataFrame:
    return pd.get_dummies(X, columns=["gender"], dtype=float).astype(float)


def _feature_text(name: str) -> tuple[str, bool]:
    """Подпись признака; для one-hot пола возвращает признак-флаг."""
    if name.startswith("gender_"):
        value = {"F": "женский", "M": "мужской", "U": "не указан"}[name.split("_", 1)[1]]
        return f"Пол {value}", True
    return LABELS.get(name, name), name == "has_redeemed"


def _condition(name: str, threshold: float, left: bool, with_missing: bool = False) -> str:
    label, is_flag = _feature_text(name)
    if is_flag:
        return f"{label}: {'нет' if left else 'да'}"
    if name.endswith("_share"):
        value = f"{threshold:.1%}"
    elif abs(threshold) < 10:
        value = f"{threshold:.3g}"
    else:
        value = f"{threshold:,.1f}".removesuffix(".0").replace(",", " ")
    value = value.replace(".", ",")  # русская запись дробей
    text = f"{label} {'<=' if left else '>'} {value}"
    return f"{text} или нет данных" if with_missing else text


def surrogate_rules(
    X_fit: pd.DataFrame,
    uplift_fit: np.ndarray,
    X_eval: pd.DataFrame,
    y_eval: np.ndarray,
    t_eval: np.ndarray,
    max_depth: int = 3,
    min_leaf_share: float = 0.05,
    seed: int = 0,
) -> list[dict]:
    """Неглубокое дерево, приближающее прогноз uplift: понятные правила отбора.

    Дерево обучается на одной выборке, а эффект в листьях проверяется на другой,
    чтобы правила не подгонялись под шум.
    """
    Xf = _numeric(X_fit)
    Xe = _numeric(X_eval).reindex(columns=Xf.columns, fill_value=0)
    tree = DecisionTreeRegressor(
        max_depth=max_depth, min_samples_leaf=min_leaf_share, random_state=seed
    ).fit(Xf, uplift_fit)
    leaf_eval = tree.apply(Xe)
    t_ = tree.tree_

    def walk(node: int, path: list[str]) -> list[dict]:
        if t_.children_left[node] == -1:
            mask = leaf_eval == node
            return [
                {
                    "rules": path,
                    "n": int(mask.sum()),
                    "share": float(mask.mean()),
                    "pred_uplift": float(t_.value[node][0][0]),
                    **_effect(y_eval[mask], t_eval[mask]),
                }
            ]
        name, thr = Xf.columns[t_.feature[node]], t_.threshold[node]
        # пропуски дерево отправляет в одну из веток, это надо отразить в тексте правила
        has_nan = bool(Xf[name].isna().any())
        nan_left = has_nan and bool(t_.missing_go_to_left[node])
        nan_right = has_nan and not nan_left
        return walk(t_.children_left[node], [*path, _condition(name, thr, True, nan_left)]) + walk(
            t_.children_right[node], [*path, _condition(name, thr, False, nan_right)]
        )

    leaves = walk(0, [])
    return sorted(leaves, key=lambda leaf: -leaf["pred_uplift"])


def shap_importance(shap: np.ndarray, X: pd.DataFrame, top: int = 15) -> pd.DataFrame:
    """Средний модуль SHAP-вклада в uplift и направление связи с признаком."""
    rows = []
    for j, name in enumerate(X.columns):
        values = pd.to_numeric(X[name], errors="coerce") if name != "gender" else None
        direction = None
        if values is not None and values.notna().sum() > 10:
            ok = values.notna().to_numpy()
            x, s = values[ok].astype(float).to_numpy(), shap[ok, j]
            if x.std() > 0 and s.std() > 0:
                direction = float(np.corrcoef(x, s)[0, 1])
        rows.append(
            {
                "feature": name,
                "label": LABELS.get(name, name),
                "mean_abs_shap": float(np.abs(shap[:, j]).mean()),
                "direction": direction,
            }
        )
    return pd.DataFrame(rows).nlargest(top, "mean_abs_shap").reset_index(drop=True)
