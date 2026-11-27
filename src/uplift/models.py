"""Uplift-модели на CatBoost.

Все модели имеют один интерфейс: ``fit(X, y, t, eval_set)`` и ``predict_uplift(X)``.
``eval_set = (X, y, t)`` используется только для early stopping базовых моделей.
Модель отклика тоже реализует этот интерфейс, но ранжирует по P(покупка | SMS),
а не по эффекту: это точка сравнения "как делают без uplift".
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from catboost import CatBoost, CatBoostClassifier, CatBoostRegressor, Pool

from uplift.config import SEED

EvalSet = tuple[pd.DataFrame, np.ndarray, np.ndarray] | None

DEFAULT_PARAMS: dict[str, Any] = {
    "iterations": 3000,
    "learning_rate": 0.03,
    "depth": 6,
    "l2_leaf_reg": 3,
    "early_stopping_rounds": 200,
    "random_seed": SEED,
    "verbose": False,
    "allow_writing_files": False,
    "thread_count": -1,
}


class UpliftModel(ABC):
    """База: хранит параметры CatBoost, обученные модели и умеет их сохранять."""

    kind: ClassVar[str]
    #: модель умеет давать P(покупка | SMS) и P(покупка | без SMS)
    has_outcomes: ClassVar[bool] = False

    def __init__(self, params: dict[str, Any] | None = None, cat_features: list[str] | None = None):
        self.params = {**DEFAULT_PARAMS, **(params or {})}
        self.cat_features = cat_features or []
        self.models: dict[str, CatBoost] = {}
        self.features: list[str] = []

    # обучение базовых моделей

    def _fit_one(
        self,
        name: str,
        estimator: type[CatBoost],
        X: pd.DataFrame,
        target: np.ndarray,
        eval_set: tuple[pd.DataFrame, np.ndarray] | None,
        **fit_kwargs: Any,
    ) -> CatBoost:
        cat = [c for c in self.cat_features if c in X.columns]
        model = estimator(**self.params, cat_features=cat)
        if eval_set is None or len(eval_set[0]) == 0:
            model.set_params(early_stopping_rounds=None)
            model.fit(X, target, **fit_kwargs)
        else:
            model.fit(X, target, eval_set=eval_set, use_best_model=True, **fit_kwargs)
        self.models[name] = model
        return model

    @staticmethod
    def _proba(model: CatBoost, X: pd.DataFrame) -> np.ndarray:
        return model.predict_proba(X)[:, 1]

    # интерфейс

    def fit(self, X: pd.DataFrame, y: np.ndarray, t: np.ndarray, eval_set: EvalSet = None):
        self.features = list(X.columns)
        self.models = {}
        self._fit(X, np.asarray(y), np.asarray(t), eval_set)
        return self

    @abstractmethod
    def _fit(self, X: pd.DataFrame, y: np.ndarray, t: np.ndarray, eval_set: EvalSet) -> None: ...

    @abstractmethod
    def predict_uplift(self, X: pd.DataFrame) -> np.ndarray: ...

    def predict_outcomes(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """P(покупка | SMS), P(покупка | без SMS)."""
        raise NotImplementedError(f"{self.kind} не оценивает отклики по отдельности")

    @property
    def best_iterations(self) -> dict[str, int]:
        """Число деревьев в каждой базовой модели (после ранней остановки)."""
        return {name: m.tree_count_ for name, m in self.models.items()}

    # сохранение

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        for name, model in self.models.items():
            model.save_model(str(path / f"{name}.cbm"))
        meta = {
            "kind": self.kind,
            "features": self.features,
            "cat_features": self.cat_features,
            "models": {name: type(m).__name__ for name, m in self.models.items()},
            **self._extra_state(),
        }
        (path / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), "utf-8")

    def _extra_state(self) -> dict[str, Any]:
        """Дополнительные поля для meta.json, кроме базовых моделей."""
        return {}

    def _load_extra_state(self, meta: dict[str, Any]) -> None:  # noqa: B027
        """Восстанавливает то, что сохранил ``_extra_state``."""

    @staticmethod
    def load(path: Path) -> UpliftModel:
        meta = json.loads((path / "meta.json").read_text("utf-8"))
        model = REGISTRY[meta["kind"]](cat_features=meta["cat_features"])
        model.features = meta["features"]
        estimators = {
            "CatBoostClassifier": CatBoostClassifier,
            "CatBoostRegressor": CatBoostRegressor,
        }
        for name, cls_name in meta["models"].items():
            est = estimators[cls_name]()
            est.load_model(str(path / f"{name}.cbm"))
            model.models[name] = est
        model._load_extra_state(meta)
        return model


def _split_eval(eval_set: EvalSet, group: int) -> tuple[pd.DataFrame, np.ndarray] | None:
    if eval_set is None:
        return None
    X, y, t = eval_set
    mask = np.asarray(t) == group
    return X[mask], np.asarray(y)[mask]


class ResponseModel(UpliftModel):
    """Классическая модель отклика: P(покупка) у получивших SMS. Не uplift, точка сравнения."""

    kind = "response"

    def _fit(self, X, y, t, eval_set):
        self._fit_one("treated", CatBoostClassifier, X[t == 1], y[t == 1], _split_eval(eval_set, 1))

    def predict_uplift(self, X):
        return self._proba(self.models["treated"], X[self.features])


class SLearner(UpliftModel):
    """Одна модель с флагом SMS как признаком; эффект = P(y | x, t=1) - P(y | x, t=0).

    Слабое место: бустинг может почти не использовать флаг, если его вклад мал
    по сравнению с остальными признаками, и тогда uplift сжимается к нулю.
    """

    kind = "s_learner"
    has_outcomes = True

    def _fit(self, X, y, t, eval_set):
        ev = None
        if eval_set is not None:
            ev = (eval_set[0].assign(treatment=eval_set[2]), eval_set[1])
        self._fit_one("model", CatBoostClassifier, X.assign(treatment=t), y, ev)

    def predict_outcomes(self, X):
        X = X[self.features]
        m = self.models["model"]
        return self._proba(m, X.assign(treatment=1)), self._proba(m, X.assign(treatment=0))

    def predict_uplift(self, X):
        p_t, p_c = self.predict_outcomes(X)
        return p_t - p_c


class TLearner(UpliftModel):
    """Две независимые модели для групп с SMS и без; эффект = разность их прогнозов."""

    kind = "t_learner"
    has_outcomes = True

    def _fit(self, X, y, t, eval_set):
        self._fit_one("treated", CatBoostClassifier, X[t == 1], y[t == 1], _split_eval(eval_set, 1))
        self._fit_one("control", CatBoostClassifier, X[t == 0], y[t == 0], _split_eval(eval_set, 0))

    def predict_outcomes(self, X):
        X = X[self.features]
        return self._proba(self.models["treated"], X), self._proba(self.models["control"], X)

    def predict_uplift(self, X):
        p_t, p_c = self.predict_outcomes(X)
        return p_t - p_c


class ClassTransformation(UpliftModel):
    """Трансформация классов (Jaskowski, Jaroszewicz, 2012).

    Новый класс z = 1, если (SMS и покупка) или (без SMS и без покупки).
    При доле SMS p = 0.5 выполняется uplift = 2 P(z=1 | x) - 1.
    При p != 0.5 объекты взвешиваются так, чтобы группы весили поровну.
    """

    kind = "class_transformation"

    def _z(self, y: np.ndarray, t: np.ndarray) -> np.ndarray:
        return (y == t).astype(int)

    @staticmethod
    def _weights(t: np.ndarray) -> np.ndarray:
        p = t.mean()
        return np.where(t == 1, 0.5 / p, 0.5 / (1 - p))

    def _fit(self, X, y, t, eval_set):
        ev = None
        if eval_set is not None:
            Xe, ye, te = eval_set
            ev = (Xe, self._z(np.asarray(ye), np.asarray(te)))
        self._fit_one(
            "model", CatBoostClassifier, X, self._z(y, t), ev, sample_weight=self._weights(t)
        )

    def predict_uplift(self, X):
        return 2 * self._proba(self.models["model"], X[self.features]) - 1


class XLearner(UpliftModel):
    """X-learner (Künzel et al., 2019).

    1. Модели отклика mu1 (SMS) и mu0 (без SMS), как в T-learner.
    2. Вмененные эффекты: D1 = y - mu0(x) у получивших SMS, D0 = mu1(x) - y у остальных.
    3. Регрессии tau1 на D1 и tau0 на D0.
    4. Эффект = g * tau0(x) + (1 - g) * tau1(x), g = доля SMS (в RCT константа).
    """

    kind = "x_learner"
    has_outcomes = True

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.propensity = 0.5

    def _fit(self, X, y, t, eval_set):
        Xt, yt, Xc, yc = X[t == 1], y[t == 1], X[t == 0], y[t == 0]
        mu1 = self._fit_one("mu_treated", CatBoostClassifier, Xt, yt, _split_eval(eval_set, 1))
        mu0 = self._fit_one("mu_control", CatBoostClassifier, Xc, yc, _split_eval(eval_set, 0))
        self.propensity = float(t.mean())

        def imputed(Xg: pd.DataFrame, yg: np.ndarray, group: int) -> np.ndarray:
            if group == 1:
                return yg - self._proba(mu0, Xg)
            return self._proba(mu1, Xg) - yg

        ev1 = ev0 = None
        if eval_set is not None:
            (Xe1, ye1), (Xe0, ye0) = _split_eval(eval_set, 1), _split_eval(eval_set, 0)
            ev1, ev0 = (Xe1, imputed(Xe1, ye1, 1)), (Xe0, imputed(Xe0, ye0, 0))
        self._fit_one("tau_treated", CatBoostRegressor, Xt, imputed(Xt, yt, 1), ev1)
        self._fit_one("tau_control", CatBoostRegressor, Xc, imputed(Xc, yc, 0), ev0)

    def predict_outcomes(self, X):
        X = X[self.features]
        return self._proba(self.models["mu_treated"], X), self._proba(self.models["mu_control"], X)

    def predict_uplift(self, X):
        X = X[self.features]
        g = self.propensity
        tau1 = self.models["tau_treated"].predict(X)
        tau0 = self.models["tau_control"].predict(X)
        return g * tau0 + (1 - g) * tau1

    def shap_uplift(self, X: pd.DataFrame) -> tuple[np.ndarray, float]:
        """SHAP-вклады признаков в прогноз эффекта и базовое значение.

        Эффект X-learner линеен по tau-регрессорам, а SHAP аддитивен, поэтому
        вклады складываются с теми же весами и в сумме точно дают прогноз uplift.
        """
        X = X[self.features]
        pool = Pool(X, cat_features=[c for c in self.cat_features if c in X.columns])
        g = self.propensity
        shap1 = self.models["tau_treated"].get_feature_importance(pool, type="ShapValues")
        shap0 = self.models["tau_control"].get_feature_importance(pool, type="ShapValues")
        shap = g * shap0 + (1 - g) * shap1
        return shap[:, :-1], float(shap[0, -1])

    def _extra_state(self):
        return {"propensity": self.propensity}

    def _load_extra_state(self, meta):
        self.propensity = meta["propensity"]


class SEnsemble(UpliftModel):
    """Среднее нескольких S-learner на вложенных наборах признаков.

    Сигнал uplift слабый, и лишние признаки добавляют шум в оценку эффекта. Признаки
    ранжируются по важности в class transformation (ее цель напрямую связана с эффектом),
    затем S-learner обучается на всех признаках и на топ-k для нескольких k. Усреднение
    по k убирает зависимость от одного удачного k и снижает дисперсию прогноза.
    Вероятности тоже усредняются, поэтому p_t - p_c совпадает с прогнозом эффекта.
    """

    kind = "s_ensemble"
    has_outcomes = True
    sizes: ClassVar[tuple[int, ...]] = (20, 25, 30)

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.subsets: dict[str, list[str]] = {}

    def _fit(self, X, y, t, eval_set):
        selector = ClassTransformation(self.params, self.cat_features).fit(X, y, t, eval_set)
        importance = selector.models["model"].get_feature_importance()
        ranking = [X.columns[i] for i in np.argsort(-importance, kind="stable")]
        self.subsets = {"all": list(X.columns)}
        self.subsets |= {f"top{k}": ranking[:k] for k in self.sizes if k < len(ranking)}
        for name, cols in self.subsets.items():
            ev = None if eval_set is None else (eval_set[0][cols], eval_set[1], eval_set[2])
            member = SLearner(self.params, self.cat_features).fit(X[cols], y, t, ev)
            self.models[name] = member.models["model"]

    def predict_outcomes(self, X):
        p_t, p_c = [], []
        for name, cols in self.subsets.items():
            Xs, m = X[cols], self.models[name]
            p_t.append(self._proba(m, Xs.assign(treatment=1)))
            p_c.append(self._proba(m, Xs.assign(treatment=0)))
        return np.mean(p_t, axis=0), np.mean(p_c, axis=0)

    def predict_uplift(self, X):
        p_t, p_c = self.predict_outcomes(X)
        return p_t - p_c

    def _extra_state(self):
        return {"subsets": self.subsets}

    def _load_extra_state(self, meta):
        self.subsets = meta["subsets"]


class DRLearner(UpliftModel):
    """DR-learner (Kennedy, 2023): регрессия на дважды робастную псевдо-метку.

    1. Модели отклика mu1, mu0 с кросс-фиттингом: прогноз для клиента дает модель,
       обученная без него, иначе переобучение mu попадает в псевдо-метку.
    2. Псевдо-метка phi = mu1 - mu0 + t (y - mu1) / p - (1 - t) (y - mu0) / (1 - p).
       Ее условное среднее равно эффекту при любой точности mu, если p известна (в RCT известна).
    3. Эффект = регрессия phi на признаки.
    """

    kind = "dr_learner"
    n_folds: ClassVar[int] = 2

    def _fit(self, X, y, t, eval_set):
        # sklearn нужен только для обучения, в образе API его нет
        from sklearn.model_selection import StratifiedKFold

        p = float(t.mean())
        mu = np.zeros((2, len(X)))
        mu_eval = None if eval_set is None else np.zeros((2, len(eval_set[0])))
        splitter = StratifiedKFold(
            self.n_folds, shuffle=True, random_state=self.params["random_seed"]
        )
        for k, (fit_idx, pred_idx) in enumerate(splitter.split(X, 2 * t + y)):
            Xf, yf, tf = X.iloc[fit_idx], y[fit_idx], t[fit_idx]
            for g in (0, 1):
                model = self._fit_one(
                    f"mu{g}_{k}",
                    CatBoostClassifier,
                    Xf[tf == g],
                    yf[tf == g],
                    _split_eval(eval_set, g),
                )
                mu[g, pred_idx] = self._proba(model, X.iloc[pred_idx])
                if mu_eval is not None:
                    mu_eval[g] += self._proba(model, eval_set[0]) / self.n_folds

        def pseudo(mu_: np.ndarray, y_: np.ndarray, t_: np.ndarray) -> np.ndarray:
            return mu_[1] - mu_[0] + t_ * (y_ - mu_[1]) / p - (1 - t_) * (y_ - mu_[0]) / (1 - p)

        ev = None
        if eval_set is not None:
            Xe, ye, te = eval_set
            ev = (Xe, pseudo(mu_eval, np.asarray(ye), np.asarray(te)))
        self._fit_one("tau", CatBoostRegressor, X, pseudo(mu, y, t), ev)

    def predict_uplift(self, X):
        return self.models["tau"].predict(X[self.features])


#: модели основного пайплайна (train.py, cv.py, страница)
MODELS: dict[str, type[UpliftModel]] = {
    m.kind: m for m in (ResponseModel, SLearner, TLearner, ClassTransformation, XLearner, SEnsemble)
}
#: проверены в scripts/experiments.py, выигрыша не дали (docs/experiments.md)
EXPERIMENTAL: dict[str, type[UpliftModel]] = {DRLearner.kind: DRLearner}
REGISTRY = MODELS | EXPERIMENTAL

TITLES = {
    "random": "Случайный выбор",
    "response": "Модель отклика",
    "s_learner": "S-learner",
    "t_learner": "T-learner",
    "class_transformation": "Class transformation",
    "x_learner": "X-learner",
    "s_ensemble": "Ансамбль S-learner",
    "dr_learner": "DR-learner",
}
