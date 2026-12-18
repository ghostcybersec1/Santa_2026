"""Score two actions per puzzle, including joint models that account for overlap."""

from dataclasses import dataclass
from itertools import combinations
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from src.solver.engine import training_loss

PAIRS = np.array(list(combinations(range(12), 2)), dtype=int)
FAMILIES = ("extra_trees", "pair_trees", "xgb_classifier", "lgb_classifier", "xgb_cost", "lgb_cost")


def design(X):
    """Expand only after splitting on puzzle ID. Policy IDs are unordered categories."""
    data = np.asarray(X, dtype=np.float32)
    return np.column_stack(
        [np.repeat(data, 12, axis=0), np.tile(np.eye(12, dtype=np.float32), (len(data), 1))]
    )


@dataclass
class Selector:
    family: str
    estimator: object
    columns: list

    def predict(self, X):
        """Lower scores have priority. Pair models rank the chosen pair ahead of all others."""
        if list(X.columns) != self.columns:
            raise ValueError("Feature columns differ from the training schema")
        if self.family == "extra_trees":
            return self.estimator.predict(X)
        if self.family == "pair_trees":
            costs = self.estimator.predict(X)
            choice = PAIRS[costs.argmin(axis=1)]
            scores = np.ones((len(X), 12))
            np.put_along_axis(scores, choice, 0, axis=1)
            return scores
        Z = design(X)
        if self.family.endswith("classifier"):
            return -self.estimator.predict_proba(Z)[:, 1].reshape(-1, 12)
        return self.estimator.predict(Z).reshape(-1, 12)

    def route(self, X):
        return np.argsort(self.predict(X), kind="stable", axis=1)[:, :2]


def fit(family, params, X, lengths, seed):
    if family not in FAMILIES:
        raise ValueError("unknown family")
    loss = training_loss(lengths)
    options = dict(params, random_state=seed, n_jobs=1)
    if family in ("extra_trees", "pair_trees"):
        if family == "pair_trees":
            loss = loss[:, PAIRS].min(axis=2)
        m = ExtraTreesRegressor(**options).fit(X, loss - loss.mean(axis=1, keepdims=True))
    else:
        classifier = family.endswith("classifier")
        tolerance = options.pop("tolerance", 0)
        if classifier:
            y = (loss <= tolerance).astype(int).ravel()
        else:
            y = (loss - loss.mean(axis=1, keepdims=True)).ravel()
        if family.startswith("xgb"):
            from xgboost import XGBClassifier, XGBRegressor

            cls = XGBClassifier if classifier else XGBRegressor
            m = cls(tree_method="hist", verbosity=0, **options)
        else:
            from lightgbm import LGBMClassifier, LGBMRegressor

            cls = LGBMClassifier if classifier else LGBMRegressor
            m = cls(verbosity=-1, deterministic=True, force_col_wise=True, **options)
        m.fit(design(X), y)
    return Selector(family, m, list(X.columns))
