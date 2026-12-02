from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted


def find_best_split(feature_vector, target_vector):
    return _split_scores(feature_vector, target_vector, min_leaf=1)


def _split_scores(feature_vector, target_vector, min_leaf):
    values = np.asarray(feature_vector, dtype=float)
    order = np.argsort(values, kind="stable")
    values = values[order]
    targets = np.asarray(target_vector)[order]

    left_size = np.flatnonzero(values[:-1] < values[1:]) + 1
    right_size = len(values) - left_size
    valid = (left_size >= min_leaf) & (right_size >= min_leaf)
    left_size, right_size = left_size[valid], right_size[valid]
    if left_size.size == 0:
        return np.empty(0), np.empty(0), None, None

    lower, upper = values[left_size - 1], values[left_size]
    thresholds = lower / 2 + upper / 2
    thresholds = np.where(thresholds < upper, thresholds, lower)
    cumulative_positive = np.cumsum(targets == 1)
    left_positive = cumulative_positive[left_size - 1]
    right_positive = cumulative_positive[-1] - left_positive
    left_impurity = left_positive * (left_size - left_positive) / left_size
    right_impurity = right_positive * (right_size - right_positive) / right_size
    scores = -2 * (left_impurity + right_impurity) / len(values)

    tied = np.abs(scores - scores.max()) <= np.finfo(float).eps
    best = np.flatnonzero(tied)[0]
    return thresholds, scores, thresholds[best], scores[best]


def _sample_limit(value, default, n_samples, name):
    if value is None:
        return default
    if isinstance(value, Integral) and not isinstance(value, bool) and value >= default:
        return int(value)
    if not isinstance(value, Integral) and isinstance(value, Real) and 0 < value <= 1:
        return max(default, int(np.ceil(value * n_samples)))
    raise ValueError(f"{name}: нужен int >= {default} или доля в (0, 1]")


class DecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        counts = np.bincount(sub_y, minlength=len(self.classes_))
        node["type"] = "terminal"
        node["class"] = self.classes_[counts.argmax()]
        if (
            np.count_nonzero(counts) == 1
            or len(sub_y) < self._min_split
            or (self.max_depth is not None and depth >= self.max_depth)
        ):
            return

        best_score = -np.inf
        best_split = None
        split_details = {}
        for feature, feature_type in enumerate(self.feature_types):
            column = sub_X[:, feature]
            if feature_type == "categorical":
                categories, inverse, totals = np.unique(
                    column, return_inverse=True, return_counts=True
                )
                positives = np.bincount(inverse, weights=sub_y, minlength=len(categories))
                order = np.argsort(positives / totals, kind="stable")
                ranks = np.empty_like(order)
                ranks[order] = np.arange(len(order))
                column = ranks[inverse]
            else:
                column = column.astype(float)

            _, _, threshold, score = _split_scores(column, sub_y, self._min_leaf)
            if threshold is None or score <= best_score + np.finfo(float).eps:
                continue

            best_score = score
            best_split = column <= threshold
            node["feature_split"] = feature
            if feature_type == "categorical":
                split_details = {
                    "categories_split": frozenset(categories[ranks <= threshold]),
                    "known_categories": frozenset(categories),
                }
            else:
                split_details = {"threshold": threshold}

        if best_split is None:
            return

        node["type"] = "nonterminal"
        node.update(split_details)
        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[best_split], sub_y[best_split], node["left_child"], depth + 1)
        self._fit_node(sub_X[~best_split], sub_y[~best_split], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        while node["type"] == "nonterminal":
            feature = node["feature_split"]
            value = x[feature]
            if self.feature_types[feature] == "real":
                go_left = float(value) <= node["threshold"]
            else:
                if value not in node["known_categories"]:
                    return node["class"]
                go_left = value in node["categories_split"]
            node = node["left_child"] if go_left else node["right_child"]
        return node["class"]

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or not len(y):
            raise ValueError("Ожидаются непустые X формы (n, p) и y формы (n,)")
        if X.shape[1] == 0 or len(self.feature_types) != X.shape[1]:
            raise ValueError("Укажите тип каждого признака")
        if any(kind not in ("real", "categorical") for kind in self.feature_types):
            raise ValueError("Тип признака должен быть real или categorical")
        if self.max_depth is not None and (
            not isinstance(self.max_depth, Integral)
            or isinstance(self.max_depth, bool)
            or self.max_depth < 1
        ):
            raise ValueError("max_depth должен быть положительным целым числом или None")

        classes, encoded = np.unique(y, return_inverse=True)
        if len(classes) > 2:
            raise ValueError("Дерево поддерживает только бинарную классификацию")
        self._min_leaf = _sample_limit(self.min_samples_leaf, 1, len(y), "min_samples_leaf")
        self._min_split = max(
            2 * self._min_leaf,
            _sample_limit(self.min_samples_split, 2, len(y), "min_samples_split"),
        )
        self.classes_ = classes
        self.n_features_in_ = X.shape[1]
        self._tree = {}
        self._fit_node(X, encoded, self._tree)
        return self

    def predict(self, X):
        check_is_fitted(self, "classes_")
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("Число признаков должно совпадать с обучающей выборкой")
        return np.array([self._predict_node(row, self._tree) for row in X], dtype=self.classes_.dtype)
