import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from catboost import CatBoostRegressor

class ECBRRegressor(BaseEstimator, RegressorMixin):
    def __init__(
        self,
        y_lower=-800.0,
        y_upper=-150.0,
        eps=1e-6,
        tail_mode="linear",
        lower_tail_scale=20.0,
        upper_tail_scale=20.0,
        tail_z_lower=None,
        tail_z_upper=None,
        iterations=2000,
        learning_rate=0.05,
        depth=6,
        l2_leaf_reg=3.0,
        random_seed=42,
        verbose=False,
        monotone_constraints=None,
        monotone_auto_threshold=0.15,
        **catboost_kwargs,
    ):
        self.y_lower = y_lower
        self.y_upper = y_upper
        self.eps = eps

        self.tail_mode = tail_mode
        self.lower_tail_scale = lower_tail_scale
        self.upper_tail_scale = upper_tail_scale
        self.tail_z_lower = tail_z_lower
        self.tail_z_upper = tail_z_upper

        self.iterations = iterations
        self.learning_rate = learning_rate
        self.depth = depth
        self.l2_leaf_reg = l2_leaf_reg
        self.random_seed = random_seed
        self.verbose = verbose

        self.monotone_constraints = monotone_constraints
        self.monotone_auto_threshold = monotone_auto_threshold
        self.catboost_kwargs = catboost_kwargs

    def _encode_target(self, y):
        lower = float(self.y_lower)
        upper = float(self.y_upper)

        y = np.asarray(y, dtype=float)
        y = np.clip(y, lower, upper)

        scaled = (y - lower) / (upper - lower)
        scaled = np.clip(scaled, self.eps, 1.0 - self.eps)
        return np.log(scaled / (1.0 - scaled))

    def _default_tail_bounds(self):
        z_lower = self.tail_z_lower
        z_upper = self.tail_z_upper

        if z_lower is None:
            z_lower = np.log(self.eps / (1.0 - self.eps))
        if z_upper is None:
            z_upper = np.log((1.0 - self.eps) / self.eps)

        return float(z_lower), float(z_upper)

    def _decode_target(self, z):
        lower = float(self.y_lower)
        upper = float(self.y_upper)
        z = np.asarray(z, dtype=float)

        scaled = 1.0 / (1.0 + np.exp(-z))
        y_center = lower + (upper - lower) * scaled

        z_lower, z_upper = self._default_tail_bounds()

        if self.tail_mode == "linear":
            y_left = lower - float(self.lower_tail_scale) * (z_lower - z)
            y_right = upper + float(self.upper_tail_scale) * (z - z_upper)
        elif self.tail_mode == "softplus":
            y_left = lower - float(self.lower_tail_scale) * np.log1p(np.exp(z_lower - z))
            y_right = upper + float(self.upper_tail_scale) * np.log1p(np.exp(z - z_upper))
        else:
            raise ValueError("tail_mode must be 'linear' or 'softplus'.")

        return np.where(z < z_lower, y_left, np.where(z > z_upper, y_right, y_center))

    def _build_monotone_constraints(self, X, y):
        constraints = self.monotone_constraints

        if constraints is None:
            return None

        if isinstance(constraints, (list, tuple, np.ndarray)):
            return [int(v) for v in constraints]

        if constraints == "auto":
            X_df = pd.DataFrame(X)
            y_series = pd.Series(y)
            threshold = float(self.monotone_auto_threshold)
            result = []

            for idx in range(X_df.shape[1]):
                corr = X_df.iloc[:, idx].corr(y_series, method="spearman")
                corr = 0.0 if pd.isna(corr) else float(corr)

                if abs(corr) < threshold:
                    result.append(0)
                elif corr > 0:
                    result.append(1)
                else:
                    result.append(-1)

            return result

        raise ValueError("monotone_constraints must be None, a sequence of ints, or 'auto'.")

    def _make_model(self, X, y):
        params = {
            "loss_function": "RMSE",
            "iterations": int(self.iterations),
            "learning_rate": float(self.learning_rate),
            "depth": int(self.depth),
            "l2_leaf_reg": float(self.l2_leaf_reg),
            "random_seed": int(self.random_seed),
            "verbose": self.verbose,
        }

        monotone = self._build_monotone_constraints(X, y)
        if monotone is not None:
            params["monotone_constraints"] = monotone

        params.update(self.catboost_kwargs)
        return CatBoostRegressor(**params)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)

        z = self._encode_target(y)
        self.model_ = self._make_model(X, y)
        self.model_.fit(X, z)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        z_pred = self.model_.predict(X)
        return self._decode_target(z_pred)

    def predict_virtual_ensembles(self, X, virtual_ensembles_count=20):
        X = np.asarray(X, dtype=float)
        count = int(virtual_ensembles_count)

        z_ensembles = self.model_.virtual_ensembles_predict(
            X,
            prediction_type="VirtEnsembles",
            ntree_end=0,
            virtual_ensembles_count=count,
        )
        return self._decode_target(z_ensembles)

    def predict_mean_std(self, X, virtual_ensembles_count=20):
        y_ensembles = self.predict_virtual_ensembles(
            X,
            virtual_ensembles_count=virtual_ensembles_count,
        )
        y_mean = np.mean(y_ensembles, axis=1)
        y_std = np.std(y_ensembles, axis=1, ddof=0)
        return y_mean, y_std

    def predict_ucb(self, X, kappa=1.0, virtual_ensembles_count=20):
        y_mean, y_std = self.predict_mean_std(
            X,
            virtual_ensembles_count=virtual_ensembles_count,
        )
        return y_mean + float(kappa) * y_std