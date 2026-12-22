import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from .feature_engineering import CATEGORIES, DERIVED, NUMERIC, build_features


# Review only documented redundant representations. Other elevated VIFs remain visible.
REDUNDANCIES = (
    ("YearBuilt", ("HouseAge", "ReferenceYear")),
    ("YearRemodAdd", ("YearsSinceRenovation", "ReferenceYear")),
    ("TotalBsmtSF", ("TotalFloorArea", "GrLivArea")),
    ("HalfBath", ("TotalBathrooms", "FullBath")),
)
VIF_REVIEW = 5.0


def development_folds():
    return KFold(n_splits=5, shuffle=True, random_state=42)


def numeric_vif(frame):
    """Regress each centered numeric feature on the others with an intercept."""
    values = frame.to_numpy(dtype=float)
    scale = values.std(axis=0)
    centered = values - values.mean(axis=0)
    standardized = centered / np.where(scale > 0, scale, 1.0)
    result = {}
    for i, field in enumerate(frame.columns):
        if scale[i] == 0:
            result[field] = np.nan
            continue
        target = standardized[:, i]
        others = np.delete(standardized, i, axis=1)
        weights, *_ = np.linalg.lstsq(others, target, rcond=None)
        residual = target - others @ weights
        ratio = np.dot(residual, residual) / np.dot(target, target)
        result[field] = np.inf if ratio < 1e-10 else 1.0 / ratio
    return result


class NumericRedundancyFilter(TransformerMixin, BaseEstimator):
    """Choose numeric columns using only the data supplied to fit."""

    def __init__(self, select=True):
        self.select = select

    def fit(self, X, y=None):
        self.feature_names_in_ = X.columns.to_numpy(dtype=object)
        self.vif_before_ = numeric_vif(X)
        keep = list(X.columns)
        self.dropped_ = {}
        if self.select:
            non_constant = [field for field in keep if X[field].nunique() > 1]
            if non_constant:
                self.dropped_.update({field: "constant in fold" for field in keep if field not in non_constant})
                keep = non_constant
            for field, alternatives in REDUNDANCIES:
                if field not in keep or not set(alternatives).issubset(keep):
                    continue
                vif = numeric_vif(X.loc[:, keep])[field]
                if vif > VIF_REVIEW:
                    keep.remove(field)
                    self.dropped_[field] = "redundant with " + " + ".join(alternatives)
        self.selected_ = keep
        self.vif_after_ = numeric_vif(X.loc[:, keep])
        return self

    def transform(self, X):
        check_is_fitted(self, "selected_")
        return X.loc[:, self.selected_]

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "selected_")
        return np.asarray(self.selected_, dtype=object)


def _derived_feature_names(transformer, input_features):
    return np.asarray(NUMERIC + DERIVED + CATEGORIES, dtype=object)


def build_preprocessor(*, scale=True, select=True):
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True).set_output(transform="pandas")),
        ("review", NumericRedundancyFilter(select=select)),
        ("scale", StandardScaler() if scale else "passthrough"),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encode", OneHotEncoder(handle_unknown="ignore", drop="first")),
    ])
    return Pipeline([
        ("features", FunctionTransformer(
            build_features, validate=False, feature_names_out=_derived_feature_names,
        )),
        ("columns", ColumnTransformer([
            ("numeric", numeric, list(NUMERIC + DERIVED)),
            ("categorical", categorical, list(CATEGORIES)),
        ])),
    ])


def build_regressor(estimator, *, log_target=False, scale=True, select=True):
    """Keep preprocessing and target inversion inside the estimator used by CV."""
    predictor = Pipeline([
        ("preprocess", build_preprocessor(scale=scale, select=select)),
        ("regressor", estimator),
    ])
    if log_target:
        return TransformedTargetRegressor(regressor=predictor, func=np.log1p, inverse_func=np.expm1)
    return predictor
