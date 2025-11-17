from __future__ import annotations

from typing import Any, Dict, Optional
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import joblib

# Lazy import XGBoost to provide a clearer error message if not installed
try:
    import xgboost as xgb
    from xgboost import XGBRegressor
except Exception as e:
    XGBRegressor = None  # type: ignore


class ModelPipeline:
    """Train and evaluate an XGBoost regression model with scikit-learn tooling.

    Usage
    -----
    pipeline = XGBModelPipeline(preprocessor=preproc, target_col='number_of_streams_growth')
    pipeline.fit(df)
    preds = pipeline.predict(X_test)

    Parameters
    ----------
    preprocessor:
        A scikit-learn transformer or Pipeline that accepts a DataFrame and
        returns numeric features suitable for a regressor. This will be
        combined with the XGB estimator into a single Pipeline during training.
    estimator:
        Optional XGBoost estimator class or instance. If None, an
        `xgboost.XGBRegressor()` with default settings is used.
    param_grid:
        Optional hyperparameter grid for GridSearchCV. If None, a small
        default grid is used.
    scoring:
        Scoring metric for GridSearchCV (default: 'neg_mean_squared_error').
    test_size, random_state, cv:
        Passed to train_test_split and GridSearchCV as appropriate.
    """

    def __init__(
        self,
        preprocessor: Pipeline,
        estimator: Optional[Any] = None,
        param_grid: Optional[Dict[str, Any]] = None,
        scoring: str = "neg_mean_squared_error",
        test_size: float = 0.2,
        random_state: Optional[int] = 0,
        cv: int = 3,
    ) -> None:
        if XGBRegressor is None and estimator is None:
            raise ImportError(
                "xgboost is required for XGBModelPipeline. Install it with `pip install xgboost`."
            )

        self.preprocessor = preprocessor
        self.estimator = estimator if estimator is not None else XGBRegressor()
        self.param_grid = param_grid or {
            "est__n_estimators": [100, 300],
            "est__max_depth": [3, 6],
            "est__learning_rate": [0.1, 0.01],
        }
        self.scoring = scoring
        self.test_size = test_size
        self.random_state = random_state
        self.cv = cv

        # Will be set during fit
        self.pipeline: Optional[Pipeline] = None
        self.grid_search: Optional[GridSearchCV] = None
        self.X_train: Optional[pd.DataFrame] = None
        self.X_test: Optional[pd.DataFrame] = None
        self.y_train: Optional[np.ndarray] = None
        self.y_test: Optional[np.ndarray] = None

    def _make_pipeline(self) -> Pipeline:
        """Combine the preprocessor and estimator into a single sklearn Pipeline."""
        # If preprocessor is already a Pipeline, we keep it as the first step.
        steps = self.preprocessor.steps
        steps.append(("est", self.estimator))
        return Pipeline(steps)

    def fit(
        self,
        data: pd.DataFrame,
        target_col: str,
        refit: bool = True,
    ) -> GridSearchCV:
        """Fit the model pipeline using GridSearchCV.

        Parameters
        - df: optional DataFrame containing features and target. If provided,
              `target_col` must be given or set at class creation.
        - X, y: alternatively provide features and target directly.
        - target_col: column name in `df` for the target variable.
        - refit: whether GridSearchCV should refit the best model on the full training set.

        Returns the fitted GridSearchCV instance.
        """
        # Accept either df+target_col or X/y directly
        y_all = data[target_col]
        X_all = data.drop(columns=[target_col])

        # Train/test split
        X_train, X_test, y_train, y_test = train_test_split(
            X_all,
            y_all,
            test_size=self.test_size,
            random_state=self.random_state,
        )

        self.X_train = X_train
        self.X_test = X_test
        self.y_train = np.asarray(y_train)
        self.y_test = np.asarray(y_test)

        # Build pipeline
        self.pipeline = self._make_pipeline()

        # Grid search across parameter grid
        gs = GridSearchCV(
            estimator=self.pipeline,
            param_grid=self.param_grid,
            scoring=self.scoring,
            cv=self.cv,
            refit=refit,
            n_jobs=-1,
            verbose=1,
        )

        gs.fit(X_train, y_train)

        self.grid_search = gs
        return gs

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions using the best estimator from grid search.

        If X is None, predictions are made on the held-out test set used during
        `fit()`.
        """
        if self.grid_search is None:
            raise ValueError("The pipeline has not been fit yet. Call `fit()` first.`")

        model = self.grid_search.best_estimator_
        return model.predict(X)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Compute RMSE, MAE, and R^2 on provided data or the held-out test set.

        Returns a dict with keys: `rmse`, `mae`, `r2`.
        """
        if self.grid_search is None:
            raise ValueError("The pipeline has not been fit yet. Call `fit()` first.`")

        from sklearn.metrics import mean_absolute_error

        preds = self.predict(X)
        rmse = float(np.sqrt(mean_squared_error(y, preds)))
        mae = float(mean_absolute_error(y, preds))
        r2 = float(r2_score(y, preds))
        return {"rmse": rmse, "mae": mae, "r2": r2}

    def save_best_model(self, path: str) -> Path:
        """Save the best estimator (after grid search) to disk using joblib.

        Returns the path to the saved model file.
        """
        if self.grid_search is None:
            raise ValueError("No fitted grid search to save. Call `fit()` first.")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.grid_search.best_estimator_, out_path)
        return out_path
