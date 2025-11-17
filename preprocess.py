from typing import List, Optional

import pandas as pd
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


class PreProcessData:
    def __init__(
        self,
        data: pd.DataFrame,
        target_col: str,
        feature_cols: Optional[List[str]] = None,
        numeric_cols: Optional[List[str]] = None,
        categorical_cols: Optional[List[str]] = None,
    ) -> None:

        self.target_col = target_col
        self.feature_cols = feature_cols
        self.numeric_cols = numeric_cols
        self.categorical_cols = categorical_cols

        self.data = data

        self.pipeline: Optional[Pipeline] = None
        self.preprocessor: Optional[ColumnTransformer] = None

    def _infer_columns(self, df: pd.DataFrame) -> None:
        """Infer feature, numeric and categorical columns from `df`.

        If explicit columns were provided in the constructor they are kept.
        Otherwise, all columns except the target are used as features. Numeric
        columns are selected by pandas `select_dtypes(include=[np.number])`.
        Categorical columns are the remaining feature columns.
        """
        if self.feature_cols is None:
            self.feature_cols = [c for c in df.columns if c != self.target_col]

        if self.numeric_cols is None:
            numeric = list(
                df[self.feature_cols].select_dtypes(include=[np.number]).columns
            )
            self.numeric_cols = numeric

        if self.categorical_cols is None:
            cat = [c for c in self.feature_cols if c not in (self.numeric_cols or [])]
            self.categorical_cols = cat

    def build_pipeline(
        self,
        imputer_strategy_categorical: str = "most_frequent",
    ) -> None:

        # numeric pipeline
        numeric_steps = []
        numeric_steps.append(
            ("imputer", SimpleImputer(strategy="constant", fill_value=0.0))
        )
        numeric_steps.append(("scaler", StandardScaler()))

        numeric_pipeline = Pipeline(numeric_steps)

        # categorical pipeline
        categorical_steps = []
        categorical_steps.append(
            ("imputer", SimpleImputer(strategy=imputer_strategy_categorical))
        )
        categorical_steps.append(
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        )
        categorical_pipeline = Pipeline(categorical_steps)

        transformers = []
        if self.numeric_cols:
            transformers.append(("num", numeric_pipeline, self.numeric_cols))
        if self.categorical_cols:
            transformers.append(("cat", categorical_pipeline, self.categorical_cols))

        self.preprocessor = ColumnTransformer(
            transformers=transformers, remainder="drop"
        )
        self.pipeline = Pipeline([("preprocessor", self.preprocessor)])

    def prepare(self):

        # Validate presence of target
        if self.target_col not in self.data.columns:
            raise ValueError(
                f"Target column '{self.target_col}' not present in DataFrame"
            )

        # Infer columns if needed
        self._infer_columns(self.data)

        # Ensure pipeline built
        if self.pipeline is None or self.preprocessor is None:
            self.build_pipeline()

    def transform_to_dataframe(self, X_transformed: np.ndarray) -> pd.DataFrame:

        if self.preprocessor is None:
            raise ValueError("Preprocessor not built. Call build_pipeline() first.")

        try:
            # scikit-learn 1.0+ provides get_feature_names_out
            feature_names = self.preprocessor.get_feature_names_out()
            return pd.DataFrame(X_transformed, columns=feature_names)
        except Exception:
            # Fallback: use integer column names
            return pd.DataFrame(X_transformed)