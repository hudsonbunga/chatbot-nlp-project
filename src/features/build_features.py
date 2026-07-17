import logging
import re
from typing import Any, Dict, List, Union
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class TextMetadataExtractor(BaseEstimator, TransformerMixin):
    """
    A custom scikit-learn compatible transformer that extracts structural, 
    lexical, and syntactic metadata from text to improve intent classification.
    """

    def __init__(self, text_col: str = "text"):
        self.text_col = text_col
        self.scaler = StandardScaler()

    def fit(self, X: Any, y: Any = None) -> "TextMetadataExtractor":
        # Generate features to fit the scaler
        features = self._extract_features(X)
        self.scaler.fit(features)
        self.fitted_ = True
        return self

    def _extract_features(self, X: Any) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            texts = X[self.text_col].astype(str).tolist()
        elif isinstance(X, pd.Series):
            texts = X.astype(str).tolist()
        elif isinstance(X, (list, np.ndarray)):
            texts = [str(t) for t in X]
        else:
            raise TypeError("Input must be a DataFrame, Series, list, or numpy array.")

        features_list = []
        for text in texts:
            # 1. Total character count
            char_count = len(text)
            
            # 2. Word count
            words = text.split()
            word_count = len(words)
            
            # 3. Uppercase ratio (captures shouting/anger, e.g. "I NEED MY MONEY BACK!")
            uppercase_ratio = sum(1 for c in text if c.isupper()) / (char_count + 1e-9)
            
            # 4. Has exclamation mark (flags high urgency/emotion)
            has_exclamation = 1.0 if "!" in text else 0.0
            
            # 5. Has question mark (flags standard query structure)
            has_question = 1.0 if "?" in text else 0.0
            
            # 6. Contains digit (often associated with transaction IDs, card numbers, or amounts)
            contains_digit = 1.0 if any(c.isdigit() for c in text) else 0.0
            
            features_list.append([
                char_count,
                word_count,
                uppercase_ratio,
                has_exclamation,
                has_question,
                contains_digit
            ])
            
        return np.array(features_list, dtype=np.float64)

    def transform(self, X: Any) -> np.ndarray:
        if not hasattr(self, "fitted_"):
            self.fitted_ = True
        features = self._extract_features(X)
        return self.scaler.transform(features)

    def get_feature_names_out(self, input_features: Any = None) -> List[str]:
        return [
            "char_count",
            "word_count",
            "uppercase_ratio",
            "has_exclamation",
            "has_question",
            "contains_digit"
        ]
