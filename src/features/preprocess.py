import re
import logging
from typing import Dict, Any, Tuple, Union
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
import joblib
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class TextCleaner(BaseEstimator, TransformerMixin):
    """
    A custom, production-grade text cleaning transformer compatible with Scikit-Learn pipelines.
    It cleans raw user queries by lowercasing, stripping whitespace, and removing special characters
    while preserving negations and contractions essential for intent understanding.
    """

    def __init__(self, text_col: str = "text"):
        self.text_col = text_col

    def fit(self, X: Any, y: Any = None) -> "TextCleaner":
        # Text cleaners don't learn parameters from the data during fit
        return self

    def clean_text(self, text: Any) -> str:
        if pd.isna(text) or not isinstance(text, str):
            return ""
        
        # 1. Convert to lowercase
        text = text.lower()
        
        # 2. Handle basic contractions manually to protect meaning (e.g. can't -> cannot)
        text = re.sub(r"can't", "cannot", text)
        text = re.sub(r"won't", "will not", text)
        text = re.sub(r"n't", " not", text)
        text = re.sub(r"'ll", " will", text)
        text = re.sub(r"'re", " are", text)
        text = re.sub(r"'ve", " have", text)
        text = re.sub(r"'m", " am", text)
        text = re.sub(r"'s", " is", text)
        
        # 3. Remove punctuation except essential symbols (keep numbers/alphabets and spaces)
        text = re.sub(r"[^\w\s-]", "", text)
        
        # 4. Remove extra whitespaces
        text = re.sub(r"\s+", " ", text).strip()
        
        return text

    def transform(self, X: Union[pd.DataFrame, pd.Series, list, np.ndarray]) -> Union[pd.DataFrame, pd.Series, list, np.ndarray]:
        """
        Transforms the input text data by applying custom cleaning logic.
        Supports pd.DataFrame, pd.Series, list, and np.ndarray.
        """
        if isinstance(X, pd.DataFrame):
            X_out = X.copy()
            if self.text_col in X_out.columns:
                X_out[self.text_col] = X_out[self.text_col].apply(self.clean_text)
                return X_out
            else:
                raise ValueError(f"Column '{self.text_col}' not found in the input DataFrame.")
        
        elif isinstance(X, pd.Series):
            return X.apply(self.clean_text)
            
        elif isinstance(X, (list, np.ndarray)):
            cleaned_list = [self.clean_text(item) for item in X]
            return np.array(cleaned_list) if isinstance(X, np.ndarray) else cleaned_list
            
        else:
            raise TypeError("Input to TextCleaner transform must be a DataFrame, Series, list, or numpy array.")


def load_raw_data(data_path: Path) -> pd.DataFrame:
    """Loads raw data from path."""
    logger.info(f"Loading raw dataset from {data_path}")
    return pd.read_csv(data_path)


def split_and_stratify(
    df: pd.DataFrame, 
    text_col: str, 
    target_col: str, 
    test_size: float = 0.2, 
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Safely splits the dataset into train and test splits using stratification on the target label
    to guarantee representation of rare intents across both folds and prevent data leakage.
    """
    logger.info(f"Performing stratified split (test_size={test_size}, random_state={random_state})")
    
    # Pre-split cleanup: remove null text rows or assign placeholders
    df = df.copy()
    df[text_col] = df[text_col].fillna("")
    
    # Under-represented intents checking
    class_counts = df[target_col].value_counts()
    singletons = class_counts[class_counts < 2].index.tolist()
    
    if singletons:
        logger.warning(f"Removing classes with less than 2 instances to allow stratification: {singletons}")
        df = df[~df[target_col].isin(singletons)]
        
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df[target_col]
    )
    logger.info(f"Split completed. Train size: {len(train_df)}, Test size: {len(test_df)}")
    return train_df, test_df


def build_and_save_pipeline(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    text_col: str,
    target_col: str,
    output_dir: Path,
    model_dir: Path
) -> Tuple[Pipeline, Dict[str, Any]]:
    """
    Assembles a Scikit-Learn Pipeline, fits it strictly on the training set,
    transforms both sets, saves the processed arrays and serializes the pipeline.
    """
    logger.info("Assembling Scikit-Learn Preprocessing Pipeline...")
    
    # Define pipeline layers
    pipeline = Pipeline([
        ("cleaner", TextCleaner(text_col=text_col)),
        ("vectorizer", TfidfVectorizer(max_features=5000, ngram_range=(1, 2)))
    ])
    
    # 1. Fit the pipeline strictly on X_train to prevent data leakage
    X_train_raw = train_df[text_col]
    X_test_raw = test_df[text_col]
    
    logger.info("Fitting preprocessing pipeline on training text data...")
    X_train_transformed = pipeline.fit_transform(X_train_raw)
    
    # 2. Transform the test set strictly using transform() (no fitting!)
    logger.info("Transforming testing text data...")
    X_test_transformed = pipeline.transform(X_test_raw)
    
    # Ensure directories exist
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    
    # Save the split dataframes
    train_df.to_csv(output_dir / "train_split.csv", index=False)
    test_df.to_csv(output_dir / "test_split.csv", index=False)
    
    # Save transformed features and target arrays
    joblib.dump(X_train_transformed, output_dir / "X_train_tfidf.pkl")
    joblib.dump(X_test_transformed, output_dir / "X_test_tfidf.pkl")
    
    np.save(output_dir / "y_train.npy", train_df[target_col].values)
    np.save(output_dir / "y_test.npy", test_df[target_col].values)
    
    # Save serialized pipeline
    pipeline_path = model_dir / "preprocessing_pipeline.joblib"
    joblib.dump(pipeline, pipeline_path)
    logger.info(f"Pipeline successfully serialized and saved to: {pipeline_path}")
    
    metadata = {
        "train_size": len(train_df),
        "test_size": len(test_df),
        "vocab_size": len(pipeline.named_steps["vectorizer"].vocabulary_),
        "pipeline_path": str(pipeline_path)
    }
    return pipeline, metadata
