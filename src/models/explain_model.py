import logging
import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

logger = logging.getLogger(__name__)


class TextPerturbationExplainer:
    """
    A lightweight, zero-dependency, local perturbation-based text explainer
    engineered to replicate the LIME (Local Interpretable Model-agnostic Explanations)
    mathematical framework for our hybrid NLP pipeline.
    """

    def __init__(
        self,
        feature_pipeline: Any,
        label_encoder: Any,
        model: Any,
        num_perturbations: int = 400,
        keep_prob: float = 0.7,
        random_state: int = 42,
    ):
        self.feature_pipeline = feature_pipeline
        self.label_encoder = label_encoder
        self.model = model
        self.num_perturbations = num_perturbations
        self.keep_prob = keep_prob
        self.random_state = random_state

    def _tokenize(self, text: str) -> list[str]:
        """
        Splits text into words, preserving alphanumeric strings and hyphens.
        """
        return re.findall(r"\b\w+\b", text.lower())

    def explain_instance(
        self, raw_text: str, target_class: str | None = None
    ) -> dict[str, Any]:
        """
        Generates local word attribution values for a single raw customer query.
        """
        # Tokenize raw text
        tokens = self._tokenize(raw_text)
        num_tokens = len(tokens)

        if num_tokens == 0:
            return {
                "raw_text": raw_text,
                "attributions": {},
                "predicted_class": "unknown",
            }

        # Transform raw text to get original prediction
        # ColumnTransformer expects a DataFrame with text column 'text'
        df_single = pd.DataFrame([{"text": raw_text}])
        X_feat = self.feature_pipeline.transform(df_single)
        y_prob = self.model.predict_proba(X_feat)[0]
        pred_idx = np.argmax(y_prob)
        predicted_class = self.label_encoder.classes_[pred_idx]
        pred_confidence = float(y_prob[pred_idx])

        # Resolve target class index
        if target_class is None:
            target_class = predicted_class
            target_idx = pred_idx
        else:
            target_idx = list(self.label_encoder.classes_).index(target_class)

        # Handle edge case where sentence has only 1 word
        if num_tokens == 1:
            return {
                "raw_text": raw_text,
                "predicted_class": predicted_class,
                "target_class": target_class,
                "prediction_confidence": pred_confidence,
                "attributions": {tokens[0]: 1.0},
            }

        # Seed random state
        rng = np.random.default_rng(self.random_state)

        # Step 1: Generate binary perturbations matrix
        # Shape: (num_perturbations, num_tokens)
        # 1 means word is kept, 0 means masked
        perturb_matrix = rng.binomial(
            1, self.keep_prob, size=(self.num_perturbations, num_tokens)
        )
        # Force the first row to be all 1s (representing original raw text)
        perturb_matrix[0, :] = 1

        perturbed_texts = []
        for i in range(self.num_perturbations):
            p_tokens = [
                tokens[j] for j in range(num_tokens) if perturb_matrix[i, j] == 1
            ]
            # Handle empty perturbation with a placeholder
            perturbed_texts.append(" ".join(p_tokens) if p_tokens else " ")

        # Step 2: Batch inference for all perturbations
        df_perturbed = pd.DataFrame({"text": perturbed_texts})
        X_perturbed_feat = self.feature_pipeline.transform(df_perturbed)
        y_perturbed_prob = self.model.predict_proba(X_perturbed_feat)

        # Target variable is the probability of the chosen target_class
        y_regression = y_perturbed_prob[:, target_idx]

        # Step 3: Compute perturbation distance metric (cosine similarity between binary vectors)
        # Similarity measures how close the perturbed sample is to the original (all 1s)
        # Since original is all 1s, similarity is just sum of present words divided by sqrt(num_tokens * sum)
        weights = []
        original_vector = np.ones(num_tokens)
        for i in range(self.num_perturbations):
            p_vector = perturb_matrix[i, :]
            dot_product = np.dot(p_vector, original_vector)
            denom = np.sqrt(num_tokens * np.sum(p_vector))
            similarity = dot_product / (denom + 1e-9)
            weights.append(similarity)
        weights = np.array(weights)

        # Step 4: Fit a local Ridge regression model to get word attributions
        # We solve: perturb_matrix * coefficients = y_regression (weighted by similarity)
        local_model = Ridge(alpha=1.0, random_state=self.random_state)
        local_model.fit(perturb_matrix, y_regression, sample_weight=weights)

        # Map coefficients back to tokens
        attributions = {}
        for token, coef in zip(tokens, local_model.coef_):
            # Accumulate weight for duplicate tokens in same string
            attributions[token] = attributions.get(token, 0.0) + float(coef)

        # Normalize attributions to range [-1.0, 1.0] for consistent visual rendering
        max_abs = max(abs(val) for val in attributions.values()) if attributions else 0
        if max_abs > 0:
            for token, val in attributions.items():
                attributions[token] = val / max_abs

        return {
            "raw_text": raw_text,
            "predicted_class": predicted_class,
            "target_class": target_class,
            "prediction_confidence": pred_confidence,
            "attributions": attributions,
        }
