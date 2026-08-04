import sys
import unittest

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

# Ensure /workspace is in PYTHONPATH
sys.path.append("/workspace")

from src.features.build_features import TextMetadataExtractor
from src.features.preprocess import TextCleaner
from src.models.register_model import LocalModelRegistry


class TestTextCleanerUnit(unittest.TestCase):
    """
    Unit testing suite validating core text preprocessing boundaries.
    """

    def setUp(self):
        self.cleaner = TextCleaner()

    def test_lowercase_normalization(self):
        """
        Verify that raw inputs are converted completely to lowercase.
        """
        raw = "I NEED PASSWORD HELP"
        expected = "i need password help"
        self.assertEqual(self.cleaner.clean_text(raw), expected)

    def test_negation_contraction_mapping(self):
        """
        Verify that negation contractions are explicitly preserved as raw words
        to safeguard negative statement meanings.
        """
        # Testing can't -> cannot, won't -> will not, n't -> not
        self.assertEqual(self.cleaner.clean_text("can't log in"), "cannot log in")
        self.assertEqual(self.cleaner.clean_text("won't connect"), "will not connect")
        self.assertEqual(self.cleaner.clean_text("didn't pay"), "did not pay")

    def test_special_characters_stripping(self):
        """
        Verify that punctuation and other special characters are stripped,
        while hyphens and alphanumerics are retained.
        """
        raw = "help! why is my order #1234 delayed?!?"
        expected = "help why is my order 1234 delayed"
        self.assertEqual(self.cleaner.clean_text(raw), expected)

    def test_whitespace_collapsing(self):
        """
        Verify that duplicate tabs, newlines, and double spaces are collapsed to single spaces.
        """
        raw = "  forgot   my \n password \t please  "
        expected = "forgot my password please"
        self.assertEqual(self.cleaner.clean_text(raw), expected)

    def test_null_and_unexpected_inputs(self):
        """
        Verify that NaNs, None types, and non-string variables are caught
        and gracefully converted to empty strings without crashing the process.
        """
        self.assertEqual(self.cleaner.clean_text(None), "")
        self.assertEqual(self.cleaner.clean_text(np.nan), "")
        self.assertEqual(self.cleaner.clean_text(12345), "")


class TestFeaturePipelineIntegration(unittest.TestCase):
    """
    Integration testing suite checking the hybrid feature extraction pipelines.
    """

    def test_metadata_extractor_scaling(self):
        """
        Verify that TextMetadataExtractor extracts syntactic metadata attributes,
        fits a standard scaler, and produces normalized matrices.
        """
        extractor = TextMetadataExtractor()
        sample_texts = [
            "Where is my late delivery?",
            "PLEASE REFUND ME IMMEDIATELY!!!",
            "What is the warranty on laptop model 410?",
        ]

        # Fit-transform
        transformed = extractor.fit_transform(sample_texts)
        self.assertEqual(transformed.shape, (3, 6))  # 3 rows, 6 engineered features
        self.assertTrue(
            np.all(np.isfinite(transformed))
        )  # No NaNs or infinities after scaling


class TestModelBehavioralDirectional(unittest.TestCase):
    """
    Behavioral suite asserting model classifications and prediction safety thresholds.
    """

    @classmethod
    def setUpClass(cls):
        """
        Loads the active Production model and processing pipeline from the Model Registry.
        """
        cls.registry = LocalModelRegistry()
        cls.prod_meta = cls.registry.get_production_model(
            "Customer_Support_Intent_Classifier"
        )

        if not cls.prod_meta:
            raise unittest.SkipTest(
                "No active Production model found. Skipping behavioral checks."
            )

        cls.pipeline = joblib.load(cls.prod_meta["pipeline_path"])
        cls.label_encoder = joblib.load(cls.prod_meta["encoder_path"])
        cls.model = xgb.XGBClassifier()
        cls.model.load_model(cls.prod_meta["model_path"])

    def _predict_intent_with_confidence(self, text: str) -> tuple:
        """
        Helper method performing pipeline preprocessing and model prediction probabilities.
        """
        df = pd.DataFrame([{"text": text}])
        X_feat = self.pipeline.transform(df)

        # XGBoost requires float32 matrix
        from scipy.sparse import issparse

        if issparse(X_feat):
            X_feat = X_feat.tocsr().astype(np.float32)

        probs = self.model.predict_proba(X_feat)[0]
        pred_idx = np.argmax(probs)
        pred_label = self.label_encoder.classes_[pred_idx]
        confidence = probs[pred_idx]
        return pred_label, confidence

    def test_password_reset_behavioral(self):
        """
        Assert obvious password reset queries match the password_reset intent.
        """
        label, conf = self._predict_intent_with_confidence(
            "I forgot my password reset page link"
        )
        self.assertEqual(label, "password_reset")
        self.assertGreater(conf, 0.70)

    def test_refund_request_behavioral(self):
        """
        Assert direct refund queries map to refund_request.
        """
        label, conf = self._predict_intent_with_confidence(
            "damaged package need a refund immediately"
        )
        self.assertEqual(label, "refund_request")
        self.assertGreater(conf, 0.70)

    def test_human_agent_behavioral(self):
        """
        Assert escalation triggers route to human_agent.
        """
        label, conf = self._predict_intent_with_confidence(
            "transfer me to a human real person please"
        )
        self.assertEqual(label, "human_agent")
        self.assertGreater(conf, 0.70)

    def test_out_of_domain_confidence_routing(self):
        """
        Verify that out-of-domain gibberish or extremely short inputs
        yield lower prediction confidences, which we can route to fallbacks.
        """
        # Testing a generic short string that doesn't fit standard support templates
        _label, conf = self._predict_intent_with_confidence("apple orange juice")
        # In a real API, if confidence < 0.60, we change intent to escalate_to_agent.
        # Here we just verify that it doesn't trigger 100% confidence.
        self.assertLess(conf, 0.95)


if __name__ == "__main__":
    unittest.main()
