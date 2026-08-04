import logging
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

logger = logging.getLogger("models.monitor")
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


class CustomMLMonitor:
    """
    A professional, zero-dependency data and concept drift monitoring engine.
    Calculates Kolmogorov-Smirnov (KS) statistics for continuous features,
    and Population Stability Index (PSI) for categorical target distributions,
    providing actionable MLOps alerts without external third-party service dependencies.
    """

    def __init__(
        self,
        baseline_df: pd.DataFrame,
        text_col: str = "text",
        target_col: str = "intent",
    ):
        self.baseline_df = baseline_df.copy()
        self.text_col = text_col
        self.target_col = target_col
        self._calculate_baseline_metadata()

    def _calculate_baseline_metadata(self) -> None:
        """
        Pre-calculates structural metadata distributions over our baseline training datasets.
        """
        self.baseline_df["char_count"] = (
            self.baseline_df[self.text_col].astype(str).str.len()
        )
        self.baseline_df["word_count"] = (
            self.baseline_df[self.text_col].astype(str).apply(lambda x: len(x.split()))
        )
        self.baseline_df["uppercase_ratio"] = (
            self.baseline_df[self.text_col]
            .astype(str)
            .apply(lambda x: sum(1 for c in x if c.isupper()) / (len(x) + 1e-9))
        )

    def calculate_psi(
        self,
        baseline_probs: np.ndarray,
        production_probs: np.ndarray,
        num_bins: int = 10,
    ) -> float:
        """
        Calculates the Population Stability Index (PSI) to measure structural category
        or probability distribution changes between baseline and production data.

        PSI = sum((Actual_i - Expected_i) * ln(Actual_i / Expected_i))
        """
        # Define uniform bin boundaries based on baseline quantiles to ensure even distribution
        quantiles = np.linspace(0, 100, num_bins + 1)
        bin_edges = np.percentile(baseline_probs, quantiles)
        # Ensure unique bin edges
        bin_edges = np.unique(bin_edges)
        if len(bin_edges) < 2:
            return 0.0

        # Calculate counts per bin
        base_counts, _ = np.histogram(baseline_probs, bins=bin_edges)
        prod_counts, _ = np.histogram(production_probs, bins=bin_edges)

        # Normalize counts to fractions, adding tiny epsilon to prevent log-zero errors
        base_pcts = base_counts / len(baseline_probs)
        prod_pcts = prod_counts / len(production_probs)

        # Add minor smoothing constant (epsilon)
        eps = 1e-4
        base_pcts = np.where(base_pcts == 0, eps, base_pcts)
        prod_pcts = np.where(prod_pcts == 0, eps, prod_pcts)

        # Re-normalize
        base_pcts /= np.sum(base_pcts)
        prod_pcts /= np.sum(prod_pcts)

        # Compute PSI metric
        psi_value = np.sum((prod_pcts - base_pcts) * np.log(prod_pcts / base_pcts))
        return float(psi_value)

    def analyze_drift(
        self,
        production_df: pd.DataFrame,
        production_predictions: np.ndarray,
        production_confidences: np.ndarray,
        baseline_confidences: np.ndarray,
    ) -> dict[str, Any]:
        """
        Executes multi-dimensional drift diagnostics. Computes KS statistics for text structures
        and confidence degradation, and calculates target class PSI.
        """
        logger.info("Initializing Data and Model Drift Diagnostics...")
        prod_df = production_df.copy()

        # 1. Feature Engineering on Production text
        prod_df["char_count"] = prod_df[self.text_col].astype(str).str.len()
        prod_df["word_count"] = (
            prod_df[self.text_col].astype(str).apply(lambda x: len(x.split()))
        )
        prod_df["uppercase_ratio"] = (
            prod_df[self.text_col]
            .astype(str)
            .apply(lambda x: sum(1 for c in x if c.isupper()) / (len(x) + 1e-9))
        )

        # 2. Continuous Metric Drift check (Kolmogorov-Smirnov Test)
        numerical_drift_metrics = {}
        for col in ["char_count", "word_count", "uppercase_ratio"]:
            base_vals = self.baseline_df[col].values
            prod_vals = prod_df[col].values

            ks_stat, p_value = stats.ks_2samp(base_vals, prod_vals)
            drift_detected = bool(p_value < 0.05)

            numerical_drift_metrics[col] = {
                "ks_statistic": float(ks_stat),
                "p_value": float(p_value),
                "drift_detected": drift_detected,
                "baseline_mean": float(np.mean(base_vals)),
                "production_mean": float(np.mean(prod_vals)),
            }
            logger.info(
                f"Feature '{col}': KS-Stat={ks_stat:.4f}, p-value={p_value:.4e} | Drift={drift_detected}"
            )

        # 3. Model Confidence Drift Check (KS Test)
        conf_ks_stat, conf_p_value = stats.ks_2samp(
            baseline_confidences, production_confidences
        )
        confidence_drift_detected = bool(conf_p_value < 0.05)

        numerical_drift_metrics["model_confidence"] = {
            "ks_statistic": float(conf_ks_stat),
            "p_value": float(conf_p_value),
            "drift_detected": confidence_drift_detected,
            "baseline_mean": float(np.mean(baseline_confidences)),
            "production_mean": float(np.mean(production_confidences)),
        }
        logger.info(
            f"Model Confidence: KS-Stat={conf_ks_stat:.4f}, p-value={conf_p_value:.4e} | Drift={confidence_drift_detected}"
        )

        # 4. Target Intent Categorical Shift Check (PSI)
        # We model baseline intent distribution vs production predictions distribution
        baseline_intents = self.baseline_df[self.target_col].values

        base_classes, base_counts = np.unique(baseline_intents, return_counts=True)
        prod_classes, prod_counts = np.unique(
            production_predictions, return_counts=True
        )

        class_mapping = {c: i for i, c in enumerate(base_classes)}

        base_proportions = np.zeros(len(base_classes))
        prod_proportions = np.zeros(len(base_classes))

        for c, count in zip(base_classes, base_counts):
            base_proportions[class_mapping[c]] = count / len(baseline_intents)
        for c, count in zip(prod_classes, prod_counts):
            if c in class_mapping:
                prod_proportions[class_mapping[c]] = count / len(production_predictions)

        # Compute Categorical PSI
        eps = 1e-4
        base_proportions = np.where(base_proportions == 0, eps, base_proportions)
        prod_proportions = np.where(prod_proportions == 0, eps, prod_proportions)
        base_proportions /= np.sum(base_proportions)
        prod_proportions /= np.sum(prod_proportions)

        categorical_psi = float(
            np.sum(
                (prod_proportions - base_proportions)
                * np.log(prod_proportions / base_proportions)
            )
        )

        psi_drift_level = "No Shift"
        if categorical_psi >= 0.25:
            psi_drift_level = "Significant Shift (Action Required)"
        elif categorical_psi >= 0.10:
            psi_drift_level = "Moderate Shift"

        logger.info(
            f"Target Intent Distribution PSI: {categorical_psi:.4f} | Alert Level: {psi_drift_level}"
        )

        # 5. Escalation Rate Analysis (Safeguard Metric Tracking)
        base_fallback_rate = float(np.mean(baseline_confidences < 0.60))
        prod_fallback_rate = float(np.mean(production_confidences < 0.60))
        fallback_rate_spike = float(prod_fallback_rate - base_fallback_rate)

        escalation_alert_triggered = bool(fallback_rate_spike > 0.15)
        logger.info(
            f"Baseline fallback rate: {base_fallback_rate:.2%}, Production fallback rate: {prod_fallback_rate:.2%} | Spike: {fallback_rate_spike:+.2%}"
        )

        # Determine if overall system requires retraining
        retraining_recommended = bool(
            categorical_psi >= 0.25
            or confidence_drift_detected
            or escalation_alert_triggered
        )

        return {
            "retraining_recommended": retraining_recommended,
            "metrics": numerical_drift_metrics,
            "concept_drift": {
                "intent_stability_index_psi": categorical_psi,
                "drift_level": psi_drift_level,
            },
            "safeguards": {
                "baseline_fallback_rate": base_fallback_rate,
                "production_fallback_rate": prod_fallback_rate,
                "fallback_rate_increase": fallback_rate_spike,
                "escalation_alert_triggered": escalation_alert_triggered,
            },
        }

    def generate_drift_visualization(
        self,
        production_df: pd.DataFrame,
        production_confidences: np.ndarray,
        baseline_confidences: np.ndarray,
        save_path: Path,
    ) -> None:
        """
        Creates a high-resolution, static comparison visual representing data drift
        trends across model prediction confidence and linguistic character counts.
        """
        prod_df = production_df.copy()
        prod_df["char_count"] = prod_df[self.text_col].astype(str).str.len()

        sns.set_theme(style="whitegrid")
        _fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        # Panel A: Confidence Score Drift Analysis
        df_conf = pd.DataFrame(
            {
                "Confidence": np.concatenate(
                    [baseline_confidences, production_confidences]
                ),
                "Dataset Split": ["Baseline (Training)"] * len(baseline_confidences)
                + ["Production (Live)"] * len(production_confidences),
            }
        )

        sns.kdeplot(
            data=df_conf,
            x="Confidence",
            hue="Dataset Split",
            fill=True,
            common_norm=False,
            palette="Set1",
            alpha=0.4,
            linewidth=2,
            ax=axes[0],
        )
        axes[0].axvline(
            0.60,
            color="crimson",
            linestyle="--",
            linewidth=1.5,
            label="Operating Fallback Threshold (0.60)",
        )
        axes[0].set_title(
            "Model Confidence Score Drift Comparison",
            fontsize=13,
            fontweight="bold",
            pad=15,
        )
        axes[0].set_xlabel("Prediction Probability / Confidence", fontsize=11)
        axes[0].set_ylabel("Kernel Density Estimate (KDE)", fontsize=11)
        axes[0].legend(loc="upper left")

        # Panel B: Linguistic Scale (Char Count) Distribution Shift
        base_chars = self.baseline_df["char_count"].values
        prod_chars = prod_df["char_count"].values

        df_chars = pd.DataFrame(
            {
                "Character Count": np.concatenate([base_chars, prod_chars]),
                "Dataset Split": ["Baseline (Training)"] * len(base_chars)
                + ["Production (Live)"] * len(prod_chars),
            }
        )

        sns.histplot(
            data=df_chars,
            x="Character Count",
            hue="Dataset Split",
            element="step",
            stat="density",
            common_norm=False,
            palette="viridis",
            alpha=0.3,
            linewidth=1.5,
            ax=axes[1],
        )
        axes[1].set_title(
            "Linguistic Context Scale Shift (Character Counts)",
            fontsize=13,
            fontweight="bold",
            pad=15,
        )
        axes[1].set_xlabel("Query Length (Characters)", fontsize=11)
        axes[1].set_ylabel("Density Distribution", fontsize=11)

        plt.suptitle(
            "Pinnacle Labs ML Monitoring - Offline Statistical Drift Diagnostics",
            fontsize=15,
            fontweight="bold",
            y=1.02,
        )
        plt.tight_layout()

        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Drift diagnostic plot successfully written to: {save_path}")
