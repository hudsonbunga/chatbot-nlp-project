import logging
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score, recall_score

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class ModelFairnessAuditor:
    """
    A custom, production-grade model fairness auditor for text classification pipelines.
    Evaluates potential systemic performance disparities across linguistic subgroups
    (e.g., Standard/Formal vs. Messy/Informal/Non-Native syntax).
    """

    def __init__(self, feature_pipeline: Any, label_encoder: Any, model: Any):
        self.feature_pipeline = feature_pipeline
        self.label_encoder = label_encoder
        self.model = model

    def evaluate_fairness(
        self, df: pd.DataFrame, text_col: str, target_col: str, sensitive_col: str
    ) -> dict[str, Any]:
        """
        Performs a comprehensive multi-group fairness audit across a designated sensitive slice.
        """
        classes = list(self.label_encoder.classes_)

        # Transform inputs and extract predictions
        X_feat = self.feature_pipeline.transform(df)
        y_true_enc = self.label_encoder.transform(df[target_col])
        y_pred_enc = self.model.predict(X_feat)
        y_prob = self.model.predict_proba(X_feat)

        df_audit = df.copy()
        df_audit["y_true_enc"] = y_true_enc
        df_audit["y_pred_enc"] = y_pred_enc
        df_audit["max_prob"] = np.max(y_prob, axis=1)

        groups = df_audit[sensitive_col].unique()
        logger.info(f"Auditing fairness across subgroups: {list(groups)}")

        group_metrics = {}
        for group in groups:
            df_g = df_audit[df_audit[sensitive_col] == group]
            y_t_g = df_g["y_true_enc"].values
            y_p_g = df_g["y_pred_enc"].values

            acc = accuracy_score(y_t_g, y_p_g)
            macro_f1 = f1_score(y_t_g, y_p_g, average="macro")
            weighted_f1 = f1_score(y_t_g, y_p_g, average="weighted")

            # Per-class recall (Equal Opportunity metric)
            per_class_recall = {}
            for i, c_name in enumerate(classes):
                indices = np.where(y_t_g == i)[0]
                if len(indices) > 0:
                    rec = recall_score(
                        y_t_g[indices], y_p_g[indices], average="macro", zero_division=0
                    )
                    per_class_recall[c_name] = float(rec)
                else:
                    per_class_recall[c_name] = (
                        1.0  # Safe default if class is missing in group
                    )

            # Average confidence score
            avg_conf = float(np.mean(df_g["max_prob"]))

            group_metrics[group] = {
                "sample_count": len(df_g),
                "accuracy": float(acc),
                "macro_f1": float(macro_f1),
                "weighted_f1": float(weighted_f1),
                "avg_confidence": avg_conf,
                "equal_opportunity_recall": per_class_recall,
            }

        # Calculate Fairness Ratios and Differences (using the largest group or standard baseline as privileged)
        # For simplicity, we treat the group with the highest sample count as the privileged/reference group
        counts = {g: group_metrics[g]["sample_count"] for g in groups}
        privileged_group = max(counts, key=counts.get)
        unprivileged_groups = [g for g in groups if g != privileged_group]

        fairness_gaps = {}
        for unp_group in unprivileged_groups:
            # Demographic Parity: difference in selection rates or average confidence
            conf_diff = (
                group_metrics[privileged_group]["avg_confidence"]
                - group_metrics[unp_group]["avg_confidence"]
            )
            f1_ratio = group_metrics[unp_group]["macro_f1"] / (
                group_metrics[privileged_group]["macro_f1"] + 1e-9
            )
            acc_diff = (
                group_metrics[privileged_group]["accuracy"]
                - group_metrics[unp_group]["accuracy"]
            )

            # Equal Opportunity Gaps across classes
            equal_opp_gaps = {}
            for c_name in classes:
                priv_rec = group_metrics[privileged_group]["equal_opportunity_recall"][
                    c_name
                ]
                unpriv_rec = group_metrics[unp_group]["equal_opportunity_recall"][
                    c_name
                ]
                equal_opp_gaps[c_name] = float(priv_rec - unpriv_rec)

            fairness_gaps[unp_group] = {
                "disparate_impact_f1_ratio": float(f1_ratio),
                "demographic_confidence_parity_difference": float(conf_diff),
                "accuracy_difference": float(acc_diff),
                "equal_opportunity_recall_difference": equal_opp_gaps,
            }

        return {
            "privileged_group": privileged_group,
            "subgroup_metrics": group_metrics,
            "fairness_disparities": fairness_gaps,
        }


def plot_fairness_disparities_png(
    audit_summary: dict[str, Any], save_path: Path
) -> None:
    """
    Plots a professional vertical comparison of accuracy and macro-f1 across subgroups to show bias or parity.
    """
    subgroups = list(audit_summary["subgroup_metrics"].keys())
    accuracies = [audit_summary["subgroup_metrics"][sg]["accuracy"] for sg in subgroups]
    f1s = [audit_summary["subgroup_metrics"][sg]["macro_f1"] for sg in subgroups]

    df_plot = pd.DataFrame(
        {
            "Linguistic Subgroup": subgroups + subgroups,
            "Score": accuracies + f1s,
            "Metric": ["Accuracy"] * len(subgroups)
            + ["Macro F1-Score"] * len(subgroups),
        }
    )

    plt.figure(figsize=(10, 6))
    sns.set_theme(style="whitegrid")

    ax = sns.barplot(
        data=df_plot,
        x="Linguistic Subgroup",
        y="Score",
        hue="Metric",
        palette="viridis",
        edgecolor="black",
    )

    plt.title(
        "Model Parity Audit (Linguistic Subgroup Performance)", fontsize=14, pad=15
    )
    plt.ylabel("Performance Score", fontsize=12)
    plt.xlabel("Linguistic Subgroup / Dialect Context", fontsize=12)
    plt.ylim([0.0, 1.1])

    # Annotate heights
    for p in ax.patches:
        height = p.get_height()
        if height > 0:
            ax.annotate(
                f"{height:.2%}",
                (p.get_x() + p.get_width() / 2.0, height + 0.02),
                ha="center",
                va="center",
                xytext=(0, 5),
                textcoords="offset points",
                fontsize=9,
                fontweight="bold",
            )

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved fairness evaluation barplot to: {save_path}")
