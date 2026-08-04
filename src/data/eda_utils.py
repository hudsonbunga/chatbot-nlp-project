"""
Utility module for performing Exploratory Data Analysis (EDA) on Natural Language Processing (NLP) datasets.
Specifically tailored for intent classification and text analysis in customer support tickets.

Includes:
1. Synthetic customer support data generator for out-of-the-box execution.
2. Object-Oriented NLPEdaAnalyzer for computing text metadata, checking missing values,
   duplicates, class imbalances, and generating interactive Plotly visualizations.
"""

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def generate_synthetic_data(num_samples: int = 1200) -> pd.DataFrame:
    """
    Generates a realistic synthetic customer support ticket dataset representing severe class imbalance,
    typical spelling typos, various text lengths, and target categories.

    Args:
        num_samples (int): The number of rows of synthetic data to generate.

    Returns:
        pd.DataFrame: A DataFrame with columns ['ticket_id', 'raw_text', 'intent']
    """
    np.random.seed(42)

    # Intentionally unbalanced classes to simulate real-world customer support
    intents = [
        "password_reset",  # Majority class (very frequent)
        "refund_request",  # Medium class
        "payment_issue",  # Medium class
        "delivery_status",  # Medium class
        "account_closure",  # Minority class
        "product_query",  # Minority class
        "human_agent",  # Tiny minority class (escalation)
    ]

    probabilities = [0.45, 0.20, 0.15, 0.12, 0.04, 0.03, 0.01]

    # Domain-specific templates for generating raw texts
    templates = {
        "password_reset": [
            "I forgot my password, can you help me reset it?",
            "how do i change my password? i got locked out.",
            "forgot password",
            "password reset link is not working, please assist ASAP.",
            "locked out of my account, help!",
            "cannot log in. says wrong password but i'm sure it is correct.",
            "i need a new password link.",
            "reset password please",
        ],
        "refund_request": [
            "I want my money back for the damaged product.",
            "how do i get a refund?",
            "I returned the item. When will I get my refund?",
            "refund request for order #99823",
            "unhappy with purchase. need full refund.",
            "the shoes do not fit, I want to return them and get a refund.",
            "where is my refund? it's been two weeks.",
        ],
        "payment_issue": [
            "My card was charged twice for the subscription.",
            "payment failed but money was deducted from my account.",
            "why was I charged $49.99 today?",
            "credit card declined during checkout.",
            "i am trying to pay but the payment gateway throws a 500 error.",
            "double charge on my visa card, please fix this.",
        ],
        "delivery_status": [
            "Where is my package? The tracking number says delivered but I don't see it.",
            "tracking order status for #29381.",
            "my order is delayed. when will it arrive?",
            "has my shipment left the warehouse yet?",
            "where is my order? order ID 112039.",
        ],
        "account_closure": [
            "I want to close my account permanently.",
            "delete my profile and user data please.",
            "cancel my subscription and close my account.",
            "how do i deactivate my profile?",
        ],
        "product_query": [
            "Is this item compatible with iPhone 15?",
            "does the jacket run small or is it true to size?",
            "what are the dimensions of the wooden dining table?",
            "do you have this dress in blue color and medium size?",
        ],
        "human_agent": [
            "let me speak to a human agent.",
            "connect me to a real person.",
            "human agent please.",
            "talk to supervisor.",
        ],
    }

    data: list[dict[str, Any]] = []

    for i in range(num_samples):
        intent = np.random.choice(intents, p=probabilities)
        template_list = templates[intent]
        raw_text = np.random.choice(template_list)

        # Inject some realistic noise (caps variations, punctuation noise, trailing spaces, null strings)
        noise_type = np.random.choice(
            ["none", "upper", "lower", "extra_spaces", "null_like"],
            p=[0.70, 0.10, 0.10, 0.08, 0.02],
        )
        if noise_type == "upper":
            raw_text = raw_text.upper()
        elif noise_type == "lower":
            raw_text = raw_text.lower()
        elif noise_type == "extra_spaces":
            raw_text = "   " + raw_text + "    "
        elif noise_type == "null_like":
            raw_text = np.random.choice(["", "N/A", "none", "   "])

        data.append(
            {"ticket_id": f"TKT-{i+10000:05d}", "raw_text": raw_text, "intent": intent}
        )

    return pd.DataFrame(data)


class NLPEdaAnalyzer:
    """
    An industry-standard exploratory data analysis class for text classification datasets.
    """

    def __init__(self, df: pd.DataFrame, text_col: str, target_col: str):
        """
        Initializes the analyzer with the target dataset and configuration.

        Args:
            df (pd.DataFrame): The input DataFrame.
            text_col (str): Name of the column containing raw text.
            target_col (str): Name of the column containing target class/labels.
        """
        self.df = df.copy()
        self.text_col = text_col
        self.target_col = target_col

        # Validate column presence
        if self.text_col not in self.df.columns:
            raise ValueError(f"Text column '{self.text_col}' not found in DataFrame.")
        if self.target_col not in self.df.columns:
            raise ValueError(
                f"Target column '{self.target_col}' not found in DataFrame."
            )

    def analyze_basic_health(self) -> dict[str, Any]:
        """
        Analyzes basic dataset statistics, including missing values and exact duplicates.

        Returns:
            Dict[str, Any]: Descriptive dictionary containing counts and proportions.
        """
        total_rows = len(self.df)

        # Missing values detection
        missing_text = self.df[self.text_col].isna().sum()
        missing_target = self.df[self.target_col].isna().sum()

        # Treat blank strings or spaces as empty as well
        empty_strings = (self.df[self.text_col].astype(str).str.strip() == "").sum()
        total_invalid_text = missing_text + empty_strings

        # Duplicates detection (on raw text)
        duplicate_rows_count = self.df.duplicated(subset=[self.text_col]).sum()

        health_metrics = {
            "total_records": total_rows,
            "missing_text_nan_count": int(missing_text),
            "missing_text_empty_string_count": int(empty_strings),
            "total_invalid_text_count": int(total_invalid_text),
            "invalid_text_percentage": float((total_invalid_text / total_rows) * 100),
            "missing_target_count": int(missing_target),
            "duplicate_text_count": int(duplicate_rows_count),
            "duplicate_text_percentage": float(
                (duplicate_rows_count / total_rows) * 100
            ),
        }

        logger.info(f"Basic dataset health analyzed: {health_metrics}")
        return health_metrics

    def engineer_text_metadata(self) -> pd.DataFrame:
        """
        Engineers numerical metadata columns derived from the raw text to analyze length,
        complexity, and potential outliers.

        Returns:
            pd.DataFrame: The internal DataFrame augmented with metadata columns.
        """
        # Fill missing values with empty strings temporarily to prevent method crashes
        temp_text = self.df[self.text_col].fillna("").astype(str)

        self.df["char_count"] = temp_text.apply(len)
        self.df["word_count"] = temp_text.apply(lambda x: len(x.split()))
        self.df["avg_word_length"] = np.where(
            self.df["word_count"] > 0,
            self.df["char_count"] / self.df["word_count"],
            0.0,
        )
        self.df["uppercase_ratio"] = temp_text.apply(
            lambda x: sum(1 for c in x if c.isupper()) / len(x) if len(x) > 0 else 0.0
        )

        logger.info(
            "Metadata features engineered successfully (char_count, word_count, avg_word_length, uppercase_ratio)."
        )
        return self.df

    def analyze_class_balance(self) -> pd.DataFrame:
        """
        Computes the target class distribution statistics.

        Returns:
            pd.DataFrame: A summary DataFrame showing counts and percentage of each class.
        """
        counts = self.df[self.target_col].value_counts(dropna=False)
        percentages = (
            self.df[self.target_col].value_counts(dropna=False, normalize=True) * 100
        )

        balance_df = (
            pd.DataFrame({"count": counts, "percentage": percentages})
            .reset_index()
            .rename(columns={"index": self.target_col})
        )

        # Identify minority class issues
        min_pct = balance_df["percentage"].min()
        max_pct = balance_df["percentage"].max()
        imbalance_ratio = max_pct / min_pct if min_pct > 0 else np.inf

        logger.info(
            f"Class imbalance checked. Imbalance ratio (Max/Min class): {imbalance_ratio:.2f}"
        )
        return balance_df

    def plot_class_distribution(self, save_path: Path | None = None) -> go.Figure:
        """
        Generates an interactive bar chart of class distributions using Plotly.

        Args:
            save_path (Optional[Path]): Directory path to save the interactive HTML file.

        Returns:
            go.Figure: The Plotly figure object.
        """
        balance_df = self.analyze_class_balance()

        # Sort classes by count descending
        balance_df = balance_df.sort_values(by="count", ascending=False)

        fig = px.bar(
            balance_df,
            x=self.target_col,
            y="count",
            text=balance_df["percentage"].apply(lambda x: f"{x:.1f}%"),
            title="Target Class Label Distribution & Severity of Imbalance",
            labels={
                self.target_col: "Customer Intent Category",
                "count": "Frequency (Number of Tickets)",
            },
            color="count",
            color_continuous_scale=px.colors.sequential.Tealgrn,
        )

        fig.update_traces(textposition="outside")
        fig.update_layout(
            template="plotly_white",
            xaxis_tickangle=-30,
            yaxis_title="Count of Tickets",
            coloraxis_showscale=False,
            height=500,
        )

        if save_path:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.write_html(str(save_path))
            logger.info(f"Saved interactive class distribution chart to {save_path}")

        return fig

    def plot_text_metrics_distribution(
        self, save_path: Path | None = None
    ) -> go.Figure:
        """
        Plots histograms and box plots of engineered text metadata (word count and char count)
        stratified by intent to find length patterns and extreme outliers.

        Args:
            save_path (Optional[Path]): Filepath to save the interactive HTML report.

        Returns:
            go.Figure: Plotly subplot figure object.
        """
        if "word_count" not in self.df.columns:
            self.engineer_text_metadata()

        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=False,
            vertical_spacing=0.15,
            subplot_titles=(
                "Word Count Distribution across All Tickets",
                "Text Length (Word Count) Box Plot by Customer Intent",
            ),
        )

        # Histogram of Word Counts
        hist_fig = px.histogram(
            self.df, x="word_count", color_discrete_sequence=["#16a085"], nbins=30
        )
        for trace in hist_fig.data:
            fig.add_trace(trace, row=1, col=1)

        # Boxplot of Word Counts stratified by intent
        box_fig = px.box(
            self.df,
            x=self.target_col,
            y="word_count",
            color=self.target_col,
            color_discrete_sequence=px.colors.qualitative.Safe,
        )
        for trace in box_fig.data:
            fig.add_trace(trace, row=2, col=1)

        fig.update_layout(
            title_text="NLP Text Metadata Diagnostics & Intent Structural Patterns",
            template="plotly_white",
            showlegend=False,
            height=850,
        )

        fig.update_xaxes(title_text="Word Count", row=1, col=1)
        fig.update_yaxes(title_text="Ticket Frequency", row=1, col=1)

        fig.update_xaxes(
            title_text="Customer Intent Category", row=2, col=1, tickangle=-20
        )
        fig.update_yaxes(title_text="Word Count", row=2, col=1)

        if save_path:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.write_html(str(save_path))
            logger.info(
                f"Saved interactive text metrics diagnostics chart to {save_path}"
            )

        return fig

    def extract_top_ngrams(self, n: int = 1, top_k: int = 15) -> pd.DataFrame:
        """
        Performs high-performance, lightweight tokenization to compute top N-grams
        without external heavy library dependencies like NLTK or SpaCy.

        Args:
            n (int): N-gram size (1 for unigram, 2 for bigram, etc.).
            top_k (int): Number of top N-grams to extract.

        Returns:
            pd.DataFrame: A DataFrame with columns ['ngram', 'count']
        """
        # Fill NaN and remove noise
        texts = self.df[self.text_col].fillna("").astype(str).str.lower()

        # Clean special chars, preserve spaces
        clean_texts = texts.str.replace(r"[^\w\s]", "", regex=True)

        ngram_counts: dict[str, int] = {}

        # Simple stop words lists for customer support context to clean top results
        stop_words = {
            "i",
            "me",
            "my",
            "myself",
            "we",
            "our",
            "ours",
            "ourselves",
            "you",
            "your",
            "yours",
            "he",
            "she",
            "it",
            "they",
            "them",
            "what",
            "which",
            "who",
            "whom",
            "this",
            "that",
            "these",
            "those",
            "am",
            "is",
            "are",
            "was",
            "were",
            "be",
            "been",
            "being",
            "have",
            "has",
            "had",
            "having",
            "do",
            "does",
            "did",
            "doing",
            "a",
            "an",
            "the",
            "and",
            "but",
            "if",
            "or",
            "because",
            "as",
            "until",
            "while",
            "of",
            "at",
            "by",
            "for",
            "with",
            "about",
            "against",
            "between",
            "into",
            "through",
            "during",
            "before",
            "after",
            "above",
            "below",
            "to",
            "from",
            "up",
            "down",
            "in",
            "out",
            "on",
            "off",
            "over",
            "under",
            "again",
            "further",
            "then",
            "once",
            "here",
            "there",
            "when",
            "where",
            "why",
            "how",
            "all",
            "any",
            "both",
            "each",
            "few",
            "more",
            "most",
            "other",
            "some",
            "such",
            "no",
            "nor",
            "only",
            "own",
            "same",
            "so",
            "than",
            "too",
            "very",
            "s",
            "t",
            "can",
            "will",
            "just",
            "don",
            "should",
            "now",
        }

        for text in clean_texts:
            tokens = [t for t in text.split() if t and t not in stop_words]
            if len(tokens) >= n:
                for idx in range(len(tokens) - n + 1):
                    ngram = " ".join(tokens[idx : idx + n])
                    ngram_counts[ngram] = ngram_counts.get(ngram, 0) + 1

        sorted_ngrams = sorted(
            ngram_counts.items(), key=lambda item: item[1], reverse=True
        )[:top_k]

        ngram_df = pd.DataFrame(sorted_ngrams, columns=["ngram", "count"])
        logger.info(f"Extracted top {top_k} N-grams (n={n}).")
        return ngram_df

    def plot_top_ngrams(
        self, n: int = 1, top_k: int = 15, save_path: Path | None = None
    ) -> go.Figure:
        """
        Plots a horizontal bar chart of the most frequent clean N-grams.

        Args:
            n (int): N-gram size.
            top_k (int): Number of top items to plot.
            save_path (Optional[Path]): Filepath to save interactive HTML file.

        Returns:
            go.Figure: Plotly figure object.
        """
        ngram_df = self.extract_top_ngrams(n=n, top_k=top_k)

        # Sort ascending for horizontal bar chart display
        ngram_df = ngram_df.sort_values(by="count", ascending=True)

        n_label = "Unigrams" if n == 1 else "Bigrams" if n == 2 else f"{n}-Grams"

        fig = px.bar(
            ngram_df,
            x="count",
            y="ngram",
            orientation="h",
            title=f"Top {top_k} Most Frequent Clean {n_label} (Excluding Stop Words)",
            labels={"count": "Frequency Count", "ngram": "N-gram Term"},
            color="count",
            color_continuous_scale=px.colors.sequential.Peach,
        )

        fig.update_layout(
            template="plotly_white", coloraxis_showscale=False, height=500
        )

        if save_path:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.write_html(str(save_path))
            logger.info(f"Saved interactive top {n}-gram chart to {save_path}")

        return fig
