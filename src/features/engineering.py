"""Feature engineering: text vectorisation, vendor encoding, amount features."""

import re

import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder

from src.config import TEXT_MAX_FEATURES, TEXT_NGRAM_RANGE, TEXT_MIN_DF

def clean_text(text: str) -> str:
    """Lower-case, strip dates/numbers patterns, collapse whitespace."""
    text = text.lower()
    # Remove standalone date-like tokens (e.g. 0226, 1225-0227)
    text = re.sub(r"\b\d{4}[-/]?\d{0,4}\b", " ", text)
    text = re.sub(r"[^a-z\s/&\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

class FeatureBuilder:
    """Builds a combined sparse feature matrix from raw DataFrame columns.

    Features:
        1. TF-IDF on ``itemName``
        2. TF-IDF on ``itemDescription``
        3. TF-IDF on combined text (name + description)
        4. Vendor ID (label-encoded, one-hot via sparse column)
        5. Numeric: log-amount, absolute amount, sign indicator
    """

    def __init__(self):
        self.tfidf_name = TfidfVectorizer(
            max_features=TEXT_MAX_FEATURES,
            ngram_range=TEXT_NGRAM_RANGE,
            min_df=TEXT_MIN_DF,
            sublinear_tf=True,
        )
        self.tfidf_desc = TfidfVectorizer(
            max_features=TEXT_MAX_FEATURES,
            ngram_range=TEXT_NGRAM_RANGE,
            min_df=TEXT_MIN_DF,
            sublinear_tf=True,
        )
        self.tfidf_combined = TfidfVectorizer(
            max_features=TEXT_MAX_FEATURES * 2,
            ngram_range=TEXT_NGRAM_RANGE,
            min_df=TEXT_MIN_DF,
            sublinear_tf=True,
        )
        self.vendor_encoder = LabelEncoder()
        self._is_fitted = False

    @staticmethod
    def _prepare_text(df: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
        name_clean = df["itemName"].fillna("").apply(clean_text)
        desc_clean = df["itemDescription"].fillna("").apply(clean_text)
        combined = name_clean + " " + desc_clean
        return name_clean, desc_clean, combined

    @staticmethod
    def _numeric_features(df: pd.DataFrame) -> csr_matrix:
        amt = df["itemTotalAmount"].values.astype(float)
        log_amt = np.log1p(np.abs(amt)).reshape(-1, 1)
        sign = np.sign(amt).reshape(-1, 1)
        # Normalise log_amt to [0, 1] range to match TF-IDF scale
        max_log = log_amt.max() if log_amt.max() > 0 else 1.0
        log_amt_norm = log_amt / max_log
        return csr_matrix(np.hstack([log_amt_norm, sign]))

    def _vendor_features(self, df: pd.DataFrame, fit: bool) -> csr_matrix:
        vendors = df["vendorId"].fillna("__UNKNOWN__").values
        if fit:
            # Ensure __UNKNOWN__ is always in the vocabulary
            all_vendors = np.append(vendors, "__UNKNOWN__")
            self.vendor_encoder.fit(all_vendors)

        # Handle unseen vendors at transform time
        classes = set(self.vendor_encoder.classes_)
        vendors_safe = np.array([v if v in classes else "__UNKNOWN__" for v in vendors])
        encoded = self.vendor_encoder.transform(vendors_safe)

        n_vendors = len(self.vendor_encoder.classes_)
        from scipy.sparse import lil_matrix

        ohe = lil_matrix((len(encoded), n_vendors), dtype=np.float32)
        for i, v in enumerate(encoded):
            ohe[i, v] = 1.0
        return ohe.tocsr()

    def fit_transform(self, df: pd.DataFrame) -> csr_matrix:
        """Fit all transformers and return the feature matrix."""
        name_clean, desc_clean, combined = self._prepare_text(df)

        X_name = self.tfidf_name.fit_transform(name_clean)
        X_desc = self.tfidf_desc.fit_transform(desc_clean)
        X_comb = self.tfidf_combined.fit_transform(combined)
        X_vendor = self._vendor_features(df, fit=True)
        X_num = self._numeric_features(df)

        self._is_fitted = True
        return hstack([X_name, X_desc, X_comb, X_vendor, X_num], format="csr")

    def transform(self, df: pd.DataFrame) -> csr_matrix:
        """Transform new data using already-fitted transformers."""
        assert self._is_fitted, "Call fit_transform first."
        name_clean, desc_clean, combined = self._prepare_text(df)

        X_name = self.tfidf_name.transform(name_clean)
        X_desc = self.tfidf_desc.transform(desc_clean)
        X_comb = self.tfidf_combined.transform(combined)
        X_vendor = self._vendor_features(df, fit=False)
        X_num = self._numeric_features(df)

        return hstack([X_name, X_desc, X_comb, X_vendor, X_num], format="csr")
