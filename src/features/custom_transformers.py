# src/features/custom_transformers.py
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

class IQRClipper(BaseEstimator, TransformerMixin):
    def __init__(self, factor=1.5):
        self.factor = factor

    def fit(self, X, y=None):
        X = np.array(X).astype(float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        Q1 = np.percentile(X, 25, axis=0)
        Q3 = np.percentile(X, 75, axis=0)
        self.lower_ = Q1 - self.factor * (Q3 - Q1)
        self.upper_ = Q3 + self.factor * (Q3 - Q1)
        return self

    def transform(self, X):
        X = np.array(X).astype(float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        return np.clip(X, self.lower_, self.upper_)


class TopLocationsTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, min_count=100):
        self.min_count = min_count
        self.top_locations_ = None

    def fit(self, X, y=None):
        if 'location' not in X.columns:
            raise ValueError("Input must have 'location' column")
        counts = X['location'].value_counts()
        self.top_locations_ = counts[counts >= self.min_count].index.tolist()
        return self

    def transform(self, X):
        X_copy = X.copy()
        X_copy['location'] = X_copy['location'].apply(lambda x: x if x in self.top_locations_ else 'Other')
        return X_copy[['location']].values
