
from copyreg import pickle
import os
from src.logger import logging
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.discriminant_analysis import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer
import yaml
import joblib

class IQRClipper(BaseEstimator, TransformerMixin):
    def __init__(self, factor=1.5):
        self.factor = factor
    
    def fit(self, X, y=None):
        X = np.array(X).astype(float)
        if X.ndim == 1:  # Make sure it's 2D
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

        clipped = np.clip(X, self.lower_, self.upper_)
        return clipped
class TopLocationsTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, min_count=100):
        self.min_count = min_count
        self.top_locations_ = None

    def fit(self, X, y=None):
        if 'location' not in X.columns:
            raise ValueError("Input DataFrame must contain 'location' column.")
        counts = X['location'].value_counts()
        self.top_locations_ = counts[counts >= self.min_count].index.tolist()
        return self

    def transform(self, X):
        X_copy = X.copy()
        X_copy['location'] = X_copy['location'].apply(lambda x: x if x in self.top_locations_ else 'Other')
        # Return as 2D array for scikit-learn
        return X_copy[['location']].values


def load_config(config_path='config/config.yaml'):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def make_pipeline() -> ColumnTransformer:

    try:
        # Numerical features
        numeric_features = ['total_sqft','balcony', 'sqft_per_room','bath_per_room','total_components','area_type_num']

        numeric_pipe = Pipeline([
            ('clip', IQRClipper()),
            ('transfomed', QuantileTransformer(output_distribution='normal')),
            ('Scaling', StandardScaler())
            ])

        location_pipe = Pipeline([
            ('top_loc', TopLocationsTransformer(min_count=5)),
            ('onehot', OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False))
        ])

        cat_pipe = Pipeline([
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])

        preprocessor = ColumnTransformer(
            transformers=[
                ('location', location_pipe, ['location']),
                ('cat', cat_pipe, ['area_type','size_type']),
                ('num', numeric_pipe, numeric_features),
            ],
            remainder='passthrough'  # Only explicitly transformed features are kept
        )
        joblib.dump(preprocessor, 'models/preprocessor.pkl')
        logging.info("Pipeline created successfully.")
        return preprocessor
    except Exception as e:
        logging.error("Error creating pipeline: %s", e)
        raise

def save_data(df: pd.DataFrame, file_path: str):
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        df.to_csv(file_path, index=False)
        logging.info("Data saved successfully to %s", file_path)
    except Exception as e:
        logging.error("Error saving data to %s: %s", file_path, e)
        raise
def load_data(file_path: str) -> pd.DataFrame:
    """Load data from a CSV file."""
    try:
        df = pd.read_csv(file_path)
        logging.info("Data loaded successfully from %s", file_path)
        return df
    except FileNotFoundError as e:
        logging.error("Data file not found: %s", e)
        raise
    except pd.errors.EmptyDataError as e:
        logging.error("No data: %s", e)
        raise
    except pd.errors.ParserError as e:
        logging.error("Error parsing data: %s", e)
        raise
    except Exception as e:
        logging.error("Unexpected error loading data: %s", e)
        raise
def main():
    try:
        # parms = load_parms('params.yaml')
        train_data = load_data('data/processed/train_final.csv')
        test_data = load_data('data/processed/test_final.csv')

        preprocessor = make_pipeline()
        X_train = preprocessor.fit_transform(train_data)
        X_test = preprocessor.transform(test_data)

        logging.info("Train and Test data transformed successfully.")

    except Exception as e:
        logging.error("Error in traning pipline process: %s", e)
        print(f'Error in traning pipline process: {e}')

if __name__ == "__main__":
    main()