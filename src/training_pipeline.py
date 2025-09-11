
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
from src.features.custom_transformers import IQRClipper, TopLocationsTransformer
import yaml
import joblib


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

        logging.info("Train and Test data transformed successfully.")

    except Exception as e:
        logging.error("Error in traning pipline process: %s", e)
        print(f'Error in traning pipline process: {e}')

if __name__ == "__main__":
    main()