import pickle
import numpy as np
import pandas as pd
import os
import yaml
from src.logger import logging
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import QuantileTransformer, StandardScaler,OneHotEncoder
from sklearn.base import BaseEstimator, TransformerMixin


def load_parms(parms_path: str) -> dict:
    """Load parameters from a YAML file."""
    try:
        with open(parms_path, 'r') as file:
            parms = yaml.safe_load(file)
        logging.info("Parameters loaded successfully from %s", parms_path)
        return parms
    except FileNotFoundError as e:
        logging.error("Parameter file not found: %s", e)
        raise
    except yaml.YAMLError as e:
        logging.error("Error parsing YAML file: %s", e)
        raise
    except Exception as e:
        logging.error("Unexpected error loading parameters: %s", e)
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
        
        # Store locations with counts >= min_count
        location_counts = X['location'].value_counts()
        self.top_locations_ = location_counts[location_counts >= self.min_count].index.tolist()
        
        return self

    def transform(self, X):
        if 'location' not in X.columns:
            raise ValueError("Input DataFrame must contain 'location' column.")
        
        X = X.copy()
        X['location'] = X['location'].apply(lambda x: x if x in self.top_locations_ else 'Other')
        return X
def apply_feature_engineering(train_data: pd.DataFrame, test_data: pd.DataFrame, count_location: int) -> pd.DataFrame:
    """Apply feature engineering to the DataFrame."""
    try:
        # Extract number part
        train_data['size_num'] = train_data['size'].str.extract('(\d+)').astype(int)
        test_data['size_num'] = test_data['size'].str.extract('(\d+)').astype(int)
        # Extract string part (non-digit text)
        train_data['size_type'] = train_data['size'].str.extract('([A-Za-z]+)')
        test_data['size_type'] = test_data['size'].str.extract('([A-Za-z]+)')

        train_data['sqft_per_room'] = train_data['total_sqft'] / (train_data['size_num'] + 1)
        test_data['sqft_per_room']  = test_data['total_sqft'] / (test_data['size_num'] + 1)

        train_data['bath_per_room'] = train_data['bath'] / (train_data['size_num'] + 1)
        test_data['bath_per_room']  = test_data['bath'] / (test_data['size_num'] + 1)


        train_data['total_components'] = train_data['size_num'] + train_data['bath']
        test_data['total_components']  = test_data['size_num'] + test_data['bath'] 
        area_mapping = {
        'Plot  Area': 1.0,          # highest avg price
        'Carpet  Area': 0.7,
        'Built-up  Area': 0.65,
        'Super built-up  Area': 0.6  # lowest avg price
        }
        # Map numeric values to train/test
        train_data['area_type_num'] = train_data['area_type'].map(area_mapping)
        test_data['area_type_num'] = test_data['area_type'].map(area_mapping)
        train_data.drop(columns=['size','bath','size_num'],inplace=True)
        test_data.drop(columns=['size','bath','size_num'],inplace=True)

        return train_data, test_data
    except pd.KeyError as e:
        logging.error("Missing expected column in data: %s", e)
        raise
    except Exception as e:
        logging.error("Error during feature engineering: %s", e)
        raise

def make_pipeline(parms: dict):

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
        pickle.dump(preprocessor, open('.\models\preprocessor.pkl', 'wb'))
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
        train_data = load_data('data/interim/train_processed.csv')
        test_data = load_data('data/interim/test_processed.csv')

        train_df, test_df = apply_feature_engineering(train_data, test_data,count_location=3)
        save_data(train_df, os.path.join('.\data', 'processed', 'train_final.csv'))
        save_data(test_df, os.path.join('.\data', 'processed', 'test_final.csv'))

    except Exception as e:
        logging.error("Error in feature engineering process: %s", e)
        print(f'Error in feature engineering process: {e}')

if __name__ == "__main__":
    main()