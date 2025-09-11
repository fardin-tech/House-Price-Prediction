import joblib
from src.logger import logging
import os
from sklearn.ensemble import RandomForestRegressor
import pandas as pd
import pickle
import numpy as np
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

def train_model(X_train: np.ndarray,y_train:np.ndarray) -> RandomForestRegressor:
    try:
        preprocessor = joblib.load('models/preprocessor.pkl')

        logging.info("Starting model training...")
        clf = RandomForestRegressor(n_estimators=10, random_state=42)
        X_train_transformed = preprocessor.fit_transform(X_train)
        joblib.dump(preprocessor, 'models/preprocessor.pkl')
        clf.fit(X_train_transformed, y_train)
        logging.info("Model training completed.")
        return clf
    except Exception as e:
        logging.error("Error during model training: %s", e)
        raise
def save_model(model, model_path: str):
    try:
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        joblib.dump(model, model_path)
        logging.info("Model saved successfully to %s", model_path)
    except Exception as e:
        logging.error("Error saving model to %s: %s", model_path, e)
        raise
def main():
    try:
        # parms = load_parms('params.yaml')
        train_data = load_data('data/processed/train_final.csv')
        X_train, y_train = train_data.drop(columns=['price']), train_data['price']

        clf=train_model(X_train, y_train)
        save_model(clf, os.path.join('models', 'model.pkl'))

    except Exception as e:
        logging.error("Error in Model Building process: %s", e)
        print(f'Error in Model Building process: {e}')

if __name__ == "__main__":
    main()