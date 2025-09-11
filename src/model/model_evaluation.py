from flask import json
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score,root_mean_squared_error
import joblib
import os
import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature
import dagshub
import os
from src.logger import logging

# Below code block is for production use 

# Set up DagsHub credentials for mlflow tracking
# dagshub_token=os.getenv("DAGSHUB_TOKEN")
# if not dagshub_token:
#     raise EnvironmentError("DAGSHUB_TOKEN environment variable not set")

# os.environ["DAGSHUB_TOKEN"] = dagshub_token
dagshub.init(repo_owner='fardin79', repo_name='House-Price-Prediction', mlflow=True)
repo_owner = "fardin79"
repo_name = "House-Price-Prediction"

mlflow.set_tracking_uri(f"https://dagshub.com/{repo_owner}/{repo_name}.mlflow")

# Set the experiment name
mlflow.set_experiment("house-price-prediction")

def load_model(model_path: str):
    """Load a trained model from a file."""
    try:
        model = joblib.load(model_path)
        logging.info("Model loaded successfully from %s", model_path)
        return model
    except FileNotFoundError as e:
        logging.error("Model file not found: %s", e)
        raise
    except Exception as e:
        logging.error("Unexpected error loading model: %s", e)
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
def evaluate_model(clf,y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Evaluate the model using MAE, RMSE, and R² metrics."""
    try:
        mae = mean_absolute_error(y_true, y_pred)
        rmse = root_mean_squared_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        
        logging.info("Model evaluation metrics calculated successfully.")
        return {
            'MSE': mse,
            'MAE': mae,
            'RMSE': rmse,
            'R2': r2,
        }
    except Exception as e:
        logging.error("Error evaluating model: %s", e)
        raise
def save_metrics(metrics: dict, file_path: str):
    """Save evaluation metrics to a Json file."""
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, 'w') as f:
            json.dump(metrics, f, indent=4)
        logging.info("Metrics saved successfully to %s", file_path)
    except Exception as e:
        logging.error("Error saving metrics to %s: %s", file_path, e)
        raise

def save_model_info(run_id: str, model_path: str, file_path: str):
    """Save model information to a Json file."""
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        model_info = {
            'run_id': run_id,
            'model_path': model_path
        }
        with open(file_path, 'w') as f:
            json.dump(model_info, f, indent=4)
        logging.info("Model info saved successfully to %s", file_path)
    except Exception as e:
        logging.error("Error saving model info to %s: %s", file_path, e)
        raise
def main():
    mlflow.set_experiment("house-price-prediction")
    with mlflow.start_run():
        try:
            # parms = load_parms('params.yaml')
            test_data = load_data('data/processed/test_final.csv')
            model = load_model('models/model.pkl')
            X_test, y_test = test_data.drop(columns=['price']), test_data['price']
            preprocessor = joblib.load('models/preprocessor.pkl')
            X_test_transformed = preprocessor.transform(X_test)
            signature = infer_signature(X_test_transformed, model.predict(X_test_transformed))
            y_pred = model.predict(X_test_transformed)
            metrics = evaluate_model(model, y_test, y_pred)
            save_metrics(metrics, 'models\metrics.json')
            print("Model evaluation metrics:", metrics)
            for metric_name, metric_value in metrics.items():
                print(f"{metric_name}: {metric_value}")
                mlflow.log_metric(metric_name, metric_value)
            if hasattr(model,'get_params'):
                parms=model.get_params()
                for parm_name, param_value in parms.items():
                    mlflow.log_param(parm_name, param_value)
            save_model_info(mlflow.active_run().info.run_id,'models/model.pkl','reports/experiment_info.json')

            mlflow.log_params(model.get_params())
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(model, "model",signature=signature)
            logging.info("Model and metrics logged to MLflow successfully.")
        except Exception as e:
            logging.error("Failed to complete the model evaluation process: %s", e)
            print(f'Error in model evaluation process: {e}')

if __name__ == "__main__":
    main()