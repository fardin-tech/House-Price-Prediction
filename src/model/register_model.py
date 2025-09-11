import json
import mlflow
from src.logger import logging
import os
import dagshub

import warnings
warnings.simplefilter("ignore", UserWarning)
warnings.filterwarnings("ignore")

# dagshub_token=os.getenv("DAGSHUB_TOKEN")
# if not dagshub_token:
#     raise EnvironmentError("DAGSHUB_TOKEN environment variable not set")

# os.environ["MLFLOW_TRACKING_USERNAME"] = "fardin79"
# os.environ["MLFLOW_TRACKING_PASSWORD"] = dagshub_token 


mlflow.set_tracking_uri("https://dagshub.com/fardin79/House-Price-Prediction.mlflow")
dagshub.init(repo_owner='fardin79', repo_name='House-Price-Prediction', mlflow=True)

def load_model_info(file_path:str)->dict:
    """Load model information from a JSON file"""
    try:
        with open(file_path, 'r') as file:
            model_info = json.load(file)
        logging.debug(f"Model information loaded from {file_path}")
        return model_info
    except FileNotFoundError:
        logging.error(f"File not found: {file_path}")
        raise
    except Exception as e:
        logging.error(f"Error loading model information: {e}")
        raise
def register_model(model_name:str,model_info:dict):
    """Register the model in MLflow Model Registry"""
    try:
        model_uri = f"runs:/{model_info['run_id']}/{model_info['model_path']}"

        # Register the model
        model_version = mlflow.register_model(model_uri, model_name)
        
        # Transition the model to 'Production' stage
        client = mlflow.tracking.MlflowClient()
        client.transition_model_version_stage(
            name=model_name,
            version=model_version.version,
            stage="Staging",
        )

        logging.info(f"Model {model_name} version {model_version.version} registered and transitioned to Staging stage.")
    except Exception as e:
        logging.error(f"Error registering model: {e}")
        raise
def main():
    try:
        model_info_path = 'reports/experiment_info.json'
        model_info = load_model_info(model_info_path)

        model_name = "my_model"
        register_model(model_name,model_info)
    except Exception as e:
        logging.error('Failed to complete the model registration process: %s', e)
        print(f'Failed to complete the model registration process: {e}')

if __name__ == "__main__":
    main()