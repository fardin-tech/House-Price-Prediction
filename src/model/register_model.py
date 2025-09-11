import json
import mlflow
from src.logger import logging
import os
import dagshub

import warnings
warnings.filterwarnings("ignore",UserWarning)
warnings.filterwarnings("ignore")

dagshub_token=os.getenv("DAGSHUB_TOKEN")
if not dagshub_token:
    raise EnvironmentError("DAGSHUB_TOKEN environment variable not set")

os.environ["DAGSHUB_TOKEN"] = dagshub_token
os.environ["MLFLOW_TRACKING_USERNAME"] = "fardin79"
os.environ["MLFLOW_TRACKING_PASSWORD"] = dagshub_token 

da