import numpy as np
import pandas as pd

import os
from sklearn.model_selection import train_test_split
import yaml
from src.logger import logging
# from src.connections import s3_connection


def load_parms(parms_path:str)->dict:
    """"Load parameters from a YAML file."""
    try:
        with open(parms_path, 'r') as file:
            parms = yaml.safe_load(file)
        logging.info(f"Parameters loaded from {parms_path}")
        return parms
    except FileNotFoundError as e:
        logging.error(f"File not found: {e}")
        raise
    except yaml.YAMLError as e:
        logging.error(f"Error parsing YAML file: {e}")
        raise
    except Exception as e:
        logging.error(f"Unexpected error: {e}")
        raise
def load_data(data_url:str)->pd.DataFrame:
    """Load data from a CSV file."""
    try:
        df = pd.read_csv(data_url)
        logging.info(f"Data loaded from {data_url} with shape {df.shape}")
        return df
    except FileNotFoundError as e:
        logging.error(f"File not found: {e}")
        raise
    except pd.errors.ParserError as e:
        logging.error(f"No data: {e}")
        raise
    except Exception as e:
        logging.error(f"Unexpected error while loading the data: {e}")
        raise

def preprocess_data(df:pd.DataFrame,params:dict)->pd.DataFrame:
    """Preprocess the data,"""
    try:
        logging.info("pre-processing...")
        df.drop(columns=['society','availability'],inplace=True)
        df.drop_duplicates(inplace=True)
        df.dropna(inplace=True)
        upper=df['price'].quantile(params['data_ingestion']['upper_limit'])
        lower=df['price'].quantile(params['data_ingestion']['lower_limit'])
        df=df[(df['price']>lower)&(df['price']<upper)]
        df=df[~(df['total_sqft'].astype(str).str.contains('[a-zA-Z]'))]

        return df
    except KeyError as e:
        logging.error("Missing columns in the dataframe: %s", e)
        raise
    except Exception as e:
        logging.error(f"Unexpected error during preprocessing: {e}")
        raise

def save_data(train_data:pd.DataFrame,test_data:pd.DataFrame,data_path:str)->None:
    """Save train and test data to CSV files."""
    try:
        raw_data_path = os.path.join(data_path, 'raw')
        os.makedirs(raw_data_path, exist_ok=True)
        train_data.to_csv(os.path.join(raw_data_path, 'train.csv'), index=False)
        test_data.to_csv(os.path.join(raw_data_path, 'test.csv'), index=False)
        logging.debug("Train and test data saved to %s' raw_data_path")
    except Exception as e:
        logging.error("Unexpected error while saving data: %s", e)
        raise

def main():
    try:
        # parms = load_parms(parms_path='params.yaml')
        # test_size=parms['data_ingestion']['test_size']
        test_size=0.2
        df=load_data(data_url="https://raw.githubusercontent.com/fardin-tech/datasets/refs/heads/main/Bengaluru_House_Data.csv")
        params=load_parms('params.yaml')
        final_df=preprocess_data(df,params)
        train_data,test_data=train_test_split(final_df,test_size=params['data_ingestion']['test_size'],random_state=params['data_ingestion']['random_state'])
        save_data(train_data,test_data,data_path='./data')
    except Exception as e:
        logging.error("Failed to complete data ingestion process: %s", e)
        print(f"Error: {e}")

if __name__ =='__main__':
    main()