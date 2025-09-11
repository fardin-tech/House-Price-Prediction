import os
import re
import pandas as pd
from src.logger import logging


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Preprocess the data."""
    def convert_to_sqft(x):
        x = str(x).replace(',', '').strip()
        
        # Extract numbers
        nums = re.findall(r"[\d\.]+", x)
        if not nums:
            return None

        # Handle range like '210-230'
        if '-' in x and len(nums) >= 2:
            val = (float(nums[0]) + float(nums[1])) / 2
        else:
            val = float(nums[0])
        return val
    def clean_location(loc):
        loc = re.sub(r'(layout|phase|extension|industrial area|road|block|colony|main road|cross|stage|near|sector|\d+)', '', loc.lower())
        return re.sub(r'\s+', ' ', loc).strip()

    df['total_sqft'] = df['total_sqft'].apply(convert_to_sqft)
    df['location'] = df['location'].apply(clean_location)

    return df


def main():
    try:
        # Fetch the data from the data/raw

        train_data=pd.read_csv(r"./data/raw/train.csv")
        test_data=pd.read_csv(r"./data/raw/test.csv")
        logging.info('data loaded properly')

        train_preprocessed=preprocess_dataframe(train_data)
        test_preprocessed=preprocess_dataframe(test_data)
        # store the data inside data/processed
        data_path=os.path.join('.\data','interim')
        os.makedirs(data_path,exist_ok=True)
        train_preprocessed.to_csv(os.path.join(data_path,'train_processed.csv'),index=False)
        test_preprocessed.to_csv(os.path.join(data_path,'test_processed.csv'),index=False)

        logging.info('data preprocessed and saved properly %s',data_path)
    except Exception as e:
        logging.error("Error in data preprocessing: %s", e)
        print(f'Error in data preprocessing: {e}')

if __name__ == "__main__":
    main()
