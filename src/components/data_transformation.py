import os
import sys
import numpy as np
import pandas as pd
from dataclasses import dataclass
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object

@dataclass
class DataTransformationConfig:
    vectorizer_obj_file_path: str = os.path.join('artifacts', 'vectorizer.pkl')
    encoder_obj_file_path: str = os.path.join('artifacts', 'encoder.pkl')

class DataTransformation:
    def __init__(self):
        self.data_transformation_config = DataTransformationConfig()

    def get_data_transformer_object(self):
        """Returns a TF-IDF vectorizer capped at 3000 features."""
        try:
            tfidf = TfidfVectorizer(max_features=3000)
            return tfidf
        except Exception as e:
            raise CustomException(e, sys)

    def initiate_data_transformation(self, train_path, test_path):
        try:
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)
            logging.info("Read train and test data completed")

            # Encode target: ham=0, spam=1
            encoder = LabelEncoder()
            train_df['target'] = encoder.fit_transform(train_df['target'])
            test_df['target'] = encoder.transform(test_df['target'])
            save_object(self.data_transformation_config.encoder_obj_file_path, encoder)
            logging.info("Label encoder saved")

            # TF-IDF vectorization — fit on train only, transform both
            tfidf = self.get_data_transformer_object()
            X_train = tfidf.fit_transform(train_df['text']).toarray()
            X_test = tfidf.transform(test_df['text']).toarray()
            save_object(self.data_transformation_config.vectorizer_obj_file_path, tfidf)
            logging.info("TF-IDF vectorizer saved")

            train_arr = np.c_[X_train, np.array(train_df['target'])]
            test_arr = np.c_[X_test, np.array(test_df['target'])]

            return train_arr, test_arr, self.data_transformation_config.vectorizer_obj_file_path

        except Exception as e:
            raise CustomException(e, sys)
