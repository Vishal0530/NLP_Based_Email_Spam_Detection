import os
import sys
import pandas as pd
from src.exception import CustomException
from src.utils import load_object

class PredictPipeline:
    def __init__(self):
        pass

    def predict(self, features):
        try:
            model_path = os.path.join("artifacts", "model.pkl")
            vectorizer_path = os.path.join("artifacts", "vectorizer.pkl")
            print("Before Loading")
            model = load_object(model_path)
            vectorizer = load_object(vectorizer_path)
            print("After Loading")
            text = features['message'].values[0]
            text_vector = vectorizer.transform([text]).toarray()
            prediction = model.predict(text_vector)[0]
            proba = model.predict_proba(text_vector)[0]
            confidence = proba.max()

            return {
                "label": "Spam" if prediction == 1 else "Ham",
                "spam_percentage": proba[1] * 100,
                "not_spam_percentage": proba[0] * 100,
                "confidence_note": f"Model confidence: {confidence:.1%}"
            }
        except Exception as e:
            raise CustomException(e, sys)

class CustomData:
    def __init__(self, message: str):
        self.message = message

    def get_data_as_data_frame(self):
        try:
            return pd.DataFrame({"message": [self.message]})
        except Exception as e:
            raise CustomException(e, sys)
