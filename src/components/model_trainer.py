import os
import sys
from dataclasses import dataclass
from sklearn.naive_bayes import MultinomialNB, BernoulliNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object

@dataclass
class ModelTrainerConfig:
    trained_model_file_path: str = os.path.join('artifacts', 'model.pkl')

class ModelTrainer:
    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def initiate_model_trainer(self, train_array, test_array):
        try:
            logging.info("Splitting train/test arrays into X and y")
            X_train, y_train = train_array[:, :-1], train_array[:, -1]
            X_test, y_test = test_array[:, :-1], test_array[:, -1]

            models = {
                "Multinomial NB": MultinomialNB(),
                "Bernoulli NB": BernoulliNB(),
                "Logistic Regression": LogisticRegression(max_iter=1000),
                "SVM": SVC(kernel='linear', probability=True),
                "Random Forest": RandomForestClassifier(n_estimators=100),
            }

            best_model_name = None
            best_precision = 0
            best_model = None
            report = {}

            for name, model in models.items():
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                acc = accuracy_score(y_test, y_pred)
                prec = precision_score(y_test, y_pred)
                report[name] = {"accuracy": round(acc, 4), "precision": round(prec, 4)}
                logging.info(f"{name} -> Accuracy: {acc:.4f}, Precision: {prec:.4f}")

                # Best model selected by precision (spam false-positive cost is high)
                if prec > best_precision:
                    best_precision = prec
                    best_model_name = name
                    best_model = model

            if best_precision < 0.9:
                raise CustomException("No suitable model found with precision >= 0.9", sys)

            logging.info(f"Best model: {best_model_name} | Precision: {best_precision:.4f}")
            save_object(self.model_trainer_config.trained_model_file_path, best_model)

            return report, best_model_name

        except Exception as e:
            raise CustomException(e, sys)
