import os
import sys
from dataclasses import dataclass

from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score
from sklearn.model_selection import GridSearchCV

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object, evaluate_models

@dataclass
class ModelTrainerConfig:
    trained_model_file_path: str = os.path.join("artifacts", "model.pkl")

class ModelTrainer:
    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def initiate_model_trainer(self, train_array, test_array):
        try:
            logging.info("Split training and test input data")
            X_train, y_train, X_test, y_test = (
                train_array[:, :-1],
                train_array[:, -1],
                test_array[:, :-1],
                test_array[:, -1],
            )

            models = {
                "Gaussian NB"        : GaussianNB(),
                "Multinomial NB"     : MultinomialNB(),
                "Bernoulli NB"       : BernoulliNB(),
                "Logistic Regression": LogisticRegression(max_iter=1000),
                "SVM"                : SVC(kernel="linear", probability=True),
                "K-Nearest Neighbors": KNeighborsClassifier(),
                "Decision Tree"      : DecisionTreeClassifier(),
                "Random Forest"      : RandomForestClassifier(),
                "AdaBoost"           : AdaBoostClassifier(),
                "Gradient Boosting"  : GradientBoostingClassifier(),
            }

            params = {
                "Gaussian NB": {
                    "var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6],
                },
                "Multinomial NB": {
                    "alpha": [0.1, 0.5, 1.0, 2.0],
                },
                "Bernoulli NB": {
                    "alpha": [0.1, 0.5, 1.0, 2.0],
                },
                "Logistic Regression": {
                    "C"      : [0.1, 1.0, 10.0],
                    "solver" : ["lbfgs", "liblinear"],
                },
                "SVM": {
                    "C"    : [0.1, 1.0, 10.0],
                    "kernel": ["linear", "rbf"],
                },
                "K-Nearest Neighbors": {
                    "n_neighbors": [3, 5, 7, 11],
                    "metric"     : ["euclidean", "manhattan"],
                },
                "Decision Tree": {
                    "criterion"   : ["gini", "entropy"],
                    "max_depth"   : [None, 10, 20, 30],
                },
                "Random Forest": {
                    "n_estimators": [8, 16, 32, 64, 128, 256],
                    "criterion"   : ["gini", "entropy"],
                },
                "AdaBoost": {
                    "n_estimators": [8, 16, 32, 64, 128, 256],
                    "learning_rate": [0.1, 0.01, 0.5, 0.001],
                },
                "Gradient Boosting": {
                    "n_estimators" : [8, 16, 32, 64, 128, 256],
                    "learning_rate": [0.1, 0.01, 0.05, 0.001],
                    "subsample"    : [0.6, 0.7, 0.8, 0.9],
                },
            }

            model_report: dict = evaluate_models(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                models=models,
                param=params,
            )

            ## Get best model score (by precision) from report
            best_model_score = max(
                model_report.values(), key=lambda x: x["precision"]
            )["precision"]

            ## Get best model name from report
            best_model_name = max(
                model_report, key=lambda k: model_report[k]["precision"]
            )
            best_model = models[best_model_name]

            if best_model_score < 0.9:
                raise CustomException("No best model found with precision >= 0.9", sys)

            logging.info(f"Best model on both training and testing dataset: {best_model_name}")
            logging.info(f"Best precision: {best_model_score:.4f}")

            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=best_model,
            )

            predicted = best_model.predict(X_test)
            precision = precision_score(y_test, predicted)
            accuracy  = accuracy_score(y_test, predicted)

            logging.info(f"Final → Accuracy: {accuracy:.4f} | Precision: {precision:.4f}")
            return model_report

        except Exception as e:
            raise CustomException(e, sys)