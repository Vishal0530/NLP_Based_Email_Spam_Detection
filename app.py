import os
import sys
from flask import Flask, request, render_template
from src.pipeline.predict_pipeline import CustomData, PredictPipeline
from src.pipeline.train_pipeline import TrainPipeline
from src.logger import logging

application = Flask(__name__)
app = application


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    message = ""

    if request.method == "POST":
        message = request.form.get("message", "").strip()
        if message:
            try:
                data = CustomData(message=message)
                pred_df = data.get_data_as_data_frame()
                pipeline = PredictPipeline()
                raw_pred = pipeline.predict(pred_df)
                # Map to template expected keys
                label = raw_pred["prediction"]
                conf = float(raw_pred["confidence"][:-1])  # Remove % 
                spam_pct = conf * 100 if label == "Spam" else 0
                ham_pct = conf * 100 if label == "Ham" else 0
                prediction = {
                    "label": label,
                    "spam_percentage": round(spam_pct, 1),
                    "not_spam_percentage": round(ham_pct, 1),
                    "confidence_note": f"{conf:.1%} confidence",
                    "model_name": raw_pred.get("model_name", "Default Model"),
                }
            except Exception as e:
                logging.error(f"Prediction error: {e}")
                prediction = {
                    "label": "Error",
                    "warning_message": str(e),
                    "spam_percentage": 0,
                    "not_spam_percentage": 0,
                    "confidence_note": "",
                    "model_name": "",
                }

    return render_template("index.html", prediction=prediction, message=message)


@app.route("/train")
def train():
    try:
        pipeline = TrainPipeline()
        result = pipeline.initiate_training()
        if isinstance(result, (list, tuple)) and len(result) == 2:
            metrics = result[0]
            best_model_name = result[1]
        else:
            metrics = result or {}
            best_model_name = "Unknown"
        return render_template(
            "train.html",
            metrics=metrics,
            best_model_name=best_model_name,
            error_message=None,
        )
    except Exception as e:
        logging.error(f"Training error: {e}")
        return render_template(
            "train.html",
            metrics={},
            best_model_name=None,
            error_message=str(e),
        )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
