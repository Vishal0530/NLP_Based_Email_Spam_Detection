from flask import Flask, request, render_template
from src.pipeline.predict_pipeline import CustomData, PredictPipeline

application = Flask(__name__)
app = application

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predictdata', methods=['GET', 'POST'])
def predict_datapoint():
    if request.method == 'GET':
        return render_template('index.html')
    else:
        data = CustomData(message=request.form.get('message'))
        pred_df = data.get_data_as_data_frame()
        predict_pipeline = PredictPipeline()
        result = predict_pipeline.predict(pred_df)
        prediction = result
        return render_template('index.html', prediction=prediction, message=request.form.get('message'))

@app.route('/train')
def train():
    return render_template('train.html', metrics={}, best_model_name='Loaded Model', error_message=None)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
