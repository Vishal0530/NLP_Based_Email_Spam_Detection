# Spam Detection Project

A machine learning web app that classifies SMS messages as **Spam** or **Ham** using TF-IDF vectorization and Naive Bayes classification.

## Project Structure

```
spam_detection/
├── artifacts/           # Generated model and vectorizer files
├── notebook/            # EDA and experimentation notebooks
├── src/
│   ├── components/      # Core ML pipeline steps
│   ├── pipeline/        # Train and predict pipelines
│   ├── exception.py
│   ├── logger.py
│   └── utils.py
├── templates/           # Flask HTML templates
├── app.py
├── setup.py
└── requirements.txt
```

## venv
```bash
python -m venv venv
venv\Scripts\Activate.ps1
```
## Setup

```bash
pip install -r requirements.txt
```

## Train the model

```bash
python -m src.pipeline.train_pipeline
```


Or using the ingestion:

```bash
python -m src.components.data_ingestion.py
```

## Run the Flask app

```bash
python app.py
```

Then open [http://localhost:5000](http://localhost:5000)
