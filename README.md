# NLP Based Email Spam Detection

An Email Spam Detection System built using Natural Language Processing (NLP), Machine Learning, and Flask. This project classifies messages as Spam or Ham using text preprocessing, TF-IDF vectorization, and a trained machine learning model.

## Project Overview

The goal of this project is to automatically detect spam messages using NLP and machine learning techniques.

The system can:

- Clean and preprocess text data
- Perform Exploratory Data Analysis
- Convert text into numerical features using TF-IDF
- Train a machine learning classification model
- Predict whether a message is Spam or Ham
- Provide a simple Flask web interface for prediction

## Technologies Used

### Programming Language

- Python

### Libraries and Frameworks

- Flask
- Pandas
- NumPy
- Scikit-learn
- NLTK
- Matplotlib
- Seaborn

### NLP Techniques

- Text cleaning
- Tokenization
- Stopword removal
- Stemming
- TF-IDF vectorization

## Project Structure

```bash
NLP_Based_Email_Spam_Detection/
|
|-- app.py
|-- artifacts/
|   |-- data.csv
|   |-- train.csv
|   |-- test.csv
|   |-- encoder.pkl
|   |-- model.pkl
|   `-- vectorizer.pkl
|
|-- notebook/
|   |-- 1.EDA SPAM DETECTION.ipynb
|   `-- 2. MODEL TRAINING.ipynb
|
|-- src/
|   |-- __init__.py
|   |-- exception.py
|   |-- logger.py
|   |-- utils.py
|   |
|   |-- components/
|   |   |-- __init__.py
|   |   |-- data_ingestion.py
|   |   |-- data_transformation.py
|   |   `-- model_trainer.py
|   |
|   `-- pipeline/
|       |-- __init__.py
|       |-- predict_pipeline.py
|       `-- train_pipeline.py
|
|-- static/
|-- templates/
|   |-- index.html
|   `-- train.html
|
|-- requirements.txt
|-- setup.py
|-- README.md
`-- .gitignore
```

## Source Code Structure

### Components

The `components` folder contains the main machine learning workflow modules:

- `data_ingestion.py`: Loads the dataset and splits it into training and testing data
- `data_transformation.py`: Performs text preprocessing and TF-IDF vectorization
- `model_trainer.py`: Trains the machine learning model and saves the final model

### Pipeline

The `pipeline` folder contains scripts that connect the components together:

- `train_pipeline.py`: Runs the complete training pipeline
- `predict_pipeline.py`: Takes user input and returns Spam or Ham prediction

## Features

- Spam and Ham message classification
- NLP-based text preprocessing
- TF-IDF feature extraction
- Machine learning model training
- Flask-based web application
- Prediction interface
- Logging and exception handling
- Saved model and vectorizer for reuse

## Exploratory Data Analysis

EDA is performed in:

```bash
notebook/1.EDA SPAM DETECTION.ipynb
```

The analysis includes:

- Dataset inspection
- Missing value handling
- Duplicate removal
- Spam and Ham distribution
- Word count analysis
- Character count analysis
- Data visualization using Matplotlib and Seaborn

## Model Training

Model training is implemented in:

```bash
notebook/2. MODEL TRAINING.ipynb
```

Training workflow:

1. Load dataset
2. Preprocess text data
3. Convert text into TF-IDF vectors
4. Split data into training and testing sets
5. Train classification model
6. Evaluate model accuracy
7. Save model and vectorizer as pickle files

You can run the training pipeline using:

```bash
python -m src.pipeline.train_pipeline
```

## Web Application

The Flask web application allows users to:

- Enter a message or email text
- Predict whether the message is Spam or Ham
- Train the model through the application interface

Main files:

```bash
app.py
templates/index.html
templates/train.html
```

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/Vishal0530/NLP_Based_Email_Spam_Detection.git
```

### 2. Move into the Project Directory

```bash
cd NLP_Based_Email_Spam_Detection
```

### 3. Create a Virtual Environment

For Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

For Linux/Mac:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
python app.py
```

Open the application in your browser:

```bash
http://127.0.0.1:5000/
```

## Machine Learning Workflow

```text
Input Message
      |
      v
Text Cleaning
      |
      v
Tokenization
      |
      v
Stopword Removal
      |
      v
Stemming
      |
      v
TF-IDF Vectorization
      |
      v
Machine Learning Model
      |
      v
Spam / Ham Prediction
```

## Sample Predictions

| Input Message | Prediction |
|---|---|
| Congratulations! You won a free iPhone | Spam |
| Meeting scheduled at 5 PM today | Ham |

## Requirements

Main dependencies:

```txt
Flask
pandas
numpy
scikit-learn
nltk
matplotlib
seaborn
```

Install all dependencies using:

```bash
pip install -r requirements.txt
```

## Logging and Exception Handling

The project includes custom logging and exception handling.

Files:

```bash
src/logger.py
src/exception.py
```

## Future Improvements

- Add deep learning models such as LSTM or BERT
- Add real-time email integration
- Deploy the application on cloud platforms
- Add user authentication
- Add dashboard analytics
- Support multi-language spam detection

## Contributors

- Vaibhav Tayade: Testing, Deployment, Documentation
- Kamlesh Patel: Flask Web App and Frontend
- Priyesh Kawale: Backend, ML Model Training and Evaluation
- Kshitij Keskar: NLP and Feature Engineering
- Vishal Gupta: Dataset and EDA

## Author

**Vishal Gupta**

Student | Python Developer | Machine Learning Enthusiast

## Conclusion

This project demonstrates how NLP and Machine Learning can be used to build an effective email spam detection system. It includes data preprocessing, model training, prediction, and deployment through a Flask web application.

## License

This project is created for educational and learning purposes.
