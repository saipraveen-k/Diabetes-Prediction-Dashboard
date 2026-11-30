# Diabetes Prediction Dashboard

An interactive **Streamlit** dashboard that predicts the probability of diabetes from patient health measurements, using a machine-learning model trained on the [Pima Indians Diabetes dataset](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database).

![Demo](docs/demo.gif)

## Features

- **Two input modes:** enter a patient's measurements manually, or pick any patient from the dataset by index
- **Prediction:** probability of diabetes plus the predicted class (positive / negative)
- **Exploratory data analysis:** outcome distribution and age distribution charts
- **Data cleaning:** impossible zero readings (glucose, blood pressure, skin thickness, insulin, BMI) are replaced with the column median

## Model

`model_training.py` trains several classifiers on standardised features, picks the one with the best ROC-AUC on a held-out test set, and saves it as `model.pkl` together with the fitted scaler (`scaler.pkl`).

Features used: Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age.

## Getting started

```bash
pip install -r requirements.txt
streamlit run app.py          # opens http://localhost:8501
```

To retrain the model (for example after updating `data/diabetes.csv`):

```bash
python model_training.py
```

## Project structure

```
app.py               # Streamlit dashboard
model_training.py    # trains and saves the best model
utils.py             # data loading, cleaning, feature list
data/diabetes.csv    # dataset
model.pkl, scaler.pkl
```

> This project is for learning purposes and is not a medical diagnostic tool.
