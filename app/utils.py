import pandas as pd
import joblib

def load_model(path="model/scam_detector_pipeline.pkl"):
    return joblib.load(path)

def prepare_input(df):
    df.fillna("", inplace=True)
    return df['title'] + ' ' + df['description'] + ' ' + df['company_profile']

def predict_fraud(model, df):
    X = prepare_input(df)
    probs = model.predict_proba(X)[:, 1]
    preds = model.predict(X)
    return preds, probs
