import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# Load data
train_df = pd.read_csv("data/Training Data.csv")

# Fill NaNs and combine text features
def combine_text(df):
    df.fillna("", inplace=True)
    return (df['title'] + ' ' + df['description'] + ' ' + df['company_profile'])

X = combine_text(train_df)
y = train_df['fraudulent']

# Define pipeline
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(stop_words='english')),
    ('clf', LogisticRegression(class_weight='balanced', max_iter=1000))
])

# Train and evaluate
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
pipeline.fit(X_train, y_train)

# Print F1-score
preds = pipeline.predict(X_val)
print(classification_report(y_val, preds))

# Save model
joblib.dump(pipeline, "model/scam_detector_pipeline.pkl")
