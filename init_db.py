import sqlite3
import pandas as pd
import pickle
import os
import re
from datetime import datetime
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

def preprocess_corpus(df):
    nltk.download("stopwords", quiet=True)
    STOP = set(stopwords.words("english"))
    stemmer = PorterStemmer()
    corpus = []
    for text in df["verified_reviews"]:
        r = re.sub("[^a-zA-Z]", " ", str(text))
        r = [stemmer.stem(w) for w in r.lower().split() if w not in STOP]
        corpus.append(" ".join(r))
    return corpus

def load_models():
    models_dir = "Models"
    with open(os.path.join(models_dir, "countVectorizer.pkl"), "rb") as f:
        cv = pickle.load(f)
    with open(os.path.join(models_dir, "scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)
    with open(os.path.join(models_dir, "model_xgb.pkl"), "rb") as f:
        model = pickle.load(f)
    return cv, scaler, model

def init_db():
    conn = sqlite3.connect('database.db')
    c = conn.cursor()

    # Create tables
    c.execute('''
        CREATE TABLE IF NOT EXISTS reviews (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            rating INTEGER,
            date TEXT,
            variation TEXT,
            verified_reviews TEXT,
            feedback INTEGER,
            predicted_sentiment INTEGER
        )
    ''')

    c.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE,
            password TEXT
        )
    ''')

    # Add default owner
    c.execute('INSERT OR IGNORE INTO users (username, password) VALUES (?, ?)', ('admin', 'admin123'))

    # Check if reviews already exist
    c.execute('SELECT COUNT(*) FROM reviews')
    if c.fetchone()[0] == 0:
        print("Loading amazon_alexa.tsv...")
        df = pd.read_csv('amazon_alexa.tsv', delimiter='\t', quoting=3)
        df.dropna(subset=['verified_reviews'], inplace=True)
        
        print("Loading ML models...")
        cv, scaler, model = load_models()
        
        print("Preprocessing and predicting sentiments for historical data...")
        corpus = preprocess_corpus(df)
        X = cv.transform(corpus).toarray()
        X_scl = scaler.transform(X)
        df["predicted_sentiment"] = model.predict(X_scl)
        
        print("Inserting records into database...")
        for _, row in df.iterrows():
            c.execute('''
                INSERT INTO reviews (rating, date, variation, verified_reviews, feedback, predicted_sentiment)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (row['rating'], row['date'], row['variation'], row['verified_reviews'], row['feedback'], row['predicted_sentiment']))
        print(f"Inserted {len(df)} records.")
    else:
        print("Database already contains reviews, skipping initialization of historical data.")

    conn.commit()
    conn.close()
    print("Database initialized successfully.")

if __name__ == '__main__':
    init_db()
