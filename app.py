from flask import Flask, render_template, request, redirect, url_for, session, send_file, flash
import sqlite3
import pandas as pd
import pickle
import os
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from datetime import datetime
import subprocess

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "dev-secret-change-me")

# --- ML Preloading ---
models_dir = "Models"
with open(os.path.join(models_dir, "countVectorizer.pkl"), "rb") as f:
    cv = pickle.load(f)
with open(os.path.join(models_dir, "scaler.pkl"), "rb") as f:
    scaler = pickle.load(f)
with open(os.path.join(models_dir, "model_xgb.pkl"), "rb") as f:
    model = pickle.load(f)

nltk.download("stopwords", quiet=True)
STOP = set(stopwords.words("english"))
stemmer = PorterStemmer()

def predict_sentiment(text):
    r = re.sub("[^a-zA-Z]", " ", str(text))
    r = [stemmer.stem(w) for w in r.lower().split() if w not in STOP]
    corpus = [" ".join(r)]
    X = cv.transform(corpus).toarray()
    X_scl = scaler.transform(X)
    return int(model.predict(X_scl)[0])

# --- DB Utility ---
def get_db_connection():
    conn = sqlite3.connect('database.db')
    conn.row_factory = sqlite3.Row
    return conn

# --- Routes ---

@app.context_processor
def inject_image_mapping():
    mapping = {
        "Black": "black (2).jpg",
        "Black  Dot": "Black Dot.jpg",
        "Black  Plus": "Black Plus.jpg",
        "Black  Show": "Black Show.jpg",
        "Black  Spot": "Black Spot.jpg",
        "Charcoal Fabric ": "Charcoal Fabric.jpg",
        "Configuration: Fire TV Stick": "Fire TV Stick.jpg",
        "Heather Gray Fabric ": "Heather Gray Fabric.jpg",
        "Oak Finish ": "Oak Finish.jpg",
        "Sandstone Fabric ": "Sandstone Fabric.jpg",
        "Walnut Finish ": "Walnut Finish.jpg",
        "White": "White .png",
        "White  Dot": "White Dot.jpg",
        "White  Plus": "White Plus.jpg",
        "White  Show": "White Show.jpg",
        "White  Spot": "White Spot.webp",
    }
    def get_image(variation):
        filename = mapping.get(variation, 'Black Dot.jpg')
        return url_for('static', filename='alexa/' + filename)
    return dict(get_image=get_image)

@app.route("/")
def index():
    conn = get_db_connection()
    # Get top 3 most loved products (highest number of predicted_sentiment = 1)
    top_products_query = """
        SELECT variation, COUNT(*) as pos_count
        FROM reviews
        WHERE predicted_sentiment = 1
        GROUP BY variation
        ORDER BY pos_count DESC
        LIMIT 3
    """
    top_products = conn.execute(top_products_query).fetchall()
    
    # Get all products
    all_products_query = """
        SELECT variation, COUNT(*) as total_reviews, 
               SUM(CASE WHEN predicted_sentiment=1 THEN 1 ELSE 0 END) as pos_reviews
        FROM reviews
        GROUP BY variation
        ORDER BY variation
    """
    all_products = conn.execute(all_products_query).fetchall()
    conn.close()
    
    return render_template("index.html", top_products=top_products, all_products=all_products)

@app.route("/product/<variation>")
def product(variation):
    conn = get_db_connection()
    # Get product stats
    stats_query = """
        SELECT COUNT(*) as total, 
               SUM(CASE WHEN predicted_sentiment=1 THEN 1 ELSE 0 END) as pos
        FROM reviews
        WHERE variation = ?
    """
    stats = conn.execute(stats_query, (variation,)).fetchone()
    
    # Get reviews for this product
    reviews_query = "SELECT * FROM reviews WHERE variation = ? ORDER BY id DESC LIMIT 50"
    reviews = conn.execute(reviews_query, (variation,)).fetchall()
    conn.close()
    
    return render_template("product.html", variation=variation, reviews=reviews, stats=stats)

@app.route("/submit_review", methods=["POST"])
def submit_review():
    variation = request.form.get("variation")
    review_text = request.form.get("review_text")
    rating = int(request.form.get("rating", 5))
    
    if review_text:
        # Predict
        predicted_sentiment = predict_sentiment(review_text)
        date_str = datetime.now().strftime("%d-%b-%y")
        
        conn = get_db_connection()
        conn.execute('''
            INSERT INTO reviews (rating, date, variation, verified_reviews, feedback, predicted_sentiment)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (rating, date_str, variation, review_text, predicted_sentiment, predicted_sentiment))
        conn.commit()
        conn.close()
        
        flash("Thank you! Your review has been submitted.", "success")
    return redirect(url_for("product", variation=variation))


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")
        
        conn = get_db_connection()
        user = conn.execute("SELECT * FROM users WHERE username = ? AND password = ?", (username, password)).fetchone()
        conn.close()
        
        if user:
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            return redirect(url_for("dashboard"))
        else:
            flash("Invalid credentials.", "danger")
            
    return render_template("login.html")

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("index"))

@app.route("/dashboard")
def dashboard():
    if "user_id" not in session:
        return redirect(url_for("login"))
    
    conn = get_db_connection()
    total_reviews = conn.execute("SELECT COUNT(*) FROM reviews").fetchone()[0]
    pos_reviews = conn.execute("SELECT COUNT(*) FROM reviews WHERE predicted_sentiment=1").fetchone()[0]
    conn.close()
    
    return render_template("dashboard.html", total_reviews=total_reviews, pos_reviews=pos_reviews)

@app.route("/download_report")
def download_report():
    if "user_id" not in session:
        return redirect(url_for("login"))
    
    # Generate report
    import sys
    python_cmd = sys.executable
    
    # Execute generate_report_v3.py
    subprocess.run([python_cmd, "generate_report_v3.py"])
    
    if os.path.exists("rapport_sentiments.pdf"):
        return send_file("rapport_sentiments.pdf", as_attachment=True)
    else:
        flash("Error generating PDF.", "danger")
        return redirect(url_for("dashboard"))

if __name__ == "__main__":
    app.run(debug=True, port=5000)
