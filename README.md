# AlexaInsights · AI-powered sentiment analysis of customer reviews

AlexaInsights is a web platform that turns raw customer reviews of **Amazon Alexa devices** into business insights. Every review is cleaned with an NLP pipeline and classified as **positive or negative** by an **XGBoost** model in real time. Product owners get a dashboard with satisfaction KPIs and can download an automatically generated **PDF report** with charts, word clouds and recommendations.

Academic project (PFA, 4th year Data Science & AI, EMSI, 2025/2026).

## Features

**Public area (customers)**
- Home page with the **Top 3 most loved products**, ranked from the analysed reviews
- Product pages with recent reviews and star ratings
- **Leave a review**: the sentiment is predicted instantly and saved with the review

**Owner area (after login)**
- Dashboard with total reviews, positive sentiments and overall satisfaction
- **One-click PDF report**: rating distribution, sentiment per product, word cloud of complaints, strengths, review-length analysis and recommendations

## How it works

```mermaid
flowchart LR
    A["Review text"] --> B["NLP preprocessing<br/>cleaning, tokenisation,<br/>stop-words, PorterStemmer"]
    B --> C["CountVectorizer<br/>+ scaler"]
    C --> D["XGBoost<br/>positive / negative"]
    D --> E[("SQLite")]
    E --> F["Owner dashboard<br/>KPIs"]
    E --> G["PDF report<br/>ReportLab + Matplotlib<br/>+ WordCloud"]
```

## Model

| Model | Accuracy |
|---|---|
| Decision Tree | ~82–85% |
| **XGBoost** (selected) | **93.2%** |

- **Dataset:** [Amazon Alexa Reviews](https://www.kaggle.com/datasets/sid321axn/amazon-alexa-reviews) (Kaggle), about 3,150 verified reviews across 16 product variations
- **Preprocessing:** non-letter characters removed, lower-casing, English stop-word removal and stemming with NLTK's PorterStemmer
- **Features:** bag of words (CountVectorizer), scaled
- The full exploration, training and evaluation is in [`exploreData.ipynb`](exploreData.ipynb)

> The dataset is imbalanced (about 92% positive reviews), so accuracy alone overstates performance. Precision, recall and F1 on the negative class are the metrics to watch.

## Tech stack

| Part | Technologies |
|---|---|
| Backend | Python, Flask |
| NLP / ML | NLTK, scikit-learn, XGBoost, pandas, NumPy |
| Database | SQLite |
| Reporting | ReportLab, Matplotlib, Seaborn, WordCloud |
| Frontend | HTML5, CSS3 (Jinja2 templates) |

## Project structure

```
├── app.py                   Flask app: routes, sentiment prediction, owner login, report download
├── init_db.py               creates the SQLite database and pre-labels the dataset
├── generate_report_v3.py    builds the PDF report (charts, KPIs, word clouds)
├── generate_report.py       first version of the report generator
├── exploreData.ipynb        EDA, preprocessing, model training and evaluation
├── amazon_alexa.tsv         dataset
├── Models/                  trained XGBoost, Decision Tree, CountVectorizer and scaler
├── templates/               home, product, login and dashboard pages
└── static/                  stylesheet and product images
```

## Run it locally

```bash
git clone https://github.com/imo-ne/AlexaInsights.git
cd AlexaInsights
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
python init_db.py              # creates database.db from the dataset
python app.py
```

Then open http://127.0.0.1:5000.

**Demo owner account:** `admin` / `admin123`

Optional: set a `SECRET_KEY` environment variable for the Flask session (see `.env.example`).

## Future improvements

- Transformer models (BERT) to better handle sarcasm and nuance
- Multilingual reviews (French, Arabic)
- Finer emotion detection (frustration, disappointment, trust…)
- Password hashing for owner accounts
- Cloud deployment

## Team

Developed by **Imane Benchakroun** and **Malak Rhazouani**, supervised by **Pr Adil Sayouti** (EMSI, 2025/2026).
