"""
generate_report_v2.py
---------------------
Génère un rapport PDF business d'analyse de sentiments
destiné à une entreprise (aucune mention technique des modèles).

Structure attendue :
    .
    ├── generate_report_v2.py
    ├── amazon_alexa.tsv
    └── Models/
        ├── countVectorizer.pkl
        ├── scaler.pkl
        └── model_xgb.pkl   ← meilleur modèle, utilisé en silence

Usage :
    python generate_report_v2.py
    python generate_report_v2.py --data amazon_alexa.tsv --output rapport.pdf
"""

import argparse
import os
import re
import pickle
import warnings
from io import BytesIO
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from wordcloud import WordCloud

from sklearn.model_selection import train_test_split

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image, PageBreak, Paragraph, SimpleDocTemplate,
    Spacer, Table, TableStyle, HRFlowable, KeepTogether
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.platypus import BaseDocTemplate, Frame, PageTemplate
from reportlab.lib.utils import ImageReader

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# PALETTE
# ─────────────────────────────────────────────────────────────
C = {
    "primary":  "#1A2E44",
    "pos":      "#2ECC71",
    "neg":      "#E74C3C",
    "blue":     "#2980B9",
    "light":    "#F4F6F8",
    "mid":      "#95A5A6",
    "orange":   "#E67E22",
    "white":    "#FFFFFF",
    "accent":   "#8E44AD",
}

plt.rcParams.update({
    "figure.facecolor":   "white",
    "axes.facecolor":     "white",
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "font.family":        "DejaVu Sans",
    "axes.titlesize":     11,
    "axes.labelsize":     9,
    "xtick.labelsize":    8,
    "ytick.labelsize":    8,
})

PAGE_W, PAGE_H = A4


# ─────────────────────────────────────────────────────────────
# UTILITAIRES GRAPHIQUES
# ─────────────────────────────────────────────────────────────

def fig_to_buf(fig, dpi=150):
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=dpi,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf


def rl_img(buf, w_cm=15, aspect=0.55):
    img = Image(buf)
    img.drawWidth  = w_cm * cm
    img.drawHeight = w_cm * cm * aspect
    return img


def rl_img_square(buf, w_cm=8):
    img = Image(buf)
    img.drawWidth  = w_cm * cm
    img.drawHeight = w_cm * cm
    return img


# ─────────────────────────────────────────────────────────────
# STYLES REPORTLAB
# ─────────────────────────────────────────────────────────────

def build_styles():
    s = {}
    s["cover_title"] = ParagraphStyle(
        "CoverTitle", fontSize=28, fontName="Helvetica-Bold",
        textColor=colors.white, alignment=TA_CENTER, spaceAfter=8, leading=34,
    )
    s["cover_sub"] = ParagraphStyle(
        "CoverSub", fontSize=14, fontName="Helvetica",
        textColor=colors.HexColor("#BDC3C7"), alignment=TA_CENTER, spaceAfter=6,
    )
    s["cover_meta"] = ParagraphStyle(
        "CoverMeta", fontSize=10, fontName="Helvetica",
        textColor=colors.HexColor("#ECF0F1"), alignment=TA_CENTER, spaceAfter=4,
    )
    s["h1"] = ParagraphStyle(
        "H1", fontSize=15, fontName="Helvetica-Bold",
        textColor=colors.HexColor(C["primary"]),
        spaceBefore=14, spaceAfter=6,
    )
    s["h2"] = ParagraphStyle(
        "H2", fontSize=11, fontName="Helvetica-Bold",
        textColor=colors.HexColor(C["blue"]),
        spaceBefore=10, spaceAfter=5,
    )
    s["body"] = ParagraphStyle(
        "Body", fontSize=9, fontName="Helvetica",
        textColor=colors.HexColor(C["primary"]),
        spaceAfter=5, leading=14,
    )
    s["insight"] = ParagraphStyle(
        "Insight", fontSize=9, fontName="Helvetica-Oblique",
        textColor=colors.HexColor(C["accent"]),
        spaceAfter=5, leading=13,
        leftIndent=10, borderPad=4,
    )
    s["bullet"] = ParagraphStyle(
        "Bullet", fontSize=9, fontName="Helvetica",
        textColor=colors.HexColor(C["primary"]),
        spaceAfter=3, leading=13, leftIndent=15, bulletIndent=5,
    )
    s["kpi_val"] = ParagraphStyle(
        "KpiVal", fontSize=22, fontName="Helvetica-Bold",
        textColor=colors.HexColor(C["blue"]),
        alignment=TA_CENTER, spaceAfter=2,
    )
    s["kpi_label"] = ParagraphStyle(
        "KpiLabel", fontSize=8, fontName="Helvetica",
        textColor=colors.HexColor(C["mid"]),
        alignment=TA_CENTER,
    )
    return s


def hr_line(color=C["light"], thickness=1, space=8):
    return HRFlowable(width="100%", thickness=thickness,
                      color=colors.HexColor(color), spaceAfter=space)


def section_title(text, styles):
    return [
        hr_line(C["primary"], thickness=0.5, space=4),
        Paragraph(text, styles["h1"]),
        hr_line(C["blue"], thickness=2, space=10),
    ]


def make_table(data, col_widths, header_bg=C["primary"]):
    tbl = Table(data, colWidths=[w * cm for w in col_widths])
    tbl.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, 0),  colors.HexColor(header_bg)),
        ("TEXTCOLOR",     (0, 0), (-1, 0),  colors.white),
        ("FONTNAME",      (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("FONTSIZE",      (0, 0), (-1, 0),  9),
        ("ALIGN",         (0, 0), (-1, -1), "CENTER"),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS",(0, 1), (-1, -1), [colors.white,
                                              colors.HexColor(C["light"])]),
        ("GRID",          (0, 0), (-1, -1), 0.4, colors.HexColor(C["mid"])),
        ("TOPPADDING",    (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("FONTSIZE",      (0, 1), (-1, -1), 8),
        ("FONTNAME",      (0, 1), (-1, -1), "Helvetica"),
    ]))
    return tbl


def kpi_table(kpis, styles):
    """kpis = [(valeur, label), ...]  — affichés en ligne."""
    cells = []
    for val, label in kpis:
        cells.append([
            Paragraph(str(val), styles["kpi_val"]),
            Paragraph(label,    styles["kpi_label"]),
        ])
    row_v = [Paragraph(str(v), styles["kpi_val"])   for v, _ in kpis]
    row_l = [Paragraph(l,      styles["kpi_label"]) for _, l in kpis]
    tbl = Table([row_v, row_l],
                colWidths=[17 / len(kpis) * cm] * len(kpis))
    tbl.setStyle(TableStyle([
        ("ALIGN",         (0, 0), (-1, -1), "CENTER"),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
        ("BACKGROUND",    (0, 0), (-1, -1), colors.HexColor(C["light"])),
        ("BOX",           (0, 0), (-1, -1), 0.5, colors.HexColor(C["mid"])),
        ("INNERGRID",     (0, 0), (-1, -1), 0.3, colors.HexColor(C["mid"])),
        ("TOPPADDING",    (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    return tbl


# ─────────────────────────────────────────────────────────────
# PAGE DE GARDE (canvas callback)
# ─────────────────────────────────────────────────────────────

def cover_page_callback(canvas, doc, dataset_name, n_reviews, date_str):
    canvas.saveState()
    # Fond dégradé simulé — rectangle foncé
    canvas.setFillColor(colors.HexColor(C["primary"]))
    canvas.rect(0, 0, PAGE_W, PAGE_H, fill=1, stroke=0)
    # Bande bleue décorative
    canvas.setFillColor(colors.HexColor(C["blue"]))
    canvas.rect(0, PAGE_H * 0.38, PAGE_W, 4, fill=1, stroke=0)
    canvas.rect(0, PAGE_H * 0.37, PAGE_W, 1.5, fill=1, stroke=0)

    # Titre
    canvas.setFont("Helvetica-Bold", 30)
    canvas.setFillColor(colors.white)
    canvas.drawCentredString(PAGE_W / 2, PAGE_H * 0.62,
                             "Rapport d'Analyse")
    canvas.drawCentredString(PAGE_W / 2, PAGE_H * 0.56,
                             "de Sentiments Clients")

    # Sous-titre
    canvas.setFont("Helvetica", 14)
    canvas.setFillColor(colors.HexColor("#BDC3C7"))
    canvas.drawCentredString(PAGE_W / 2, PAGE_H * 0.49, dataset_name)

    # Méta
    canvas.setFont("Helvetica", 10)
    canvas.setFillColor(colors.HexColor("#95A5A6"))
    canvas.drawCentredString(PAGE_W / 2, PAGE_H * 0.34,
                             f"{n_reviews} avis clients analysés")
    canvas.drawCentredString(PAGE_W / 2, PAGE_H * 0.31, date_str)

    # Ligne bas
    canvas.setStrokeColor(colors.HexColor(C["blue"]))
    canvas.setLineWidth(2)
    canvas.line(2*cm, 1.5*cm, PAGE_W - 2*cm, 1.5*cm)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#7F8C8D"))
    canvas.drawCentredString(PAGE_W / 2, 1.0 * cm,
                             "Document confidentiel — Usage interne")
    canvas.restoreState()


# ─────────────────────────────────────────────────────────────
# CHARGEMENT
# ─────────────────────────────────────────────────────────────

def load_data(path):
    df = pd.read_csv(path, delimiter="\t", quoting=3)
    n_before = len(df)
    df.dropna(subset=["verified_reviews"], inplace=True)
    df["length"] = df["verified_reviews"].apply(len)
    return df, n_before


def load_model(models_dir="Models"):
    cv     = pickle.load(open(os.path.join(models_dir, "countVectorizer.pkl"), "rb"))
    scaler = pickle.load(open(os.path.join(models_dir, "scaler.pkl"),          "rb"))
    model  = pickle.load(open(os.path.join(models_dir, "model_xgb.pkl"),       "rb"))
    return cv, scaler, model


# ─────────────────────────────────────────────────────────────
# PREPROCESSING & PRÉDICTIONS
# ─────────────────────────────────────────────────────────────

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


def predict_all(df, cv, scaler, model):
    corpus  = preprocess_corpus(df)
    X       = cv.transform(corpus).toarray()
    X_scl   = scaler.transform(X)
    df = df.copy()
    df["predicted_sentiment"] = model.predict(X_scl)
    return df


# ─────────────────────────────────────────────────────────────
# GRAPHIQUES
# ─────────────────────────────────────────────────────────────

def plot_satisfaction_gauge(pos_pct):
    """Jauge de satisfaction horizontale — robuste, sans polar."""
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 1)
    ax.axis("off")

    bar_h, bar_y = 0.28, 0.22

    # Zones colorées
    for x0, x1, color in [(0, 40, C["neg"]), (40, 70, C["orange"]), (70, 100, C["pos"])]:
        ax.barh(bar_y, x1 - x0, left=x0, height=bar_h,
                color=color, alpha=0.85, edgecolor="white", linewidth=1.5)

    # Étiquettes de zones — AU-DESSUS de la barre
    for x, label in [(20, "Faible"), (55, "Moyen"), (85, "Excellent")]:
        ax.text(x, bar_y + bar_h + 0.07, label,
                ha="center", va="bottom", fontsize=9,
                color=C["primary"], fontweight="bold")

    # Graduation — EN-DESSOUS de la barre
    for tick in [0, 25, 50, 75, 100]:
        ax.text(tick, bar_y - 0.07, f"{tick}%",
                ha="center", va="top", fontsize=8, color=C["mid"])

    # Marqueur de position (aiguille)
    marker_top = bar_y + bar_h + 0.04
    ax.plot([pos_pct, pos_pct], [bar_y - 0.04, marker_top],
            color=C["primary"], lw=2.5, solid_capstyle="round", zorder=5)
    ax.scatter([pos_pct], [marker_top + 0.04],
               color=C["primary"], s=60, zorder=6)

    # Score — en haut
    ax.text(50, 0.93, f"Score de Satisfaction : {pos_pct:.1f}%",
            ha="center", va="center", fontsize=12, fontweight="bold",
            color=C["primary"])

    fig.tight_layout(pad=0.5)
    return fig_to_buf(fig)


def plot_sentiment_donut(pos, neg):
    fig, ax = plt.subplots(figsize=(5, 5))
    sizes  = [pos, neg]
    labels = [f"Positif\n{pos:.1f}%", f"Négatif\n{neg:.1f}%"]
    wedge_colors = [C["pos"], C["neg"]]
    wedges, texts = ax.pie(
        sizes, labels=labels, colors=wedge_colors,
        startangle=90, counterclock=False,
        wedgeprops=dict(width=0.55, edgecolor="white", linewidth=2),
        textprops=dict(fontsize=10, fontweight="bold"),
    )
    ax.set_title("Répartition des Sentiments", fontweight="bold", pad=10)
    fig.tight_layout()
    return fig_to_buf(fig)


def plot_rating_bar(df):
    fig, ax = plt.subplots(figsize=(8, 4))
    counts = df["rating"].value_counts().sort_index()
    bar_colors = [C["neg"], C["neg"], C["orange"], C["pos"], C["pos"]]
    bars = ax.bar([f"★{i}" for i in counts.index], counts.values,
                  color=bar_colors, edgecolor="white", linewidth=1.2, width=0.6)
    for bar, val in zip(bars, counts.values):
        pct = val / len(df) * 100
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 10,
                f"{val}\n({pct:.1f}%)",
                ha="center", va="bottom", fontsize=8, color=C["primary"])
    ax.set_title("Distribution des Évaluations", fontweight="bold")
    ax.set_ylabel("Nombre d'avis")
    ax.set_ylim(0, counts.max() * 1.18)
    fig.tight_layout()
    return fig_to_buf(fig)


def plot_sentiment_by_variation(df):
    grp = df.groupby("variation").agg(
        total=("predicted_sentiment", "count"),
        positif=("predicted_sentiment", "sum"),
    )
    grp["negatif"] = grp["total"] - grp["positif"]
    grp["pct_neg"] = grp["negatif"] / grp["total"] * 100
    grp = grp.sort_values("pct_neg", ascending=True)

    fig, ax = plt.subplots(figsize=(12, max(5, len(grp) * 0.4)))
    y = np.arange(len(grp))

    ax.barh(y, grp["positif"], color=C["pos"], label="Positif",
            edgecolor="white", linewidth=0.8)
    ax.barh(y, grp["negatif"], left=grp["positif"], color=C["neg"],
            label="Négatif", edgecolor="white", linewidth=0.8)

    ax.set_yticks(y)
    ax.set_yticklabels(grp.index, fontsize=8)
    ax.set_xlabel("Nombre d'avis")
    ax.set_title("Sentiment par Variation de Produit", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8)

    # Annotations % négatif
    for i, (_, row) in enumerate(grp.iterrows()):
        ax.text(row["total"] + 2, i,
                f"{row['pct_neg']:.1f}% nég.",
                va="center", fontsize=7, color=C["neg"])
    ax.set_xlim(0, grp["total"].max() * 1.2)
    fig.tight_layout()
    return fig_to_buf(fig)


def plot_wordcloud_neg(neg_reviews):
    nltk.download("stopwords", quiet=True)
    STOP = set(stopwords.words("english"))
    text = " ".join(neg_reviews).lower()
    text = re.sub("[^a-z ]", " ", text)
    words = [w for w in text.split() if w not in STOP and len(w) > 3]
    text_clean = " ".join(words)

    wc = WordCloud(
        background_color="white", max_words=60,
        width=900, height=420,
        colormap="Reds", prefer_horizontal=0.85,
        collocations=False,
    ).generate(text_clean)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title("Mots les plus fréquents — Avis Négatifs",
                 fontsize=12, fontweight="bold", pad=10)
    fig.tight_layout()
    return fig_to_buf(fig)


def plot_wordcloud_pos(pos_reviews):
    nltk.download("stopwords", quiet=True)
    STOP = set(stopwords.words("english"))
    text = " ".join(pos_reviews).lower()
    text = re.sub("[^a-z ]", " ", text)
    words = [w for w in text.split() if w not in STOP and len(w) > 3]
    text_clean = " ".join(words)

    wc = WordCloud(
        background_color="white", max_words=60,
        width=900, height=420,
        colormap="Greens", prefer_horizontal=0.85,
        collocations=False,
    ).generate(text_clean)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title("Mots les plus fréquents — Avis Positifs",
                 fontsize=12, fontweight="bold", pad=10)
    fig.tight_layout()
    return fig_to_buf(fig)


def top_negative_keywords(neg_reviews, n=15):
    nltk.download("stopwords", quiet=True)
    STOP = set(stopwords.words("english"))
    STOP.update(["amazon", "alexa", "echo", "device", "product",
                 "would", "could", "just", "like", "also", "really",
                 "one", "even", "that", "this", "have", "with"])
    text = " ".join(neg_reviews).lower()
    text = re.sub("[^a-z ]", " ", text)
    words = [w for w in text.split() if w not in STOP and len(w) > 3]
    return Counter(words).most_common(n)


def plot_top_complaints(neg_reviews):
    kws = top_negative_keywords(neg_reviews, n=12)
    labels = [k for k, _ in kws][::-1]
    values = [v for _, v in kws][::-1]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(labels, values, color=C["neg"],
                   edgecolor="white", linewidth=0.8, alpha=0.85)
    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                str(val), va="center", fontsize=8)
    ax.set_title("Top Mots-Clés des Plaintes Clients", fontweight="bold")
    ax.set_xlabel("Fréquence d'apparition")
    ax.set_xlim(0, max(values) * 1.15)
    fig.tight_layout()
    return fig_to_buf(fig)


def plot_length_by_sentiment(df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for ax, label, color, title in [
        (axes[0], 1, C["pos"], "Avis Positifs"),
        (axes[1], 0, C["neg"], "Avis Négatifs"),
    ]:
        data = df[df["predicted_sentiment"] == label]["length"]
        ax.hist(data, bins=35, color=color, edgecolor="white",
                alpha=0.85, linewidth=0.8)
        ax.axvline(data.mean(), color=C["primary"], linestyle="--",
                   linewidth=1.2, label=f"Moyenne : {data.mean():.0f} car.")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Longueur (caractères)")
        ax.set_ylabel("Nombre d'avis")
        ax.legend(fontsize=8)

    fig.suptitle("Longueur des Avis selon le Sentiment", fontweight="bold", y=1.02)
    fig.tight_layout()
    return fig_to_buf(fig)


# ─────────────────────────────────────────────────────────────
# RECOMMANDATIONS AUTOMATIQUES
# ─────────────────────────────────────────────────────────────

def generate_recommendations(df):
    recs = {"ameliorer": [], "points_forts": [], "alertes": []}

    grp = df.groupby("variation").agg(
        total=("predicted_sentiment", "count"),
        pos=("predicted_sentiment", "sum"),
    )
    grp["pct_neg"] = (grp["total"] - grp["pos"]) / grp["total"] * 100
    grp["pct_pos"] = grp["pos"] / grp["total"] * 100

    # Produits à améliorer (> 15% négatif)
    for var, row in grp[grp["pct_neg"] > 15].sort_values("pct_neg", ascending=False).iterrows():
        recs["ameliorer"].append(
            f"<b>{var}</b> : {row['pct_neg']:.1f}% d'avis négatifs "
            f"({int(row['total'] - row['pos'])} sur {int(row['total'])} avis)"
        )

    # Points forts (> 95% positif)
    for var, row in grp[grp["pct_pos"] > 95].sort_values("pct_pos", ascending=False).iterrows():
        recs["points_forts"].append(
            f"<b>{var}</b> : {row['pct_pos']:.1f}% de satisfaction "
            f"({int(row['pos'])} avis positifs)"
        )

    # Alertes (produits avec beaucoup de volume ET taux négatif élevé)
    for var, row in grp[(grp["pct_neg"] > 10) & (grp["total"] > 200)].iterrows():
        recs["alertes"].append(
            f"<b>{var}</b> représente {int(row['total'])} avis avec "
            f"{row['pct_neg']:.1f}% de mécontentement — impact client élevé."
        )

    return recs


# ─────────────────────────────────────────────────────────────
# ASSEMBLAGE PDF
# ─────────────────────────────────────────────────────────────

def build_pdf(output_path, df, n_before):
    from datetime import datetime
    styles = build_styles()
    date_str = datetime.now().strftime("%B %Y")

    # Stats globales
    n     = len(df)
    pos_n = int(df["predicted_sentiment"].sum())
    neg_n = n - pos_n
    pos_pct = pos_n / n * 100
    neg_pct = neg_n / n * 100
    avg_rating = df["rating"].mean()

    neg_reviews = df[df["predicted_sentiment"] == 0]["verified_reviews"].tolist()
    pos_reviews = df[df["predicted_sentiment"] == 1]["verified_reviews"].tolist()
    recs = generate_recommendations(df)

    # ── Document ──────────────────────────────────────────────
    doc = SimpleDocTemplate(
        output_path, pagesize=A4,
        leftMargin=2*cm, rightMargin=2*cm,
        topMargin=2*cm, bottomMargin=2*cm,
    )

    story = []

    # ── PAGE DE GARDE ─────────────────────────────────────────
    # onFirstPage dessine tout via canvas — on passe juste à la page suivante
    story.append(PageBreak())

    # ── PAGE RÉSUMÉ EXÉCUTIF ──────────────────────────────────
    story += section_title("Résumé Exécutif", styles)
    story.append(Paragraph(
        f"Ce rapport présente l'analyse de <b>{n:,}</b> avis clients "
        f"collectés sur la gamme de produits <b>Amazon Alexa</b>. "
        f"L'analyse couvre la satisfaction globale, les tendances par produit, "
        f"les principales plaintes identifiées et des recommandations concrètes "
        f"pour améliorer l'expérience client.",
        styles["body"],
    ))
    story.append(Spacer(1, 0.4*cm))

    # KPIs
    story.append(kpi_table([
        (f"{n:,}",         "Avis analysés"),
        (f"{pos_pct:.1f}%","Satisfaction globale"),
        (f"{neg_pct:.1f}%","Taux d'insatisfaction"),
        (f"{avg_rating:.2f}/5", "Note moyenne"),
        (f"{df['variation'].nunique()}", "Produits évalués"),
    ], styles))
    story.append(Spacer(1, 0.5*cm))

    # Jauge (pleine largeur)
    gauge_buf = plot_satisfaction_gauge(pos_pct)
    gauge_img = Image(gauge_buf)
    gauge_img.drawWidth  = 15 * cm
    gauge_img.drawHeight = 4.0 * cm
    story.append(gauge_img)
    story.append(Spacer(1, 0.4*cm))

    # Donut centré
    donut_buf = plot_sentiment_donut(pos_pct, neg_pct)
    donut_img = Image(donut_buf)
    donut_img.drawWidth  = 9 * cm
    donut_img.drawHeight = 9 * cm
    donut_tbl = Table([[donut_img]], colWidths=[17*cm])
    donut_tbl.setStyle(TableStyle([("ALIGN", (0,0), (-1,-1), "CENTER")]))
    story.append(donut_tbl)
    story.append(PageBreak())

    # ── SECTION 1 : DISTRIBUTION DES ÉVALUATIONS ─────────────
    story += section_title("1. Distribution des Évaluations", styles)
    story.append(Paragraph(
        f"La majorité des clients ({round(df[df['rating']==5].shape[0]/n*100,1)}%) "
        f"attribuent la note maximale de 5 étoiles. "
        f"Les évaluations faibles (1 et 2 étoiles) représentent "
        f"{round((df[df['rating']<=2].shape[0]/n*100),1)}% des avis, "
        f"ce qui constitue un signal d'alerte à surveiller.",
        styles["body"],
    ))
    story.append(rl_img(plot_rating_bar(df), w_cm=15, aspect=0.5))

    rating_data = [["Évaluation", "Nombre d'avis", "Part (%)", "Sentiment dominant"]]
    for r in sorted(df["rating"].unique()):
        sub = df[df["rating"] == r]
        cnt = len(sub)
        pct = cnt / n * 100
        dom = "Positif ✓" if sub["predicted_sentiment"].mean() > 0.5 else "Négatif ✗"
        rating_data.append([f"★ {r}", str(cnt), f"{pct:.1f}%", dom])
    story.append(Spacer(1, 0.3*cm))
    story.append(make_table(rating_data, [3, 4, 3.5, 6.5]))
    story.append(PageBreak())

    # ── SECTION 2 : SENTIMENT PAR PRODUIT ────────────────────
    story += section_title("2. Analyse du Sentiment par Produit", styles)
    story.append(Paragraph(
        "Le graphique ci-dessous présente la répartition des avis positifs "
        "et négatifs pour chaque variation du produit. "
        "Les variations avec le plus fort taux d'insatisfaction sont indiquées "
        "à droite de chaque barre.",
        styles["body"],
    ))
    story.append(rl_img(plot_sentiment_by_variation(df), w_cm=17, aspect=0.60))

    # Tableau détaillé
    grp = df.groupby("variation").agg(
        total=("predicted_sentiment", "count"),
        pos=("predicted_sentiment", "sum"),
    ).sort_values("total", ascending=False)
    grp["neg"]     = grp["total"] - grp["pos"]
    grp["pct_pos"] = (grp["pos"]  / grp["total"] * 100).round(1)
    grp["pct_neg"] = (grp["neg"]  / grp["total"] * 100).round(1)

    var_data = [["Variation", "Total", "Positifs", "Négatifs", "Satisfaction"]]
    for var, row in grp.iterrows():
        satisfaction = "🟢 Excellent" if row["pct_pos"] >= 95 else \
                       "🟡 Correct"   if row["pct_pos"] >= 85 else \
                       "🔴 À améliorer"
        var_data.append([
            var[:32],
            str(int(row["total"])),
            f"{int(row['pos'])} ({row['pct_pos']}%)",
            f"{int(row['neg'])} ({row['pct_neg']}%)",
            satisfaction,
        ])
    story.append(Spacer(1, 0.3*cm))
    story.append(make_table(var_data, [6, 2.2, 3.5, 3.5, 3.3]))
    story.append(PageBreak())

    # ── SECTION 3 : ANALYSE DES PLAINTES ─────────────────────
    story += section_title("3. Analyse des Plaintes Clients", styles)
    story.append(Paragraph(
        f"Sur les <b>{neg_n}</b> avis négatifs identifiés, une analyse textuelle "
        f"révèle les thèmes récurrents exprimés par les clients insatisfaits. "
        f"Ces mots-clés représentent les axes prioritaires d'amélioration.",
        styles["body"],
    ))

    story.append(rl_img(plot_top_complaints(neg_reviews), w_cm=16, aspect=0.5))
    story.append(Spacer(1, 0.3*cm))
    story.append(Paragraph("Nuage des mots — Avis négatifs", styles["h2"]))
    story.append(rl_img(plot_wordcloud_neg(neg_reviews), w_cm=16, aspect=0.46))
    story.append(PageBreak())

    # ── SECTION 4 : POINTS FORTS ─────────────────────────────
    story += section_title("4. Points Forts — Ce que les Clients Apprécient", styles)
    story.append(Paragraph(
        f"Les <b>{pos_n:,}</b> avis positifs ({pos_pct:.1f}%) expriment "
        f"une forte satisfaction. Les thèmes dominants dans les retours positifs "
        f"reflètent les atouts perçus du produit.",
        styles["body"],
    ))
    story.append(rl_img(plot_wordcloud_pos(pos_reviews), w_cm=16, aspect=0.46))
    story.append(Spacer(1, 0.3*cm))

    # Longueur des avis
    story.append(Paragraph("Comportement des clients selon leur satisfaction", styles["h2"]))
    story.append(Paragraph(
        f"Les clients insatisfaits rédigent des avis significativement plus longs "
        f"(moyenne : <b>{df[df['predicted_sentiment']==0]['length'].mean():.0f} caractères</b>) "
        f"que les clients satisfaits "
        f"(moyenne : <b>{df[df['predicted_sentiment']==1]['length'].mean():.0f} caractères</b>). "
        f"Cela indique que les clients négatifs prennent plus de soin à détailler "
        f"leurs insatisfactions.",
        styles["body"],
    ))
    story.append(rl_img(plot_length_by_sentiment(df), w_cm=16, aspect=0.42))
    story.append(PageBreak())

    # ── SECTION 5 : RECOMMANDATIONS ──────────────────────────
    story += section_title("5. Recommandations", styles)

    # Alertes prioritaires
    if recs["alertes"]:
        story.append(Paragraph("⚠️  Alertes Prioritaires", styles["h2"]))
        for r in recs["alertes"]:
            story.append(Paragraph(f"• {r}", styles["bullet"]))
        story.append(Spacer(1, 0.3*cm))

    # Produits à améliorer
    if recs["ameliorer"]:
        story.append(Paragraph("🔴  Produits Nécessitant une Attention", styles["h2"]))
        for r in recs["ameliorer"]:
            story.append(Paragraph(f"• {r}", styles["bullet"]))
        story.append(Spacer(1, 0.3*cm))

    # Points forts
    if recs["points_forts"]:
        story.append(Paragraph("🟢  Produits à Mettre en Avant", styles["h2"]))
        for r in recs["points_forts"]:
            story.append(Paragraph(f"• {r}", styles["bullet"]))
        story.append(Spacer(1, 0.3*cm))

    # Recommandations générales
    story.append(Paragraph("📋  Recommandations Générales", styles["h2"]))
    general = [
        "Investiguer les plaintes récurrentes liées aux mots-clés identifiés "
        "(pannes, retours produit, connectivité) pour prioriser les corrections.",
        f"Le taux d'insatisfaction global de <b>{neg_pct:.1f}%</b> reste gérable "
        f"mais mérite un suivi mensuel pour détecter toute dégradation.",
        "Capitaliser sur les variations les mieux notées pour les campagnes "
        "marketing et les recommandations clients.",
        "Mettre en place un système de suivi des avis négatifs en temps réel "
        "pour identifier rapidement les nouvelles tendances d'insatisfaction.",
    ]
    for g in general:
        story.append(Paragraph(f"• {g}", styles["bullet"]))

    story.append(Spacer(1, 0.5*cm))
    story.append(hr_line(C["blue"], thickness=1))
    story.append(Paragraph(
        f"<i>Rapport d'Analyse de Sentiments — Amazon Alexa — {date_str}</i>",
        ParagraphStyle("footer", fontSize=8, fontName="Helvetica-Oblique",
                       textColor=colors.HexColor(C["mid"]), alignment=TA_CENTER),
    ))

    # ── BUILD avec page de garde ──────────────────────────────
    def on_first_page(canvas, doc):
        cover_page_callback(canvas, doc,
                            "Amazon Alexa — Produits Echo",
                            n, date_str)

    def on_later_pages(canvas, doc):
        # Header
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor(C["mid"]))
        canvas.drawString(2*cm, PAGE_H - 1.2*cm,
                          "Rapport d'Analyse de Sentiments — Amazon Alexa")
        canvas.drawRightString(PAGE_W - 2*cm, PAGE_H - 1.2*cm,
                               f"Page {doc.page - 1}")
        canvas.setStrokeColor(colors.HexColor(C["light"]))
        canvas.setLineWidth(0.5)
        canvas.line(2*cm, PAGE_H - 1.4*cm, PAGE_W - 2*cm, PAGE_H - 1.4*cm)
        # Footer
        canvas.line(2*cm, 1.5*cm, PAGE_W - 2*cm, 1.5*cm)
        canvas.drawCentredString(PAGE_W/2, 1.0*cm,
                                 "Document confidentiel — Usage interne")
        canvas.restoreState()

    doc.build(story,
              onFirstPage=on_first_page,
              onLaterPages=on_later_pages)
    print(f"\n✅  PDF généré : {output_path}\n")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",   default="amazon_alexa.tsv")
    parser.add_argument("--models", default="Models")
    parser.add_argument("--output", default="rapport_sentiments.pdf")
    args = parser.parse_args()

    print("📂  Chargement des données...")
    df, n_before = load_data(args.data)
    print(f"    {len(df)} reviews ({n_before - len(df)} ligne(s) nulle(s) supprimée(s))")

    print("🤖  Chargement du modèle...")
    cv, scaler, model = load_model(args.models)

    print("🔧  Analyse des sentiments en cours...")
    df = predict_all(df, cv, scaler, model)
    pos = int(df["predicted_sentiment"].sum())
    print(f"    {pos} avis positifs / {len(df)-pos} avis négatifs détectés")

    print("📄  Génération du PDF...")
    build_pdf(args.output, df, n_before)


if __name__ == "__main__":
    main()
