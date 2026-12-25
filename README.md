# ☕ Starbucks Drink Calorie Classifier — Decision Tree

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.1%2B-orange?logo=scikit-learn)](https://scikit-learn.org)
[![ML](https://img.shields.io/badge/ML-Classification-green)](https://scikit-learn.org/stable/supervised_learning.html)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> End-to-end ML pipeline to classify Starbucks beverages by calorie category using a Decision Tree Classifier.
> Part of my AI Engineering portfolio demonstrating classical ML foundations alongside LLM/RAG systems.

---

## Problem Statement

Classify 242 Starbucks drinks into 3 calorie categories using 17 nutritional features:

| Category | Calories | Count |
|----------|----------|-------|
| Low | < 150 kcal | 86 |
| Medium | 150–350 kcal | 112 |
| High | > 350 kcal | 44 |

---

## Model Results

| Split | Records | Accuracy |
|-------|---------|----------|
| Training (70%) | 169 | **98.82%** |
| Validation (10%) | 25 | **84.00%** |
| Test (20%) | 48 | **91.67%** |

**Best depth (sweep 1–15):** d=1 → 92.0% val accuracy

**Top features by importance:**
1. Cholesterol (mg) — 0.6285
2. Total Carbohydrates (g) — 0.1273
3. Trans Fat (g) — 0.1152

**Highest calorie drink:** White Chocolate Mocha (Without Whipped Cream) - 2% Milk — **510 kcal**

---

## Dataset

| File | Description | Rows |
|------|-------------|------|
| starbucks_drinkMenu_expanded.csv | Full nutritional menu (primary) | 242 |
| starbucks-menu-nutrition-drinks.csv | Supplementary drinks data | 179 |
| starbucks-menu-nutrition-food.csv | Food items nutrition | 115 |

---

## Project Structure

```
starbucks-decision-tree/
├── data/
│   ├── starbucks_drinkMenu_expanded.csv      # Primary dataset
│   ├── starbucks-menu-nutrition-drinks.csv
│   └── starbucks-menu-nutrition-food.csv
├── notebooks/
│   └── Starbucks_Calorie_Classifier.ipynb   # Full analysis with outputs
├── src/
│   └── starbucks_decision_tree.py           # Modular Python script
├── requirements.txt
└── README.md
```

---

## Pipeline

```
1. Load → 2. Clean (handle NaN, 'varies') → 3. EDA (5 charts)
     ↓
4. Categorize calories → 5. Encode features → 6. Split 70/20/10
     ↓
7. Train Decision Tree (gini, depth=5) → 8. Depth Sweep (1-15)
     ↓
9. Evaluate (accuracy + confusion matrix) → 10. Save .pkl
```

---

## Quick Start

```bash
git clone https://github.com/Ahmad-AI-Engineer/starbucks-decision-tree.git
cd starbucks-decision-tree
pip install -r requirements.txt
python src/starbucks_decision_tree.py
```

---

## Key Insights

- **Cholesterol** is the strongest predictor of calorie category (63% importance)
- Decision Tree with depth=1 already achieves 92% validation accuracy — the classification boundary is simple
- High-calorie drinks (>350 kcal) are predominantly from Frappuccino & Signature Espresso categories

---

## Author

**Muhammad Ahmad** | AI Engineer | MS Artificial Intelligence — Superior University Lahore
GitHub: [Ahmad-AI-Engineer](https://github.com/Ahmad-AI-Engineer) | Kaggle: [ahmadaiengineer](https://kaggle.com/ahmadaiengineer)
