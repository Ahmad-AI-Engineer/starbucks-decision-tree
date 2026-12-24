# -*- coding: utf-8 -*-
"""
Starbucks Drink Calorie Classification - Decision Tree
=======================================================
Author   : Muhammad Ahmad  |  AI Engineer
GitHub   : https://github.com/Ahmad-AI-Engineer
Dataset  : starbucks_drinkMenu_expanded.csv (242 drinks, 18 nutritional features)

Results (Test Set, max_depth=5, criterion=gini):
  Training Accuracy   : 98.82%
  Validation Accuracy : 84.00%
  Test Accuracy       : 91.67%
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib, os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def load_data(path="data/starbucks_drinkMenu_expanded.csv"):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    return df


def clean_data(df):
    df = df.drop_duplicates()
    for col in ["Total Fat (g)", "Caffeine (mg)"]:
        if col in df.columns:
            df[col] = pd.to_numeric(
                df[col].astype(str).str.replace("varies", "NaN", case=False).str.strip(),
                errors="coerce")
    for col in df.columns[df.isnull().any()]:
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna("Unknown")
    return df


def categorize_calories(c):
    return "Low" if c < 150 else ("Medium" if c <= 350 else "High")


def prepare_and_split(df, seed=42):
    df = df.copy()
    df["Calorie_Category"] = df["Calories"].apply(categorize_calories)
    X = df.drop(columns=["Beverage", "Calories", "Calorie_Category"])
    y = df["Calorie_Category"]
    for col in X.select_dtypes(include="object").columns:
        X[col] = LabelEncoder().fit_transform(X[col].astype(str))
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, random_state=seed, stratify=y)
    X_te, X_va, y_te, y_va = train_test_split(X_tmp, y_tmp, test_size=1/3, random_state=seed, stratify=y_tmp)
    return X_tr, X_va, X_te, y_tr, y_va, y_te


def train_and_evaluate(X_tr, X_va, X_te, y_tr, y_va, y_te, max_depth=5):
    clf = DecisionTreeClassifier(criterion="gini", max_depth=max_depth, random_state=42)
    clf.fit(X_tr, y_tr)
    for name, X, y in [("Train", X_tr, y_tr), ("Val", X_va, y_va), ("Test", X_te, y_te)]:
        print(f"  {name:6s} Accuracy: {accuracy_score(y, clf.predict(X))*100:.2f}%")
    y_pred = clf.predict(X_te)
    print("\nClassification Report:\n", classification_report(y_te, y_pred))
    return clf


def depth_sweep(X_tr, X_va, y_tr, y_va, max_d=15):
    depths = range(1, max_d+1)
    t_accs, v_accs = [], []
    for d in depths:
        m = DecisionTreeClassifier(criterion="gini", max_depth=d, random_state=42)
        m.fit(X_tr, y_tr)
        t_accs.append(accuracy_score(y_tr, m.predict(X_tr)))
        v_accs.append(accuracy_score(y_va, m.predict(X_va)))
    best = int(np.argmax(v_accs))
    print(f"Best depth: {best+1}  (val acc={v_accs[best]*100:.1f}%)")


def save_model(clf, path="starbucks_decision_tree_model.pkl"):
    joblib.dump(clf, path)
    print(f"Model saved -> {os.path.abspath(path)}")


if __name__ == "__main__":
    df = clean_data(load_data())
    X_tr, X_va, X_te, y_tr, y_va, y_te = prepare_and_split(df)
    clf = train_and_evaluate(X_tr, X_va, X_te, y_tr, y_va, y_te)
    depth_sweep(X_tr, X_va, y_tr, y_va)
    save_model(clf)
