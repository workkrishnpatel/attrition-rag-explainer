"""
train_models.py
-----------------
Trains several ML experiment variants on the HR attrition dataset and
writes each run as a structured, human-readable "experiment report"
(.txt) into experiments/. These reports are the knowledge base that
the RAG layer (src/rag_pipeline.py) will later retrieve from.

Each report captures:
  - what changed vs a baseline (algorithm / hyperparameters / features)
  - performance metrics (accuracy, precision, recall, f1, roc-auc)
  - confusion matrix
  - top feature importances
  - a short natural-language interpretation

Run:
    python src/train_models.py
Produces:
    experiments/exp_XX_<name>.txt   (one per run)
    experiments/summary.json        (machine-readable index of all runs)
"""

import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    from sklearn.ensemble import GradientBoostingClassifier as XGBClassifier
    HAS_XGB = False

DATA_PATH = "data/hr_attrition.csv"
EXPERIMENTS_DIR = "experiments"
RANDOM_STATE = 42


def load_and_encode(path=DATA_PATH, drop_cols=None):
    df = pd.read_csv(path)
    drop_cols = drop_cols or []
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    y = (df["Attrition"] == "Yes").astype(int)
    X = df.drop(columns=["Attrition"])
    X = pd.get_dummies(X, drop_first=True)
    return X, y


def evaluate(model, X_test, y_test):
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else preds
    return {
        "accuracy": round(accuracy_score(y_test, preds), 4),
        "precision": round(precision_score(y_test, preds, zero_division=0), 4),
        "recall": round(recall_score(y_test, preds, zero_division=0), 4),
        "f1": round(f1_score(y_test, preds, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_test, probs), 4),
        "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
    }


def top_features(model, feature_names, n=8):
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])
    else:
        return []
    idx = np.argsort(importances)[::-1][:n]
    return [(feature_names[i], round(float(importances[i]), 4)) for i in idx]


def write_report(run_id, name, description, params, drop_cols, metrics, features, notes, path):
    lines = []
    lines.append(f"EXPERIMENT REPORT â€” {run_id}: {name}")
    lines.append(f"Generated: {datetime.now(timezone.utc).isoformat()}")
    lines.append("")
    lines.append(f"Description: {description}")
    lines.append(f"Hyperparameters: {json.dumps(params)}")
    if drop_cols:
        lines.append(f"Features excluded from this run: {', '.join(drop_cols)}")
    else:
        lines.append("Features excluded from this run: none (full feature set used)")
    lines.append("")
    lines.append("Performance metrics:")
    lines.append(f"  - Accuracy:  {metrics['accuracy']}")
    lines.append(f"  - Precision: {metrics['precision']} (of predicted 'will leave', how many actually left)")
    lines.append(f"  - Recall:    {metrics['recall']} (of employees who actually left, how many we caught)")
    lines.append(f"  - F1 score:  {metrics['f1']}")
    lines.append(f"  - ROC-AUC:   {metrics['roc_auc']}")
    lines.append(f"  - Confusion matrix [[TN, FP], [FN, TP]]: {metrics['confusion_matrix']}")
    lines.append("")
    lines.append("Top features driving predictions in this run:")
    for feat, score in features:
        lines.append(f"  - {feat}: importance {score}")
    lines.append("")
    lines.append("Notes / interpretation:")
    lines.append(notes)
    lines.append("")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return "\n".join(lines)


def run_experiment(run_id, name, description, model_factory, drop_cols=None, notes=""):
    X, y = load_and_encode(drop_cols=drop_cols)
    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model, params, needs_scaling = model_factory()
    if needs_scaling:
        model.fit(X_train_s, y_train)
        metrics = evaluate(model, X_test_s, y_test)
    else:
        model.fit(X_train, y_train)
        metrics = evaluate(model, X_test, y_test)

    features = top_features(model, feature_names)

    report_path = os.path.join(EXPERIMENTS_DIR, f"{run_id}.txt")
    report_text = write_report(
        run_id, name, description, params, drop_cols or [], metrics, features, notes, report_path
    )

    return {
        "run_id": run_id,
        "name": name,
        "description": description,
        "metrics": metrics,
        "top_features": features,
        "report_path": report_path,
    }


def main():
    os.makedirs(EXPERIMENTS_DIR, exist_ok=True)
    summary = []

    experiments = [
        dict(
            run_id="exp_01_logreg_baseline",
            name="Logistic Regression â€” baseline",
            description="Baseline linear model using the full feature set, no exclusions.",
            model_factory=lambda: (
                LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
                {"max_iter": 1000}, True,
            ),
            notes=(
                "This is the reference run every other experiment is compared against. "
                "Logistic Regression is fast and interpretable but assumes linear "
                "relationships between features and attrition risk."
            ),
        ),
        dict(
            run_id="exp_02_logreg_no_overtime",
            name="Logistic Regression â€” OverTime feature removed",
            description="Same as baseline but the OverTime_Yes feature was dropped to test its impact.",
            model_factory=lambda: (
                LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
                {"max_iter": 1000}, True,
            ),
            drop_cols=["OverTime"],
            notes=(
                "OverTime is one of the strongest single predictors of attrition in this "
                "dataset (employees working overtime leave far more often). Removing it "
                "should measurably hurt recall, since the model loses its clearest signal "
                "for the 'will leave' class."
            ),
        ),
        dict(
            run_id="exp_03_random_forest_default",
            name="Random Forest â€” default depth",
            description="RandomForestClassifier with 200 trees, unrestricted depth, full feature set.",
            model_factory=lambda: (
                RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
                {"n_estimators": 200, "max_depth": None}, False,
            ),
            notes=(
                "Random Forest can capture non-linear interactions (e.g. 'low income AND "
                "overtime AND far from home' compounding risk) that Logistic Regression "
                "cannot. Expected to improve over the linear baseline, especially recall."
            ),
        ),
        dict(
            run_id="exp_04_random_forest_shallow",
            name="Random Forest â€” max_depth=5 (regularized)",
            description="Same Random Forest but max_depth capped at 5 to reduce overfitting.",
            model_factory=lambda: (
                RandomForestClassifier(n_estimators=200, max_depth=5, random_state=RANDOM_STATE),
                {"n_estimators": 200, "max_depth": 5}, False,
            ),
            notes=(
                "Constraining tree depth trades some training-set fit for better "
                "generalization. Watch whether test performance actually improves or "
                "just accuracy stays flat while recall on the minority ('Yes') class "
                "changes â€” that's the real signal for an imbalanced target like this one."
            ),
        ),
        dict(
            run_id="exp_05_xgboost_default",
            name=f"{'XGBoost' if HAS_XGB else 'GradientBoosting (XGBoost fallback)'} â€” default",
            description="Gradient-boosted trees, 200 estimators, learning_rate 0.1.",
            model_factory=lambda: (
                XGBClassifier(
                    n_estimators=200, learning_rate=0.1, random_state=RANDOM_STATE,
                    eval_metric="logloss", use_label_encoder=False,
                ) if HAS_XGB else XGBClassifier(
                    n_estimators=200, learning_rate=0.1, random_state=RANDOM_STATE
                ),
                {"n_estimators": 200, "learning_rate": 0.1}, False,
            ),
            notes=(
                "Gradient boosting builds trees sequentially, each correcting the previous "
                "one's errors. Usually the strongest performer on structured/tabular data "
                "like this HR dataset, at the cost of being less directly interpretable "
                "than a single tree or linear model."
            ),
        ),
        dict(
            run_id="exp_06_xgboost_tuned",
            name=f"{'XGBoost' if HAS_XGB else 'GradientBoosting (XGBoost fallback)'} â€” lower learning rate, more trees",
            description="Same model family, learning_rate lowered to 0.03 and estimators raised to 400.",
            model_factory=lambda: (
                XGBClassifier(
                    n_estimators=400, learning_rate=0.03, max_depth=4, random_state=RANDOM_STATE,
                    eval_metric="logloss", use_label_encoder=False,
                ) if HAS_XGB else XGBClassifier(
                    n_estimators=400, learning_rate=0.03, max_depth=4, random_state=RANDOM_STATE
                ),
                {"n_estimators": 400, "learning_rate": 0.03, "max_depth": 4}, False,
            ),
            notes=(
                "Lower learning rate + more trees is a classic boosting tradeoff: slower, "
                "more gradual fitting that often generalizes better than a high learning "
                "rate with fewer trees. Compare ROC-AUC against exp_05 to see if the "
                "tradeoff paid off on this dataset."
            ),
        ),
    ]

    for exp in experiments:
        drop_cols = exp.get("drop_cols")
        result = run_experiment(
            exp["run_id"], exp["name"], exp["description"], exp["model_factory"],
            drop_cols=drop_cols, notes=exp["notes"],
        )
        summary.append(result)
        print(f"[{exp['run_id']}] f1={result['metrics']['f1']}  roc_auc={result['metrics']['roc_auc']}")

    with open(os.path.join(EXPERIMENTS_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nWrote {len(summary)} experiment reports to {EXPERIMENTS_DIR}/")


if __name__ == "__main__":
    main()
