"""
whale_classifier.py
───────────────────
Trains a Random Forest on the multi-feature dataset produced by whale_data.py.
Outputs:
  • classification_plot.png   – confusion matrix + ROC curve
  • feature_importance.png    – which sensors matter most
  • whale_classifier_model.pkl– saved model for use by the alert system
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pickle
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, auc, classification_report,
    precision_recall_curve, average_precision_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

OUT_DIR = Path("outputs")
OUT_DIR.mkdir(exist_ok=True)

FEATURES = ["SST", "chlorophyll", "acoustic_db", "depth_m", "current_mps"]
FEATURE_LABELS = {
    "SST":          "SST (°C)",
    "chlorophyll":  "Chlorophyll (mg/m³)",
    "acoustic_db":  "Acoustic Energy (dB)",
    "depth_m":      "Depth (m)",
    "current_mps":  "Current Speed (m/s)",
}


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Load data
# ─────────────────────────────────────────────────────────────────────────────
def load_data():
    path = OUT_DIR / "simulated_sst.csv"
    if not path.exists():
        raise FileNotFoundError(
            "simulated_sst.csv not found — run whale_data.py first."
        )
    df = pd.read_csv(path)
    X = df[FEATURES].values
    y = df["label"].values
    return X, y, df


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Build & evaluate model
# ─────────────────────────────────────────────────────────────────────────────
def build_and_evaluate(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    # Pipeline: scaling is not strictly needed for RF, but good practice
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=5,
            class_weight="balanced",   # handles the 40/60 imbalance
            random_state=42,
            n_jobs=-1,
        )),
    ])

    # Cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv,
                                scoring="roc_auc", n_jobs=-1)
    print(f"[classifier] CV ROC-AUC: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

    model.fit(X_train, y_train)
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    acc = (y_pred == y_test).mean()
    print(f"[classifier] Test accuracy : {acc:.3f}")
    print("[classifier] Classification report:")
    print(classification_report(y_test, y_pred,
                                target_names=["No Whale", "Whale"]))

    return model, X_train, X_test, y_train, y_test, y_pred, y_proba


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Diagnostic plots
# ─────────────────────────────────────────────────────────────────────────────
def plot_classification_results(model, X_test, y_test, y_pred, y_proba):
    fig = plt.figure(figsize=(16, 5))
    gs  = gridspec.GridSpec(1, 3, figure=fig, wspace=0.35)

    # ── Confusion matrix ──────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0])
    cm  = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=["No Whale", "Whale"])
    disp.plot(ax=ax1, colorbar=False, cmap="Blues")
    ax1.set_title("Confusion Matrix", fontsize=12, fontweight="bold")

    # ── ROC curve ─────────────────────────────────────────────────────────
    ax2  = fig.add_subplot(gs[1])
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)
    ax2.plot(fpr, tpr, color="#1565C0", lw=2,
             label=f"ROC AUC = {roc_auc:.3f}")
    ax2.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
    ax2.fill_between(fpr, tpr, alpha=0.12, color="#1565C0")
    ax2.set_xlabel("False Positive Rate")
    ax2.set_ylabel("True Positive Rate")
    ax2.set_title("ROC Curve", fontsize=12, fontweight="bold")
    ax2.legend(fontsize=9)
    ax2.set_xlim([0, 1]); ax2.set_ylim([0, 1.02])

    # ── Precision-Recall curve ────────────────────────────────────────────
    ax3  = fig.add_subplot(gs[2])
    prec, rec, _ = precision_recall_curve(y_test, y_proba)
    ap = average_precision_score(y_test, y_proba)
    ax3.plot(rec, prec, color="#B71C1C", lw=2,
             label=f"Avg Precision = {ap:.3f}")
    ax3.fill_between(rec, prec, alpha=0.12, color="#B71C1C")
    ax3.set_xlabel("Recall (Sensitivity)")
    ax3.set_ylabel("Precision")
    ax3.set_title("Precision-Recall Curve", fontsize=12, fontweight="bold")
    ax3.legend(fontsize=9)
    ax3.set_xlim([0, 1]); ax3.set_ylim([0, 1.02])

    fig.suptitle("Whale Detection Model Performance", fontsize=14,
                 fontweight="bold", y=1.01)
    fig.savefig(OUT_DIR / "classification_plot.png", dpi=150,
                bbox_inches="tight")
    print("[classifier] Classification plot saved.")
    plt.close(fig)


def plot_feature_importance(model):
    rf   = model.named_steps["clf"]
    imps = rf.feature_importances_
    std  = np.std([t.feature_importances_ for t in rf.estimators_], axis=0)

    order = np.argsort(imps)[::-1]
    sorted_labels = [FEATURE_LABELS[FEATURES[i]] for i in order]
    sorted_imps   = imps[order]
    sorted_std    = std[order]

    fig, ax = plt.subplots(figsize=(8, 4))
    colors = plt.cm.viridis(np.linspace(0.2, 0.85, len(FEATURES)))
    bars = ax.barh(sorted_labels[::-1], sorted_imps[::-1],
                   xerr=sorted_std[::-1], color=colors[::-1],
                   align="center", capsize=4)
    ax.set_xlabel("Mean Decrease in Impurity (MDI importance)")
    ax.set_title("Sensor / Feature Importance for Whale Detection",
                 fontsize=12, fontweight="bold")
    ax.axvline(x=1/len(FEATURES), color="grey", linestyle="--",
               linewidth=1, label="Equal importance baseline")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "feature_importance.png", dpi=150,
                bbox_inches="tight")
    print("[classifier] Feature importance plot saved.")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Save model
# ─────────────────────────────────────────────────────────────────────────────
def save_model(model):
    path = OUT_DIR / "whale_classifier_model.pkl"
    with open(path, "wb") as f:
        pickle.dump({"model": model, "features": FEATURES}, f)
    print(f"[classifier] Model saved → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    X, y, df = load_data()
    model, X_train, X_test, y_train, y_test, y_pred, y_proba = \
        build_and_evaluate(X, y)
    plot_classification_results(model, X_test, y_test, y_pred, y_proba)
    plot_feature_importance(model)
    save_model(model)
    print("[classifier] Done.")
