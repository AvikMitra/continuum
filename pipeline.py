#!/usr/bin/env python3
"""
pipeline.py — Continuum → Random Forest Pipeline
==================================================
Extracts image-diff features from continuum.py for each (before, after) pair
in a CSV, then trains a Random Forest to predict `ground_truth`.

Usage:
    python pipeline.py --csv dataset.csv
    python pipeline.py --csv dataset.csv --cache features_cache.csv  # reuse cached features
    python pipeline.py --csv dataset.csv --predict                    # run on full dataset
"""

import argparse
import warnings
import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import LabelEncoder
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib

warnings.filterwarnings('ignore')

# ── Continuum import ──────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
from continuum import analyze

# ── Constants ─────────────────────────────────────────────────────────────────
METRICS = [
    'edge_density', 'edge_color', 'fractal_dim', 'damage_area',
    'color_shift', 'texture_entropy', 'gradient_energy',
    'branch_points', 'dark_spread', 'symmetry_loss',
]

# For each metric we pull 4 values → 40 features + 2 global = 42 total
FEATURE_COLS = (
    [f'{m}_{s}' for m in METRICS for s in ('before', 'after', 'delta', 'pct_change')]
    + ['deterioration_index', 'align_conf']
)


# ── Feature extraction ────────────────────────────────────────────────────────

def extract_features_row(before: str, after: str, domain: str = 'general') -> dict | None:
    """Run continuum.analyze() on one image pair and flatten the output to a feature dict."""
    try:
        result = analyze(before, after, domain=domain)
    except Exception as e:
        print(f"  [WARN] analyze() failed for {Path(before).name} → {e}", file=sys.stderr)
        return None

    feats: dict = {}
    for metric in METRICS:
        r = result['results'].get(metric, {})
        feats[f'{metric}_before']     = r.get('before', np.nan)
        feats[f'{metric}_after']      = r.get('after', np.nan)
        feats[f'{metric}_delta']      = r.get('delta', np.nan)
        feats[f'{metric}_pct_change'] = r.get('pct_change', np.nan)

    feats['deterioration_index'] = result.get('deterioration_index', np.nan)
    feats['align_conf']          = result.get('align_conf', np.nan)
    return feats


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Iterate over CSV rows and collect features, skipping failed rows."""
    records = []
    total = len(df)
    for i, row in df.iterrows():
        print(f"  [{i + 1}/{total}] Processing {Path(str(row['before'])).name} …")
        feats = extract_features_row(
            str(row['before']),
            str(row['after']),
            domain=str(row.get('domain', 'general')),
        )
        if feats is not None:
            feats['_idx'] = i
            records.append(feats)

    return pd.DataFrame(records).set_index('_idx')


# ── Model training & evaluation ───────────────────────────────────────────────

def train_and_evaluate(X: pd.DataFrame, y: np.ndarray, label_names: list[str]) -> RandomForestClassifier:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        class_weight='balanced',   # handles imbalanced ground_truth classes
        random_state=42,
        n_jobs=-1,
    )

    # Cross-validation on training fold
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(rf, X_train, y_train, cv=cv, scoring='f1_macro')
    print(f"\n5-Fold CV macro-F1 on train: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)

    print("\n── Test-set Classification Report ──────────────────────────")
    print(classification_report(y_test, y_pred, target_names=label_names))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=label_names).plot(ax=ax, colorbar=False)
    ax.set_title('Confusion Matrix — Test Set')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=150)
    print("Saved → confusion_matrix.png")

    # Feature importances (top 20)
    importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(10, 6))
    importances.head(20).plot(kind='barh', ax=ax)
    ax.invert_yaxis()
    ax.set_title('Top-20 Feature Importances (Random Forest)')
    ax.set_xlabel('Mean Decrease in Impurity')
    plt.tight_layout()
    plt.savefig('feature_importances.png', dpi=150)
    print("Saved → feature_importances.png")

    return rf


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description='Continuum → Random Forest pipeline')
    parser.add_argument('--csv',     required=True,  help='Path to the dataset CSV')
    parser.add_argument('--cache',   default=None,   help='Path to save/load cached feature CSV')
    parser.add_argument('--model',   default='rf_model.joblib', help='Where to save the trained model')
    parser.add_argument('--predict', action='store_true',
                        help='After training, run predictions on the full dataset and save to predictions.csv')
    return parser.parse_args()


def main():
    args = parse_args()

    # ── Load CSV ──────────────────────────────────────────────────────────────
    print(f"Loading dataset: {args.csv}")
    df = pd.read_csv(args.csv)

    required = {'before', 'after', 'ground_truth'}
    missing = required - set(df.columns)
    if missing:
        sys.exit(f"CSV is missing required columns: {missing}")

    # ── Feature matrix ────────────────────────────────────────────────────────
    if args.cache and Path(args.cache).exists():
        print(f"Loading cached features from: {args.cache}")
        feat_df = pd.read_csv(args.cache, index_col=0)
    else:
        print(f"\nExtracting features for {len(df)} image pairs …")
        feat_df = build_feature_matrix(df)
        if args.cache:
            feat_df.to_csv(args.cache)
            print(f"Feature cache saved → {args.cache}")

    # Align df and feat_df (drop rows where extraction failed)
    df = df.loc[feat_df.index]
    X = feat_df[FEATURE_COLS].copy()

    # Fill any remaining NaNs with column medians
    X = X.fillna(X.median(numeric_only=True))

    # ── Labels ────────────────────────────────────────────────────────────────
    le = LabelEncoder()
    y = le.fit_transform(df['ground_truth'].astype(str))
    label_names = list(le.classes_)
    print(f"\nClasses: {label_names}")
    print(f"Distribution:\n{pd.Series(df['ground_truth']).value_counts().to_string()}")
    print(f"\nFeature matrix shape: {X.shape}")

    # ── Train ─────────────────────────────────────────────────────────────────
    print("\nTraining Random Forest …")
    rf = train_and_evaluate(X, y, label_names)

    # Save model
    joblib.dump({'model': rf, 'label_encoder': le, 'feature_cols': FEATURE_COLS}, args.model)
    print(f"\nModel saved → {args.model}")

    # ── Optional: full-dataset predictions ───────────────────────────────────
    if args.predict:
        proba = rf.predict_proba(X)
        pred_labels = le.inverse_transform(rf.predict(X))
        out_df = df[['before', 'after', 'ground_truth']].copy()
        out_df['predicted'] = pred_labels
        for cls, col in zip(le.classes_, proba.T):
            out_df[f'prob_{cls}'] = col
        out_df.to_csv('predictions.csv', index=False)
        print("Full-dataset predictions saved → predictions.csv")


if __name__ == '__main__':
    main()
