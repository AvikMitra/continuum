#!/usr/bin/env python3
"""
prepare_dataset.py — Build before/after CSV for evaluate.py
============================================================
Reads the dermoscopic image Excel files and constructs consecutive
before→after visit pairs for all lesions with longitudinal images.

Ground truth labelling:
  DETERIORATING — melanoma, basal cell carcinoma, squamous cell carcinoma,
                  atypical melanocytic proliferation, actinic keratosis
  STABLE        — benign, nevus, seborrheic keratosis, and all other
                  clinically non-significant diagnoses
  IMPROVING     — not assigned (no treatment/resolution data available)

Output CSV columns (compatible with evaluate.py):
  before, after, domain, ground_truth

Usage:
    python prepare_dataset.py \\
        --general  data/General_Dermosopic_images.xlsx \\
        --highrisk data/HighRisk_Dermoscopic_images.xlsx \\
        --image-dir data/Dermoscopic_Images \\
        --output   dataset.csv

    # Only use lesions that have histopathology-confirmed diagnoses:
    python prepare_dataset.py ... --confirmed-only

    # Only include the first consecutive pair per lesion (less data, cleaner):
    python prepare_dataset.py ... --first-pair-only
"""

import argparse
import csv
import re
from pathlib import Path

import pandas as pd

# ─────────────────────────────────────────────────────────────
# GROUND TRUTH MAPPING
# ─────────────────────────────────────────────────────────────

DETERIORATING_DIAGNOSES = {
    'melanoma',
    'basal cell carcinoma',
    'squamous cell carcinoma',
    'atypical melanocytic proliferation',
    'actinic keratosis',
}

def diagnosis_to_verdict(diagnosis: str) -> str:
    """Map a diagnosis string to DETERIORATING or STABLE."""
    if pd.isna(diagnosis):
        return 'STABLE'
    return 'DETERIORATING' if str(diagnosis).strip().lower() in DETERIORATING_DIAGNOSES else 'STABLE'


# ─────────────────────────────────────────────────────────────
# PARSING
# ─────────────────────────────────────────────────────────────

def parse_image_id(image_id: str):
    """
    Extract (lesion_key, visit_num) from image IDs like:
      General1_Lesion1_visit2.jpg
      HighRisk1_Lesion5_visit10.jpg
    Returns (None, None) for malformed entries.
    """
    m = re.match(r'(.+_Lesion\d+)_visit(\d+)', str(image_id).strip(), re.IGNORECASE)
    if not m:
        return None, None
    return m.group(1), int(m.group(2))


def load_excel(path: str, cohort: str) -> pd.DataFrame:
    """Load one Excel file, parse IDs, return cleaned DataFrame."""
    df = pd.read_excel(path)
    id_col = df.columns[0]  # always the first column

    df['lesion_key'] = None
    df['visit_num']  = None

    parsed = df[id_col].apply(parse_image_id)
    df['lesion_key'] = parsed.apply(lambda x: x[0])
    df['visit_num']  = parsed.apply(lambda x: x[1])

    # Drop malformed rows
    bad = df['lesion_key'].isna()
    if bad.sum() > 0:
        print(f"  [{cohort}] Skipping {bad.sum()} malformed entries")
    df = df[~bad].copy()

    df['image_id'] = df[id_col]
    df['cohort']   = cohort
    df['verdict']  = df['Diagnosis'].apply(diagnosis_to_verdict)

    return df[['image_id', 'lesion_key', 'visit_num', 'cohort',
               'Diagnosis', 'Histopathologic_Result', 'verdict']]


# ─────────────────────────────────────────────────────────────
# PAIR BUILDER
# ─────────────────────────────────────────────────────────────

def build_pairs(df: pd.DataFrame, image_dir: Path,
                first_pair_only: bool = False,
                confirmed_only: bool = False,
                check_files: bool = True) -> list[dict]:
    """
    For each lesion with ≥2 visits, build consecutive before→after pairs.
    Assigns the lesion's overall verdict to every pair.
    """
    pairs = []
    missing = 0

    for lesion_key, group in df.groupby('lesion_key'):
        group = group.sort_values('visit_num')

        if confirmed_only:
            # Only include lesions with histopathology (not just dermatologist assessment)
            hist_col = 'Histopathologic_Result'
            hist_vals = group[hist_col].fillna('').str.lower()
            confirmed = hist_vals.isin(['histopathology', 'yes'])
            if not confirmed.any():
                continue

        visits = group.reset_index(drop=True)
        if len(visits) < 2:
            continue

        verdict  = visits['verdict'].iloc[0]   # lesion-level label
        cohort   = visits['cohort'].iloc[0]
        domain   = 'skin'

        visit_list = list(range(len(visits) - 1))
        if first_pair_only:
            visit_list = [0]

        for i in visit_list:
            before_id = visits.loc[i,   'image_id']
            after_id  = visits.loc[i+1, 'image_id']

            before_path = image_dir / cohort / before_id
            after_path  = image_dir / cohort / after_id

            if check_files:
                if not before_path.exists() or not after_path.exists():
                    missing += 1
                    continue

            pairs.append({
                'before':       str(before_path),
                'after':        str(after_path),
                'domain':       domain,
                'ground_truth': verdict,
                'lesion_key':   lesion_key,
                'diagnosis':    visits.loc[i, 'Diagnosis'],
            })

    if missing > 0:
        print(f"  ⚠  Skipped {missing} pairs where image files were not found on disk.")
        print(f"     Make sure --image-dir points to the correct folder.")

    return pairs


# ─────────────────────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────────────────────

def print_summary(pairs: list[dict]):
    from collections import Counter
    total = len(pairs)
    verdicts  = Counter(p['ground_truth'] for p in pairs)
    cohorts   = Counter(p['domain']       for p in pairs)
    diagnoses = Counter(p['diagnosis']    for p in pairs)

    print(f"\n  {'─'*52}")
    print(f"  DATASET SUMMARY")
    print(f"  {'─'*52}")
    print(f"  Total pairs     : {total:,}")
    print(f"\n  Ground truth distribution:")
    for v in ['DETERIORATING', 'STABLE', 'IMPROVING']:
        n = verdicts.get(v, 0)
        bar = '█' * min(n // max(total // 40, 1), 40)
        print(f"    {v:<16} {n:>6,}  ({n/total*100:.1f}%)  {bar}")
    print(f"\n  By cohort:")
    for c, n in sorted(cohorts.items()):
        print(f"    {c:<30} {n:>6,}")
    print(f"\n  Top diagnoses in DETERIORATING pairs:")
    det_diags = Counter(p['diagnosis'] for p in pairs if p['ground_truth'] == 'DETERIORATING')
    for d, n in det_diags.most_common(8):
        print(f"    {str(d):<40} {n:>5,}")
    print(f"  {'─'*52}\n")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Prepare before/after CSV for evaluate.py from dermoscopic Excel metadata',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python prepare_dataset.py \\
      --general  data/General_Dermosopic_images.xlsx \\
      --highrisk data/HighRisk_Dermoscopic_images.xlsx \\
      --image-dir data/Dermoscopic_Images \\
      --output dataset.csv

  # Confirmed diagnoses only (histopathology):
  python prepare_dataset.py ... --confirmed-only

  # One pair per lesion (fastest to evaluate):
  python prepare_dataset.py ... --first-pair-only

  # Skip file existence check (useful for testing CSV structure):
  python prepare_dataset.py ... --no-file-check
        """
    )
    parser.add_argument('--general',        required=True,  help='Path to General_Dermosopic_images.xlsx')
    parser.add_argument('--highrisk',       required=True,  help='Path to HighRisk_Dermoscopic_images.xlsx')
    parser.add_argument('--image-dir',      required=True,  help='Root folder containing General/ and HighRisk/ image subfolders')
    parser.add_argument('--output',         default='dataset.csv', help='Output CSV path (default: dataset.csv)')
    parser.add_argument('--confirmed-only', action='store_true', help='Only include lesions with histopathology-confirmed diagnoses')
    parser.add_argument('--first-pair-only',action='store_true', help='Only include the first before/after pair per lesion')
    parser.add_argument('--no-file-check',  action='store_true', help='Skip checking whether image files exist on disk')
    args = parser.parse_args()

    image_dir = Path(args.image_dir)

    print(f"\n  Loading General cohort…")
    gen = load_excel(args.general,  cohort='General')
    print(f"  → {len(gen):,} images, {gen['lesion_key'].nunique():,} lesions")

    print(f"  Loading HighRisk cohort…")
    hr  = load_excel(args.highrisk, cohort='HighRisk')
    print(f"  → {len(hr):,} images, {hr['lesion_key'].nunique():,} lesions")

    combined = pd.concat([gen, hr], ignore_index=True)

    print(f"\n  Building before/after pairs…")
    pairs = build_pairs(
        combined,
        image_dir        = image_dir,
        first_pair_only  = args.first_pair_only,
        confirmed_only   = args.confirmed_only,
        check_files      = not args.no_file_check,
    )

    print_summary(pairs)

    # Write CSV (only columns needed by evaluate.py + lesion_key for traceability)
    out_path = Path(args.output)
    with open(out_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['before', 'after', 'domain', 'ground_truth', 'lesion_key', 'diagnosis'])
        writer.writeheader()
        writer.writerows(pairs)

    print(f"  ✓ CSV saved → {out_path}  ({len(pairs):,} rows)")
    print(f"\n  Next step:")
    print(f"    python evaluate.py {out_path} --no-ml")
    print(f"    python evaluate.py {out_path}  # (with CLIP + ResNet)")


if __name__ == '__main__':
    main()
