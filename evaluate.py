#!/usr/bin/env python3
"""
evaluate.py — Baseline Comparison for CONTINUUM
================================================
Runs five methods on each before/after pair in a CSV and reports
accuracy, macro F1, and a confusion matrix for each method.

Methods compared:
  1. Continuum      (10-factor heuristic)       — the main algorithm
  2. SSIM           (structural similarity)      — classical baseline
  3. Pixel-diff     (mean absolute difference)   — trivial baseline
  4. CLIP           (ViT-B/32 embeddings)        — ML baseline
  5. ResNet-50      (ImageNet CNN features)      — ML baseline

ML baselines use pretrained models with NO fine-tuning on this task.
This is intentional: it tests whether domain-specific heuristics
beat generic deep learning representations out of the box.

Install ML dependencies:
    pip install torch torchvision transformers

Usage:
    # Generate synthetic test images first:
    python generate_test_images.py --output test_images

    # Then evaluate (all 5 methods):
    python evaluate.py test_images/test_cases.csv

    # Skip ML models (faster, no torch needed):
    python evaluate.py test_images/test_cases.csv --no-ml

    # Point to continuum.py in a different directory:
    python evaluate.py test_images/test_cases.csv --continuum-dir path/to/continuum
"""

import sys
import os
import csv
import argparse
import warnings
import contextlib
import io
from pathlib import Path
from collections import Counter

import numpy as np
import cv2
from skimage.metrics import structural_similarity as ssim_fn

warnings.filterwarnings('ignore')

VERDICTS = ['DETERIORATING', 'STABLE', 'IMPROVING']
WORKING_SIZE = (512, 384)  # (w, h) — must match continuum.py

# ─────────────────────────────────────────────────────────────
# LAZY ML MODEL LOADER
# Models are downloaded once and cached by transformers/torch.
# CLIP  (~340 MB on first run)  — openai/clip-vit-base-patch32
# ResNet (~100 MB on first run) — torchvision IMAGENET1K_V1
# ─────────────────────────────────────────────────────────────

_cache = {}  # holds loaded models so they are only loaded once per run


def _get_clip():
    if 'clip' not in _cache:
        try:
            from transformers import CLIPProcessor, CLIPModel
            import torch
            print("  [ML] Loading CLIP (openai/clip-vit-base-patch32)…", flush=True)
            model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
            processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
            model.eval()
            _cache['clip'] = (model, processor, torch)
            print("  [ML] CLIP ready.", flush=True)
        except ImportError:
            _cache['clip'] = None
    return _cache['clip']


def _get_resnet():
    if 'resnet' not in _cache:
        try:
            import torch
            import torchvision.models as tvm
            import torchvision.transforms as tvt
            print("  [ML] Loading ResNet-50 (ImageNet weights)…", flush=True)
            resnet = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V1)
            # Remove the final classification head — keep the 2048-d feature vector
            feature_extractor = torch.nn.Sequential(*list(resnet.children())[:-1])
            feature_extractor.eval()
            transform = tvt.Compose([
                tvt.ToPILImage(),
                tvt.Resize((224, 224)),
                tvt.ToTensor(),
                tvt.Normalize(mean=[0.485, 0.456, 0.406],
                              std=[0.229, 0.224, 0.225]),
            ])
            _cache['resnet'] = (feature_extractor, transform, torch)
            print("  [ML] ResNet-50 ready.", flush=True)
        except ImportError:
            _cache['resnet'] = None
    return _cache['resnet']


# ─────────────────────────────────────────────────────────────
# LOAD CONTINUUM
# ─────────────────────────────────────────────────────────────

def load_continuum(continuum_dir=None):
    """Import continuum.analyze() from the given directory or CWD."""
    search_dirs = []
    if continuum_dir:
        search_dirs.append(str(continuum_dir))
    search_dirs += [
        str(Path(__file__).parent),
        os.getcwd(),
    ]
    for d in search_dirs:
        candidate = Path(d) / 'continuum.py'
        if candidate.exists():
            if d not in sys.path:
                sys.path.insert(0, d)
            from continuum import analyze
            return analyze, str(candidate)
    raise FileNotFoundError(
        "Cannot find continuum.py. Use --continuum-dir to specify its location."
    )


# ─────────────────────────────────────────────────────────────
# BASELINES
# ─────────────────────────────────────────────────────────────

def _load_pair(path_before, path_after):
    """Load and resize both images. Returns (img_b, img_a) or (None, None)."""
    img_b = cv2.imread(path_before)
    img_a = cv2.imread(path_after)
    if img_b is None or img_a is None:
        return None, None
    img_b = cv2.resize(img_b, WORKING_SIZE, interpolation=cv2.INTER_AREA)
    img_a = cv2.resize(img_a, WORKING_SIZE, interpolation=cv2.INTER_AREA)
    return img_b, img_a


# ─────────────────────────────────────────────────────────────
# ML BASELINES
# ─────────────────────────────────────────────────────────────

def clip_baseline(path_before, path_after):
    """
    CLIP embedding similarity (openai/clip-vit-base-patch32).

    Encodes both images with the CLIP vision encoder and measures
    cosine similarity between the resulting 512-d feature vectors.
    Low similarity → significant change; direction from brightness delta.

    Why this is a fair ML baseline: CLIP is a large pretrained model
    (400M image-text pairs) with no fine-tuning for damage detection.
    It uses learned semantic representations, not hand-crafted features.
    """
    loaded = _get_clip()
    if loaded is None:
        return 'UNAVAILABLE', {}

    model, processor, torch = loaded
    import torch.nn.functional as F

    img_b, img_a = _load_pair(path_before, path_after)
    if img_b is None:
        return 'STABLE', {}

    rgb_b = cv2.cvtColor(img_b, cv2.COLOR_BGR2RGB)
    rgb_a = cv2.cvtColor(img_a, cv2.COLOR_BGR2RGB)

    with torch.no_grad():
        inputs_b = processor(images=rgb_b, return_tensors="pt")
        inputs_a = processor(images=rgb_a, return_tensors="pt")
        raw_b = model.get_image_features(**inputs_b)
        raw_a = model.get_image_features(**inputs_a)
        feat_b = F.normalize(raw_b.pooler_output if hasattr(raw_b, 'pooler_output') else raw_b, dim=-1)
        feat_a = F.normalize(raw_a.pooler_output if hasattr(raw_a, 'pooler_output') else raw_a, dim=-1)
        similarity = (feat_b * feat_a).sum().item()  # cosine sim ∈ [-1, 1]

    brightness_delta = float(cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY).mean()) - \
                       float(cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY).mean())
    diff_mag = 1.0 - similarity  # treat 1-cosine as a distance proxy

    verdict = _delta_to_verdict(similarity, brightness_delta, diff_mag,
                                ssim_threshold=0.92, diff_threshold=0.08)
    return verdict, {'clip_cosine_sim': round(similarity, 4),
                     'brightness_delta': round(brightness_delta, 2)}


def resnet_baseline(path_before, path_after):
    """
    ResNet-50 deep feature distance (ImageNet pretrained, no fine-tuning).

    Extracts the 2048-d penultimate layer feature vector from both images
    and measures cosine similarity. Low similarity → significant change.

    Why this is a fair ML baseline: ResNet-50 is trained on 1.2M ImageNet
    images for object classification. Using it here as a change detector
    is a zero-shot transfer — it was never trained for this task.
    """
    loaded = _get_resnet()
    if loaded is None:
        return 'UNAVAILABLE', {}

    feature_extractor, transform, torch = loaded

    img_b, img_a = _load_pair(path_before, path_after)
    if img_b is None:
        return 'STABLE', {}

    rgb_b = cv2.cvtColor(img_b, cv2.COLOR_BGR2RGB)
    rgb_a = cv2.cvtColor(img_a, cv2.COLOR_BGR2RGB)

    with torch.no_grad():
        feat_b = feature_extractor(transform(rgb_b).unsqueeze(0)).squeeze().numpy()
        feat_a = feature_extractor(transform(rgb_a).unsqueeze(0)).squeeze().numpy()

    # Cosine similarity between 2048-d feature vectors
    norm_b = np.linalg.norm(feat_b) + 1e-9
    norm_a = np.linalg.norm(feat_a) + 1e-9
    similarity = float(np.dot(feat_b / norm_b, feat_a / norm_a))

    brightness_delta = float(cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY).mean()) - \
                       float(cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY).mean())
    diff_mag = 1.0 - similarity

    verdict = _delta_to_verdict(similarity, brightness_delta, diff_mag,
                                ssim_threshold=0.95, diff_threshold=0.05)
    return verdict, {'resnet_cosine_sim': round(similarity, 4),
                     'brightness_delta': round(brightness_delta, 2)}


def _delta_to_verdict(ssim_score, brightness_delta, diff_magnitude,
                      ssim_threshold=0.75, diff_threshold=0.08,
                      brightness_min=4.0):
    """
    Shared decision rule used by both SSIM and pixel-diff baselines.

    Logic:
      - If change is small  → STABLE
      - If change is large  → direction determined by brightness delta
          brighter after    → IMPROVING  (more light = less damage in most domains)
          darker after      → DETERIORATING
          ambiguous         → DETERIORATING (conservative default)
    """
    significant = (ssim_score < ssim_threshold) or (diff_magnitude > diff_threshold)
    if not significant:
        return 'STABLE'
    if brightness_delta > brightness_min:
        return 'IMPROVING'
    if brightness_delta < -brightness_min:
        return 'DETERIORATING'
    return 'DETERIORATING'  # change detected but direction unclear → conservative


def ssim_baseline(path_before, path_after):
    """
    SSIM-based verdict.
    Measures structural similarity (luminance, contrast, texture structure).
    """
    img_b, img_a = _load_pair(path_before, path_after)
    if img_b is None:
        return 'STABLE', {}

    gray_b = cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY)
    gray_a = cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY)

    score = ssim_fn(gray_b, gray_a, data_range=255)
    brightness_delta = float(gray_a.mean()) - float(gray_b.mean())
    diff_mag = float(np.mean(np.abs(gray_a.astype(np.float32) - gray_b.astype(np.float32)))) / 255.0

    verdict = _delta_to_verdict(score, brightness_delta, diff_mag)
    return verdict, {'ssim': round(score, 4), 'brightness_delta': round(brightness_delta, 2)}


def pixeldiff_baseline(path_before, path_after):
    """
    Mean absolute pixel difference verdict.
    Simplest possible change metric.
    """
    img_b, img_a = _load_pair(path_before, path_after)
    if img_b is None:
        return 'STABLE', {}

    diff = float(np.mean(np.abs(img_a.astype(np.float32) - img_b.astype(np.float32)))) / 255.0
    brightness_delta = float(img_a.mean()) - float(img_b.mean())

    # Derive a pseudo-SSIM score from diff so we can reuse the same rule
    pseudo_ssim = 1.0 - (diff * 5)  # rough mapping: diff=0.2 ≈ ssim=0.0
    verdict = _delta_to_verdict(pseudo_ssim, brightness_delta, diff)
    return verdict, {'mean_abs_diff': round(diff, 4), 'brightness_delta': round(brightness_delta, 2)}


# ─────────────────────────────────────────────────────────────
# METRICS (no sklearn dependency)
# ─────────────────────────────────────────────────────────────

def accuracy(gt, pred):
    return sum(g == p for g, p in zip(gt, pred)) / len(gt) if gt else 0.0


def precision_recall_f1_per_class(gt, pred, labels):
    metrics = {}
    for cls in labels:
        tp = sum(g == cls and p == cls for g, p in zip(gt, pred))
        fp = sum(g != cls and p == cls for g, p in zip(gt, pred))
        fn = sum(g == cls and p != cls for g, p in zip(gt, pred))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        metrics[cls] = {'precision': prec, 'recall': rec, 'f1': f1, 'support': sum(g == cls for g in gt)}
    macro_f1 = sum(v['f1'] for v in metrics.values()) / len(labels)
    return metrics, macro_f1


def confusion_matrix(gt, pred, labels):
    n = len(labels)
    idx = {l: i for i, l in enumerate(labels)}
    cm = [[0] * n for _ in range(n)]
    for g, p in zip(gt, pred):
        if g in idx and p in idx:
            cm[idx[g]][idx[p]] += 1
    return cm


# ─────────────────────────────────────────────────────────────
# REPORT PRINTER
# ─────────────────────────────────────────────────────────────

def print_method_report(name, gt, pred):
    acc = accuracy(gt, pred)
    per_class, macro_f1 = precision_recall_f1_per_class(gt, pred, VERDICTS)
    cm = confusion_matrix(gt, pred, VERDICTS)

    print(f"\n  ┌─ {name} {'─'*(50 - len(name))}┐")
    print(f"  │  Accuracy : {acc:.1%}{'':>34}│")
    print(f"  │  Macro F1 : {macro_f1:.3f}{'':>34}│")
    print(f"  │{'':>52}│")
    print(f"  │  {'CLASS':<16} {'PREC':>6} {'RECALL':>7} {'F1':>6} {'SUP':>5}  │")
    print(f"  │  {'─'*46}  │")
    for cls in VERDICTS:
        m = per_class[cls]
        print(f"  │  {cls:<16} {m['precision']:>6.3f} {m['recall']:>7.3f} {m['f1']:>6.3f} {m['support']:>5}  │")
    print(f"  │{'':>52}│")
    print(f"  │  Confusion matrix (rows=GT, cols=Pred){'':>12}│")
    abbr = ['DET', 'STB', 'IMP']
    print(f"  │        {'':>3}  {'   '.join(abbr)}  {'':>18}│")
    for row, lbl in zip(cm, abbr):
        cells = '  '.join(f'{v:>3}' for v in row)
        print(f"  │  GT {lbl}  {cells}  {'':>18}│")
    print(f"  └{'─'*52}┘")


# ─────────────────────────────────────────────────────────────
# MAIN EVALUATION LOOP
# ─────────────────────────────────────────────────────────────

def evaluate_all(csv_path, continuum_dir=None, output_path=None, run_ml=True):
    analyze, continuum_location = load_continuum(continuum_dir)

    with open(csv_path, newline='') as f:
        rows = list(csv.DictReader(f))

    if not rows:
        print("CSV is empty — nothing to evaluate.")
        return

    print(f"\n{'═'*62}")
    print(f"  CONTINUUM — Baseline Evaluation")
    print(f"  continuum.py : {continuum_location}")
    print(f"  Test CSV     : {csv_path}")
    print(f"  Test cases   : {len(rows)}")
    print(f"  ML baselines : {'enabled' if run_ml else 'disabled (--no-ml)'}")
    print(f"{'═'*62}\n")

    # Trigger model loading up front so the download message appears once
    if run_ml:
        _get_clip()
        _get_resnet()
        print()

    # Distribution summary
    counts = Counter(r['ground_truth'] for r in rows)
    print(f"  Ground truth distribution:")
    for v in VERDICTS:
        bar = '█' * counts.get(v, 0)
        print(f"    {v:<16} {counts.get(v, 0):>3}  {bar}")
    print()

    results = []

    for i, row in enumerate(rows):
        before = row['before']
        after  = row['after']
        domain = row.get('domain', 'general')
        gt     = row['ground_truth']

        b_name = Path(before).name
        a_name = Path(after).name
        print(f"  [{i+1:>2}/{len(rows)}] ({domain:<10}) {b_name} → {a_name}")

        # ── Continuum ──────────────────────────────────────
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                analysis = analyze(before, after, domain=domain)
            c_verdict = analysis['verdict']
            c_index   = analysis['deterioration_index']
            c_conf    = analysis['confidence']
        except Exception as e:
            print(f"          ⚠  Continuum error: {e}")
            c_verdict, c_index, c_conf = 'STABLE', 0, 'LOW'

        # ── Classical baselines ────────────────────────────
        s_verdict, s_meta = ssim_baseline(before, after)
        p_verdict, p_meta = pixeldiff_baseline(before, after)

        # ── ML baselines ───────────────────────────────────
        if run_ml:
            cl_verdict, cl_meta = clip_baseline(before, after)
            rn_verdict, rn_meta = resnet_baseline(before, after)
        else:
            cl_verdict, cl_meta = 'SKIPPED', {}
            rn_verdict, rn_meta = 'SKIPPED', {}

        def mark(v): return '✓' if v == gt else ('·' if v in ('UNAVAILABLE', 'SKIPPED') else '✗')

        print(f"          GT: {gt:<16}  "
              f"Continuum {mark(c_verdict)} {c_verdict:<16}  "
              f"SSIM {mark(s_verdict)} {s_verdict:<16}  "
              f"PixDiff {mark(p_verdict)} {p_verdict:<16}  "
              f"CLIP {mark(cl_verdict)} {cl_verdict:<16}  "
              f"ResNet {mark(rn_verdict)} {rn_verdict}")

        results.append({
            'pair':              f"{b_name} / {a_name}",
            'domain':            domain,
            'ground_truth':      gt,
            'continuum':         c_verdict,
            'continuum_index':   c_index,
            'continuum_conf':    c_conf,
            'ssim_verdict':      s_verdict,
            'ssim_score':        s_meta.get('ssim', ''),
            'pixdiff_verdict':   p_verdict,
            'pixdiff_value':     p_meta.get('mean_abs_diff', ''),
            'clip_verdict':      cl_verdict,
            'clip_sim':          cl_meta.get('clip_cosine_sim', ''),
            'resnet_verdict':    rn_verdict,
            'resnet_sim':        rn_meta.get('resnet_cosine_sim', ''),
        })

    # ── Summary ──────────────────────────────────────────────
    gt_all  = [r['ground_truth']   for r in results]
    c_all   = [r['continuum']      for r in results]
    s_all   = [r['ssim_verdict']   for r in results]
    p_all   = [r['pixdiff_verdict']for r in results]
    cl_all  = [r['clip_verdict']   for r in results]
    rn_all  = [r['resnet_verdict'] for r in results]

    print(f"\n\n{'═'*62}")
    print(f"  RESULTS SUMMARY")
    print(f"{'═'*62}")

    print_method_report('Continuum  (10-factor heuristic)', gt_all, c_all)
    print_method_report('SSIM       (classical baseline) ', gt_all, s_all)
    print_method_report('Pixel-Diff (classical baseline) ', gt_all, p_all)
    if run_ml and 'UNAVAILABLE' not in cl_all:
        print_method_report('CLIP       (ML — ViT-B/32)      ', gt_all, cl_all)
    if run_ml and 'UNAVAILABLE' not in rn_all:
        print_method_report('ResNet-50  (ML — ImageNet CNN)  ', gt_all, rn_all)

    # ── Head-to-head comparison table ────────────────────────
    _, c_f1  = precision_recall_f1_per_class(gt_all, c_all,  VERDICTS)
    _, s_f1  = precision_recall_f1_per_class(gt_all, s_all,  VERDICTS)
    _, p_f1  = precision_recall_f1_per_class(gt_all, p_all,  VERDICTS)

    methods = {
        'Continuum':  (accuracy(gt_all, c_all),  c_f1),
        'SSIM':       (accuracy(gt_all, s_all),  s_f1),
        'PixDiff':    (accuracy(gt_all, p_all),  p_f1),
    }
    if run_ml and 'UNAVAILABLE' not in cl_all:
        _, cl_f1 = precision_recall_f1_per_class(gt_all, cl_all, VERDICTS)
        methods['CLIP'] = (accuracy(gt_all, cl_all), cl_f1)
    if run_ml and 'UNAVAILABLE' not in rn_all:
        _, rn_f1 = precision_recall_f1_per_class(gt_all, rn_all, VERDICTS)
        methods['ResNet-50'] = (accuracy(gt_all, rn_all), rn_f1)

    print(f"\n  {'─'*52}")
    print(f"  HEAD-TO-HEAD  (sorted by Macro F1)")
    print(f"  {'─'*52}")
    print(f"  {'METHOD':<22} {'ACCURACY':>9} {'MACRO F1':>9}  RANK")
    print(f"  {'─'*52}")

    ranked = sorted(methods.items(), key=lambda x: x[1][1], reverse=True)
    for rank, (name, (acc, f1)) in enumerate(ranked, 1):
        crown = ' ← best' if rank == 1 else ''
        tag   = '[heuristic]' if name == 'Continuum' else '[ML]' if name in ('CLIP', 'ResNet-50') else '[classical]'
        print(f"  {name:<16} {tag:<8}  {acc:>8.1%}  {f1:>8.3f}  #{rank}{crown}")

    # ── Continuum vs best ML ──────────────────────────────────
    ml_methods = {k: v for k, v in methods.items() if k in ('CLIP', 'ResNet-50')}
    if ml_methods:
        best_ml_name, (best_ml_acc, best_ml_f1) = max(ml_methods.items(), key=lambda x: x[1][1])
        delta_f1  = c_f1 - best_ml_f1
        delta_acc = methods['Continuum'][0] - best_ml_acc
        sign_f1   = '+' if delta_f1  >= 0 else ''
        sign_acc  = '+' if delta_acc >= 0 else ''
        print(f"\n  {'─'*52}")
        print(f"  Continuum vs best ML baseline ({best_ml_name}):")
        print(f"    Accuracy delta : {sign_acc}{delta_acc:.1%}")
        print(f"    Macro F1 delta : {sign_f1}{delta_f1:.3f}")
        if delta_f1 > 0.05:
            print(f"  ✓ Domain-specific heuristic OUTPERFORMS the best ML baseline.")
        elif delta_f1 < -0.05:
            print(f"  ✗ ML baseline outperforms the heuristic on this test set.")
        else:
            print(f"  ~ Heuristic and best ML baseline are roughly equivalent.")

    # ── Save CSV ─────────────────────────────────────────────
    out_path = output_path or str(Path(csv_path).parent / 'evaluation_results.csv')
    with open(out_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(f"\n  Full results saved → {out_path}")


# ─────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Evaluate CONTINUUM heuristic against classical and ML baselines',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python evaluate.py test_images/test_cases.csv
  python evaluate.py test_images/test_cases.csv --no-ml
  python evaluate.py test_images/test_cases.csv --output results.csv
  python evaluate.py test_images/test_cases.csv --continuum-dir ../continuum

Install ML dependencies (CLIP + ResNet-50):
  pip install torch torchvision transformers
        """
    )
    parser.add_argument('csv',
                        help='Path to test-set CSV (columns: before,after,domain,ground_truth)')
    parser.add_argument('--continuum-dir', default=None,
                        help='Directory containing continuum.py (default: same dir as evaluate.py)')
    parser.add_argument('--output', default=None,
                        help='Path for output CSV (default: <csv_dir>/evaluation_results.csv)')
    parser.add_argument('--no-ml', action='store_true',
                        help='Skip CLIP and ResNet-50 baselines (faster, no torch/transformers needed)')
    args = parser.parse_args()

    evaluate_all(args.csv, continuum_dir=args.continuum_dir,
                 output_path=args.output, run_ml=not args.no_ml)
