#!/usr/bin/env python3
"""
CONTINUUM — Damage Continuity Tracker
======================================
A purely algorithmic (no ML model) image analysis tool that compares
two photos of the same damage site and produces a structured change report.

Usage:
    python continuum.py before.jpg after.jpg [--domain crack|skin|corrosion|rot|general]
    python continuum.py before.jpg after.jpg --domain crack --output report.png

Factors analyzed:
    1.  Edge density & distribution (Canny-based)
    2.  Edge color profile (what colors live on boundaries)
    3.  Fractal dimension of damage region (box-counting)
    4.  Damage area (adaptive threshold masking)
    5.  Color histogram shift (per-channel + HSV)
    6.  Texture entropy (local binary patterns)
    7.  Contrast & gradient energy
    8.  Crack/damage network topology (branch point count)
    9.  Dark region spread (shadows, voids, gaps)
    10. Structural symmetry loss
"""

import sys
import argparse
import warnings
import numpy as np
import cv2
from scipy import ndimage
from scipy.stats import entropy as scipy_entropy
from skimage.feature import local_binary_pattern
from skimage.measure import label, regionprops
from skimage.filters import sobel
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch
from pathlib import Path

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────
# DOMAIN CONFIGURATIONS
# Domain weights define how much each factor contributes to
# the final deterioration score (must sum to 1.0).
# "bad_direction" = which direction of change is worsening:
#   +1 means increase = bad, -1 means decrease = bad
# ─────────────────────────────────────────────────────────────
DOMAINS = {
    'crack': {
        'weights': {
            'edge_density':      0.20,
            'edge_color':        0.10,
            'fractal_dim':       0.20,
            'damage_area':       0.15,
            'color_shift':       0.05,
            'texture_entropy':   0.08,
            'gradient_energy':   0.07,
            'branch_points':     0.10,
            'dark_spread':       0.03,
            'symmetry_loss':     0.02,
        },
        'bad_direction': {
            'edge_density': +1, 'edge_color': +1, 'fractal_dim': +1,
            'damage_area': +1, 'color_shift': +1, 'texture_entropy': +1,
            'gradient_energy': +1, 'branch_points': +1, 'dark_spread': +1,
            'symmetry_loss': +1,
        },
        'description': 'Structural crack / concrete / masonry',
    },
    'skin': {
        'weights': {
            'edge_density':      0.10,
            'edge_color':        0.20,
            'fractal_dim':       0.15,
            'damage_area':       0.20,
            'color_shift':       0.20,
            'texture_entropy':   0.05,
            'gradient_energy':   0.03,
            'branch_points':     0.04,
            'dark_spread':       0.02,
            'symmetry_loss':     0.01,
        },
        'bad_direction': {
            'edge_density': +1, 'edge_color': +1, 'fractal_dim': +1,
            'damage_area': +1, 'color_shift': +1, 'texture_entropy': +1,
            'gradient_energy': +1, 'branch_points': +1, 'dark_spread': +1,
            'symmetry_loss': +1,
        },
        'description': 'Skin lesion / wound / bruising',
    },
    'corrosion': {
        'weights': {
            'edge_density':      0.10,
            'edge_color':        0.25,
            'fractal_dim':       0.10,
            'damage_area':       0.20,
            'color_shift':       0.20,
            'texture_entropy':   0.05,
            'gradient_energy':   0.04,
            'branch_points':     0.03,
            'dark_spread':       0.02,
            'symmetry_loss':     0.01,
        },
        'bad_direction': {
            'edge_density': +1, 'edge_color': +1, 'fractal_dim': +1,
            'damage_area': +1, 'color_shift': +1, 'texture_entropy': +1,
            'gradient_energy': +1, 'branch_points': +1, 'dark_spread': +1,
            'symmetry_loss': +1,
        },
        'description': 'Metal corrosion / rust / oxidation',
    },
    'rot': {
        'weights': {
            'edge_density':      0.10,
            'edge_color':        0.15,
            'fractal_dim':       0.12,
            'damage_area':       0.20,
            'color_shift':       0.18,
            'texture_entropy':   0.12,
            'gradient_energy':   0.05,
            'branch_points':     0.04,
            'dark_spread':       0.03,
            'symmetry_loss':     0.01,
        },
        'bad_direction': {
            'edge_density': +1, 'edge_color': +1, 'fractal_dim': +1,
            'damage_area': +1, 'color_shift': +1, 'texture_entropy': +1,
            'gradient_energy': +1, 'branch_points': +1, 'dark_spread': +1,
            'symmetry_loss': +1,
        },
        'description': 'Wood rot / organic decay / mold',
    },
    'general': {
        'weights': {
            'edge_density':      0.10,
            'edge_color':        0.10,
            'fractal_dim':       0.10,
            'damage_area':       0.10,
            'color_shift':       0.10,
            'texture_entropy':   0.10,
            'gradient_energy':   0.10,
            'branch_points':     0.10,
            'dark_spread':       0.10,
            'symmetry_loss':     0.10,
        },
        'bad_direction': {
            'edge_density': +1, 'edge_color': +1, 'fractal_dim': +1,
            'damage_area': +1, 'color_shift': +1, 'texture_entropy': +1,
            'gradient_energy': +1, 'branch_points': +1, 'dark_spread': +1,
            'symmetry_loss': +1,
        },
        'description': 'General damage (equal weighting)',
    },
}

WORKING_SIZE = (512, 384)  # w, h — normalized working resolution

# ─────────────────────────────────────────────────────────────
# IMAGE LOADING & NORMALIZATION
# ─────────────────────────────────────────────────────────────

def load_image(path):
    """Load and normalize image to working resolution."""
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Cannot load image: {path}")
    img = cv2.resize(img, WORKING_SIZE, interpolation=cv2.INTER_AREA)
    return img  # BGR uint8


def align_images(img_b, img_a):
    """
    Attempt feature-based alignment using ORB.
    Returns (aligned_before, aligned_after, confidence).
    If alignment fails or confidence is low, returns originals + warning.
    """
    gray_b = cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY)
    gray_a = cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(nfeatures=1000)
    kp_b, des_b = orb.detectAndCompute(gray_b, None)
    kp_a, des_a = orb.detectAndCompute(gray_a, None)

    if des_b is None or des_a is None or len(kp_b) < 10 or len(kp_a) < 10:
        return img_b, img_a, 0.0

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = matcher.match(des_b, des_a)
    matches = sorted(matches, key=lambda x: x.distance)
    good = [m for m in matches if m.distance < 60]

    if len(good) < 8:
        return img_b, img_a, 0.0

    pts_b = np.float32([kp_b[m.queryIdx].pt for m in good]).reshape(-1,1,2)
    pts_a = np.float32([kp_a[m.trainIdx].pt for m in good]).reshape(-1,1,2)

    H, mask = cv2.findHomography(pts_a, pts_b, cv2.RANSAC, 5.0)
    if H is None:
        return img_b, img_a, 0.0

    h, w = img_b.shape[:2]
    aligned_a = cv2.warpPerspective(img_a, H, (w, h))

    inlier_ratio = mask.sum() / len(mask) if mask is not None else 0
    confidence = min(1.0, inlier_ratio * (len(good) / 50))

    return img_b, aligned_a, float(confidence)


# ─────────────────────────────────────────────────────────────
# FACTOR 1: EDGE DENSITY
# How many edge pixels exist? More edges = more cracks/damage.
# ─────────────────────────────────────────────────────────────

def compute_edge_density(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    # Auto-threshold using Otsu
    otsu_thresh, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    edges = cv2.Canny(blurred, otsu_thresh * 0.5, otsu_thresh)
    density = edges.sum() / (255 * edges.size)
    return density, edges


# ─────────────────────────────────────────────────────────────
# FACTOR 2: EDGE COLOR PROFILE
# What colors are present along damage boundaries?
# Key insight: damage often introduces NEW colors at edges
# (rust orange, dark rot brown, red blood, white mineral deposits).
# We measure the HSV diversity and dominant hue at edge pixels.
# ─────────────────────────────────────────────────────────────

def compute_edge_color(img, edges):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    edge_mask = edges > 0
    edge_pixels = hsv[edge_mask]

    if len(edge_pixels) == 0:
        return 0.0, np.zeros(18)

    # Hue histogram (18 bins = 20° each)
    hue_hist, _ = np.histogram(edge_pixels[:, 0], bins=18, range=(0, 180))
    hue_hist = hue_hist.astype(float)
    hue_hist /= (hue_hist.sum() + 1e-9)

    # Entropy of hue distribution = color complexity at edges
    hue_entropy = scipy_entropy(hue_hist + 1e-9)

    # Saturation mean at edges (high sat = vivid damage color like rust/blood)
    sat_mean = edge_pixels[:, 1].mean() / 255.0

    score = (hue_entropy / np.log(18)) * 0.5 + sat_mean * 0.5
    return score, hue_hist


# ─────────────────────────────────────────────────────────────
# FACTOR 3: FRACTAL DIMENSION (box-counting)
# Complex, branching damage has higher fractal dimension.
# A healing wound becomes smoother → lower fractal dimension.
# ─────────────────────────────────────────────────────────────

def compute_fractal_dimension(edges):
    binary = (edges > 0).astype(np.uint8)
    if binary.sum() == 0:
        return 1.0

    sizes = [2, 4, 8, 16, 32, 64]
    counts = []
    h, w = binary.shape

    for s in sizes:
        count = 0
        for y in range(0, h, s):
            for x in range(0, w, s):
                if binary[y:y+s, x:x+s].any():
                    count += 1
        counts.append(max(1, count))

    log_s = np.log(1.0 / np.array(sizes))
    log_c = np.log(np.array(counts, dtype=float))

    # Linear regression
    coeffs = np.polyfit(log_s, log_c, 1)
    return abs(coeffs[0])


# ─────────────────────────────────────────────────────────────
# FACTOR 4: DAMAGE AREA
# Isolate the anomalous region using adaptive thresholding
# on the grayscale image. Measure the fraction of pixels
# that are significantly different from background.
# ─────────────────────────────────────────────────────────────

def compute_damage_area(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Adaptive threshold to find dark/abnormal regions
    thresh = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=31, C=8
    )
    # Morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)

    area_ratio = cleaned.sum() / (255 * cleaned.size)
    return area_ratio, cleaned


# ─────────────────────────────────────────────────────────────
# FACTOR 5: COLOR HISTOGRAM SHIFT
# Per-channel (BGR) + Hue + Saturation Wasserstein-style distance.
# Separates lighting change from real color change by comparing
# the SHAPE of distributions, not just means.
# ─────────────────────────────────────────────────────────────

def compute_color_shift(img_b, img_a):
    scores = {}

    # Per-channel histogram distance
    total_dist = 0.0
    for i, ch in enumerate(['B', 'G', 'R']):
        hist_b = cv2.calcHist([img_b], [i], None, [64], [0, 256]).flatten()
        hist_a = cv2.calcHist([img_a], [i], None, [64], [0, 256]).flatten()
        hist_b /= (hist_b.sum() + 1e-9)
        hist_a /= (hist_a.sum() + 1e-9)
        # Bhattacharyya distance: 0 = identical, 1 = totally different
        dist = cv2.compareHist(
            hist_b.astype(np.float32).reshape(-1,1),
            hist_a.astype(np.float32).reshape(-1,1),
            cv2.HISTCMP_BHATTACHARYYA
        )
        scores[ch] = dist
        total_dist += dist

    # HSV hue shift
    hsv_b = cv2.cvtColor(img_b, cv2.COLOR_BGR2HSV)
    hsv_a = cv2.cvtColor(img_a, cv2.COLOR_BGR2HSV)
    hue_b = cv2.calcHist([hsv_b], [0], None, [36], [0, 180]).flatten()
    hue_a = cv2.calcHist([hsv_a], [0], None, [36], [0, 180]).flatten()
    hue_b /= (hue_b.sum() + 1e-9)
    hue_a /= (hue_a.sum() + 1e-9)
    hue_dist = cv2.compareHist(
        hue_b.astype(np.float32).reshape(-1,1),
        hue_a.astype(np.float32).reshape(-1,1),
        cv2.HISTCMP_BHATTACHARYYA
    )
    scores['H'] = hue_dist

    combined = (total_dist / 3) * 0.6 + hue_dist * 0.4
    return min(1.0, combined), scores


# ─────────────────────────────────────────────────────────────
# FACTOR 6: TEXTURE ENTROPY (Local Binary Patterns)
# LBP captures micro-texture. Damage changes texture:
# smooth → rough (deterioration), rough → smooth (healing).
# Entropy of LBP histogram = texture complexity.
# ─────────────────────────────────────────────────────────────

def compute_texture_entropy(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.uint8)
    # LBP: radius=2, n_points=16
    lbp = local_binary_pattern(gray, P=16, R=2, method='uniform')
    n_bins = 18  # uniform LBP with P=16 has 18 uniform patterns
    hist, _ = np.histogram(lbp, bins=n_bins, range=(0, n_bins))
    hist = hist.astype(float)
    hist /= (hist.sum() + 1e-9)
    ent = scipy_entropy(hist + 1e-9)
    return ent / np.log(n_bins)  # normalized to [0,1]


# ─────────────────────────────────────────────────────────────
# FACTOR 7: GRADIENT ENERGY
# Sum of squared gradient magnitudes. High energy = more
# sharp transitions = more complex damage boundary.
# ─────────────────────────────────────────────────────────────

def compute_gradient_energy(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    energy = np.mean(gx**2 + gy**2)
    return min(1.0, energy * 50)  # scale to ~[0,1]


# ─────────────────────────────────────────────────────────────
# FACTOR 8: BRANCH POINT COUNT (damage network topology)
# Skeletonize the damage mask, then count pixels with 3+
# neighbors = branching junctions. More branches = more
# complex fracture network = typically worse damage.
# ─────────────────────────────────────────────────────────────

def compute_branch_points(damage_mask):
    if damage_mask.sum() == 0:
        return 0.0

    # Skeletonize
    from skimage.morphology import skeletonize
    binary = (damage_mask > 0).astype(np.uint8)
    skel = skeletonize(binary).astype(np.uint8)

    if skel.sum() == 0:
        return 0.0

    # Count branch points: pixels with 3+ neighbors in skeleton
    kernel = np.ones((3, 3), dtype=np.uint8)
    neighbor_count = cv2.filter2D(skel.astype(np.float32), -1, kernel.astype(np.float32))
    # A skeleton pixel with neighbor_count >= 4 (itself + 3 neighbors) is a branch point
    branch_mask = (skel > 0) & (neighbor_count >= 4)
    branch_count = branch_mask.sum()

    # Normalize by skeleton length
    skel_length = skel.sum()
    return min(1.0, branch_count / (skel_length + 1) * 10)


# ─────────────────────────────────────────────────────────────
# FACTOR 9: DARK REGION SPREAD
# Voids, holes, deep cracks appear as very dark regions.
# Track the fraction of pixels below a darkness threshold.
# ─────────────────────────────────────────────────────────────

def compute_dark_spread(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Pixels below 15% brightness
    dark_mask = gray < 38
    return dark_mask.sum() / dark_mask.size


# ─────────────────────────────────────────────────────────────
# FACTOR 10: STRUCTURAL SYMMETRY LOSS
# Many intact structures have bilateral or rotational symmetry.
# Damage breaks symmetry. Measure symmetry of the damage mask
# using left/right and top/bottom flip correlation.
# ─────────────────────────────────────────────────────────────

def compute_symmetry_loss(damage_mask):
    if damage_mask.sum() == 0:
        return 0.0

    m = damage_mask.astype(np.float32)
    m /= (m.max() + 1e-9)

    # Horizontal flip correlation
    flipped_h = np.fliplr(m)
    corr_h = np.corrcoef(m.flatten(), flipped_h.flatten())[0, 1]

    # Vertical flip correlation
    flipped_v = np.flipud(m)
    corr_v = np.corrcoef(m.flatten(), flipped_v.flatten())[0, 1]

    # Higher correlation = more symmetric = less damage asymmetry
    avg_corr = (corr_h + corr_v) / 2
    # Symmetry loss = 1 - correlation (clamped)
    return max(0.0, min(1.0, 1.0 - avg_corr))


# ─────────────────────────────────────────────────────────────
# PIXEL-LEVEL DELTA MAP
# Direct pixel difference after alignment, with per-channel
# decomposition and a composite heatmap.
# ─────────────────────────────────────────────────────────────

def compute_delta_map(img_b, img_a):
    diff = img_a.astype(np.float32) - img_b.astype(np.float32)
    abs_diff = np.abs(diff)
    composite = abs_diff.mean(axis=2)  # mean across BGR channels

    # Normalize to [0, 255]
    norm = (composite / composite.max() * 255).astype(np.uint8) if composite.max() > 0 else composite.astype(np.uint8)

    # Create heatmap
    heatmap = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
    return composite, heatmap, diff


# ─────────────────────────────────────────────────────────────
# FULL ANALYSIS PIPELINE
# ─────────────────────────────────────────────────────────────

def analyze(path_before, path_after, domain='general'):
    print(f"\n{'═'*60}")
    print(f"  CONTINUUM — Damage Continuity Analysis")
    print(f"  Domain: {DOMAINS[domain]['description']}")
    print(f"{'═'*60}")

    # Load
    print("\n[1/3] Loading and aligning images...")
    img_b = load_image(path_before)
    img_a = load_image(path_after)

    img_b_aligned, img_a_aligned, align_conf = align_images(img_b, img_a)
    print(f"      Alignment confidence: {align_conf:.1%}")
    if align_conf < 0.3:
        print("      ⚠  Low alignment confidence — results may reflect angle/distance differences")

    # Compute all factors for both images
    print("\n[2/3] Computing change factors...")

    results = {}

    # Factor 1: Edge density
    ed_b, edges_b = compute_edge_density(img_b_aligned)
    ed_a, edges_a = compute_edge_density(img_a_aligned)
    results['edge_density'] = {
        'before': ed_b, 'after': ed_a,
        'delta': ed_a - ed_b,
        'pct_change': (ed_a - ed_b) / (ed_b + 1e-9) * 100,
        'label': 'Edge Density',
        'unit': '',
        'description': 'Fraction of pixels that are edges (Canny)',
    }

    # Factor 2: Edge color
    ec_b, hue_hist_b = compute_edge_color(img_b_aligned, edges_b)
    ec_a, hue_hist_a = compute_edge_color(img_a_aligned, edges_a)
    results['edge_color'] = {
        'before': ec_b, 'after': ec_a,
        'delta': ec_a - ec_b,
        'pct_change': (ec_a - ec_b) / (ec_b + 1e-9) * 100,
        'hue_hist_b': hue_hist_b,
        'hue_hist_a': hue_hist_a,
        'label': 'Edge Color Complexity',
        'unit': '',
        'description': 'Hue diversity + saturation at boundary pixels',
    }

    # Factor 3: Fractal dimension
    fd_b = compute_fractal_dimension(edges_b)
    fd_a = compute_fractal_dimension(edges_a)
    results['fractal_dim'] = {
        'before': fd_b, 'after': fd_a,
        'delta': fd_a - fd_b,
        'pct_change': (fd_a - fd_b) / (fd_b + 1e-9) * 100,
        'label': 'Fractal Dimension',
        'unit': '',
        'description': 'Box-counting fractal dimension of edge network',
    }

    # Factor 4: Damage area
    da_b, mask_b = compute_damage_area(img_b_aligned)
    da_a, mask_a = compute_damage_area(img_a_aligned)
    results['damage_area'] = {
        'before': da_b, 'after': da_a,
        'delta': da_a - da_b,
        'pct_change': (da_a - da_b) / (da_b + 1e-9) * 100,
        'label': 'Damage Area',
        'unit': '%',
        'description': 'Fraction of image occupied by anomalous regions',
    }

    # Factor 5: Color shift
    cs, color_scores = compute_color_shift(img_b_aligned, img_a_aligned)
    results['color_shift'] = {
        'before': 0.0, 'after': cs,
        'delta': cs,
        'pct_change': cs * 100,
        'channel_scores': color_scores,
        'label': 'Color Histogram Shift',
        'unit': '',
        'description': 'Bhattacharyya distance across BGR+H channels',
    }

    # Factor 6: Texture entropy
    te_b = compute_texture_entropy(img_b_aligned)
    te_a = compute_texture_entropy(img_a_aligned)
    results['texture_entropy'] = {
        'before': te_b, 'after': te_a,
        'delta': te_a - te_b,
        'pct_change': (te_a - te_b) / (te_b + 1e-9) * 100,
        'label': 'Texture Entropy (LBP)',
        'unit': '',
        'description': 'Entropy of Local Binary Pattern histogram',
    }

    # Factor 7: Gradient energy
    ge_b = compute_gradient_energy(img_b_aligned)
    ge_a = compute_gradient_energy(img_a_aligned)
    results['gradient_energy'] = {
        'before': ge_b, 'after': ge_a,
        'delta': ge_a - ge_b,
        'pct_change': (ge_a - ge_b) / (ge_b + 1e-9) * 100,
        'label': 'Gradient Energy',
        'unit': '',
        'description': 'Sum of squared Sobel gradients',
    }

    # Factor 8: Branch points
    bp_b = compute_branch_points(mask_b)
    bp_a = compute_branch_points(mask_a)
    results['branch_points'] = {
        'before': bp_b, 'after': bp_a,
        'delta': bp_a - bp_b,
        'pct_change': (bp_a - bp_b) / (bp_b + 1e-9) * 100,
        'label': 'Branch Point Density',
        'unit': '',
        'description': 'Skeleton branching junction density (topology)',
    }

    # Factor 9: Dark spread
    ds_b = compute_dark_spread(img_b_aligned)
    ds_a = compute_dark_spread(img_a_aligned)
    results['dark_spread'] = {
        'before': ds_b, 'after': ds_a,
        'delta': ds_a - ds_b,
        'pct_change': (ds_a - ds_b) / (ds_b + 1e-9) * 100,
        'label': 'Dark Region Spread',
        'unit': '%',
        'description': 'Fraction of very dark pixels (voids/holes)',
    }

    # Factor 10: Symmetry loss
    sl_b = compute_symmetry_loss(mask_b)
    sl_a = compute_symmetry_loss(mask_a)
    results['symmetry_loss'] = {
        'before': sl_b, 'after': sl_a,
        'delta': sl_a - sl_b,
        'pct_change': (sl_a - sl_b) / (sl_b + 1e-9) * 100,
        'label': 'Symmetry Loss',
        'unit': '',
        'description': 'Bilateral asymmetry of damage region',
    }

    # Delta map
    delta_composite, delta_heatmap, delta_raw = compute_delta_map(img_b_aligned, img_a_aligned)

    # ─────────────────────────────────────────────────────────
    # SCORING
    # ─────────────────────────────────────────────────────────

    domain_cfg = DOMAINS[domain]
    weights = domain_cfg['weights']
    bad_dirs = domain_cfg['bad_direction']

    total_score = 0.0
    factor_scores = {}

    for key, w in weights.items():
        r = results[key]
        delta = r['delta']
        bad_dir = bad_dirs[key]

        # Normalize delta to a [-1, +1] range
        # We use a soft sigmoid-like normalization
        normalized = np.tanh(delta * bad_dir * 5)
        weighted = normalized * w
        factor_scores[key] = {
            'normalized': normalized,
            'weighted': weighted,
            'direction': 'worsening' if normalized > 0.05 else ('improving' if normalized < -0.05 else 'stable'),
        }
        total_score += weighted

    # Map to 0-100 deterioration index
    # total_score is in [-1, 1]; 0 = stable
    deterioration_index = int(np.clip(total_score * 100, -100, 100))

    if deterioration_index > 20:
        verdict = 'DETERIORATING'
        verdict_color = '#ff4a4a'
    elif deterioration_index < -20:
        verdict = 'IMPROVING'
        verdict_color = '#4affb8'
    else:
        verdict = 'STABLE'
        verdict_color = '#999999'

    # Confidence based on alignment + color shift
    raw_color_shift = results['color_shift']['delta']
    if align_conf > 0.5 and raw_color_shift < 0.2:
        confidence = 'HIGH'
    elif align_conf < 0.2 or raw_color_shift > 0.4:
        confidence = 'LOW'
    else:
        confidence = 'MEDIUM'

    # ─────────────────────────────────────────────────────────
    # PRINT REPORT
    # ─────────────────────────────────────────────────────────
    print("\n[3/3] Generating report...\n")
    print(f"{'─'*60}")
    print(f"  DETERIORATION INDEX: {deterioration_index:+d}  |  {verdict}  |  Confidence: {confidence}")
    print(f"{'─'*60}")
    print(f"\n  {'FACTOR':<30} {'BEFORE':>8} {'AFTER':>8} {'ΔABS':>8} {'Δ%':>8}  STATUS")
    print(f"  {'─'*70}")

    for key, r in results.items():
        fs = factor_scores[key]
        status_sym = '▲' if fs['direction'] == 'worsening' else ('▼' if fs['direction'] == 'improving' else '·')
        print(f"  {r['label']:<30} {r['before']:>8.4f} {r['after']:>8.4f} {r['delta']:>+8.4f} {r['pct_change']:>+7.1f}%  {status_sym} {fs['direction']}")

    print(f"\n  {'─'*70}")
    print(f"\n  WEIGHTED FACTOR CONTRIBUTIONS:")
    sorted_factors = sorted(factor_scores.items(), key=lambda x: abs(x[1]['weighted']), reverse=True)
    for key, fs in sorted_factors:
        bar_len = int(abs(fs['weighted']) * 200)
        bar = ('█' * bar_len).ljust(20)
        sign = '+' if fs['weighted'] > 0 else '-'
        print(f"  {results[key]['label']:<30} {sign}{bar}  {fs['weighted']:+.4f}")

    # Findings
    print(f"\n  STRUCTURED FINDINGS:")
    findings = generate_findings(results, factor_scores, domain, align_conf)
    for f in findings:
        print(f"  {f}")

    return {
        'results': results,
        'factor_scores': factor_scores,
        'deterioration_index': deterioration_index,
        'verdict': verdict,
        'verdict_color': verdict_color,
        'confidence': confidence,
        'align_conf': align_conf,
        'delta_heatmap': delta_heatmap,
        'delta_composite': delta_composite,
        'edges_b': edges_b,
        'edges_a': edges_a,
        'mask_b': mask_b,
        'mask_a': mask_a,
        'img_b': img_b_aligned,
        'img_a': img_a_aligned,
        'findings': findings,
        'domain': domain,
    }


# ─────────────────────────────────────────────────────────────
# DOMAIN-AWARE FINDINGS GENERATOR
# ─────────────────────────────────────────────────────────────

def generate_findings(results, factor_scores, domain, align_conf):
    findings = []

    ed = results['edge_density']
    fd = results['fractal_dim']
    da = results['damage_area']
    cs = results['color_shift']
    bp = results['branch_points']
    te = results['texture_entropy']
    ec = results['edge_color']
    ds = results['dark_spread']
    sl = results['symmetry_loss']
    ge = results['gradient_energy']

    # Alignment
    if align_conf < 0.3:
        findings.append("⚠  LOW ALIGNMENT: Images have significant perspective/distance differences. Retake from identical position for higher confidence.")
    elif align_conf > 0.7:
        findings.append("✓  Images aligned well — angle/distance variance is low.")

    # Edge density
    if ed['pct_change'] > 15:
        findings.append(f"▲  Edge density increased {ed['pct_change']:+.1f}% — new fractures or surface cracking detected.")
    elif ed['pct_change'] < -15:
        findings.append(f"▼  Edge density decreased {ed['pct_change']:+.1f}% — surface becoming smoother, possible filling or healing.")

    # Fractal dimension
    if fd['pct_change'] > 10:
        findings.append(f"▲  Fractal dimension rose {fd['pct_change']:+.1f}% — damage network is branching and becoming more complex.")
    elif fd['pct_change'] < -10:
        findings.append(f"▼  Fractal dimension dropped {fd['pct_change']:+.1f}% — damage boundary becoming simpler/more consolidated.")

    # Branch points
    if bp['pct_change'] > 20:
        findings.append(f"▲  Branch point density up {bp['pct_change']:+.1f}% — new crack junctions forming (critical topological indicator).")

    # Damage area
    if da['pct_change'] > 10:
        findings.append(f"▲  Affected area grew {da['pct_change']:+.1f}% — damage is spreading.")
    elif da['pct_change'] < -10:
        findings.append(f"▼  Affected area shrank {da['pct_change']:+.1f}% — possible treatment response.")
    else:
        findings.append(f"·  Damage area stable ({da['pct_change']:+.1f}% change).")

    # Color shift
    if cs['delta'] > 0.3:
        findings.append(f"▲  High color shift (Bhattacharyya={cs['delta']:.3f}) — real material change detected, not just lighting.")
    elif cs['delta'] > 0.15:
        findings.append(f"·  Moderate color shift ({cs['delta']:.3f}) — partially explained by lighting variance.")
    else:
        findings.append(f"✓  Color profiles are consistent — photographic conditions stable.")

    # Edge color
    if ec['pct_change'] > 15:
        findings.append(f"▲  Edge color complexity increased {ec['pct_change']:+.1f}% — new pigmentation appearing at boundaries (rust, oxidation, biological staining).")

    # Dark spread
    if ds['pct_change'] > 20:
        findings.append(f"▲  Dark void area expanded {ds['pct_change']:+.1f}% — deepening gaps, holes, or shadow expansion.")

    # Texture
    if te['pct_change'] > 15:
        findings.append(f"▲  Texture entropy up {te['pct_change']:+.1f}% — surface becoming more chaotic (micro-cracking, pitting).")
    elif te['pct_change'] < -15:
        findings.append(f"▼  Texture entropy down {te['pct_change']:+.1f}% — surface homogenizing (possible sealant, tissue regrowth).")

    # Symmetry
    if sl['pct_change'] > 25:
        findings.append(f"▲  Symmetry loss increased {sl['pct_change']:+.1f}% — damage is becoming more asymmetric/irregular.")

    # Domain-specific
    if domain == 'crack' and fd['pct_change'] > 10 and bp['pct_change'] > 15:
        findings.append("⚠  CRACK NETWORK: Both fractal dimension AND branch point density are elevated — pattern consistent with active mechanical stress propagation.")

    if domain == 'skin' and cs['delta'] > 0.2 and da['pct_change'] > 10:
        findings.append("⚠  SKIN: Combined area growth and color shift present — meets pattern threshold for clinical attention (consult a dermatologist).")

    if domain == 'corrosion' and ec['pct_change'] > 10 and cs['delta'] > 0.15:
        findings.append("⚠  CORROSION: Edge color complexity + color shift suggest new oxidation layer forming.")

    if domain == 'rot' and te['pct_change'] > 10 and ds['pct_change'] > 10:
        findings.append("⚠  ROT/DECAY: Texture entropy and dark void spread both increasing — consistent with active biological decomposition.")

    if not findings:
        findings.append("·  No significant changes detected across any tracked factor.")

    return findings


# ─────────────────────────────────────────────────────────────
# VISUALIZATION
# ─────────────────────────────────────────────────────────────

def render_report(analysis, output_path):
    BG = '#0a0a0a'
    TEXT = '#f0f0f0'
    DIM = '#666666'
    ACCENT = '#e8ff4a'
    RED = '#ff4a4a'
    GREEN = '#4affb8'

    plt.rcParams.update({
        'figure.facecolor': BG,
        'axes.facecolor': BG,
        'axes.edgecolor': '#2a2a2a',
        'axes.labelcolor': DIM,
        'xtick.color': DIM,
        'ytick.color': DIM,
        'text.color': TEXT,
        'font.family': 'monospace',
        'figure.dpi': 150,
    })

    fig = plt.figure(figsize=(22, 16), facecolor=BG)
    fig.patch.set_facecolor(BG)

    gs = gridspec.GridSpec(
        5, 6,
        figure=fig,
        hspace=0.55, wspace=0.4,
        top=0.93, bottom=0.04,
        left=0.04, right=0.97
    )

    r = analysis
    verdict_color = r['verdict_color']
    domain_cfg = DOMAINS[r['domain']]

    # ── HEADER ────────────────────────────────────────────────
    fig.text(0.04, 0.97, 'CONTINUUM', fontsize=28, fontweight='bold',
             color=ACCENT, fontfamily='monospace', va='top')
    fig.text(0.185, 0.972, '— DAMAGE CONTINUITY TRACKER', fontsize=10,
             color=DIM, fontfamily='monospace', va='top')
    fig.text(0.04, 0.955, f"Domain: {domain_cfg['description'].upper()}  ·  "
             f"Confidence: {r['confidence']}  ·  "
             f"Alignment: {r['align_conf']:.0%}",
             fontsize=8, color=DIM, fontfamily='monospace', va='top')

    fig.text(0.78, 0.968,
             f"{r['deterioration_index']:+d}",
             fontsize=36, fontweight='bold', color=verdict_color,
             fontfamily='monospace', va='top', ha='center')
    fig.text(0.78, 0.945, r['verdict'],
             fontsize=9, color=verdict_color,
             fontfamily='monospace', va='top', ha='center', fontweight='bold')
    fig.text(0.78, 0.934, 'DETERIORATION INDEX',
             fontsize=6.5, color=DIM,
             fontfamily='monospace', va='top', ha='center')

    # ── ROW 0: IMAGES ─────────────────────────────────────────
    def show_img(ax, img_bgr, title, subtitle=''):
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        ax.imshow(img_rgb)
        ax.set_title(title, fontsize=8, color=DIM, pad=4)
        if subtitle:
            ax.text(0.5, -0.08, subtitle, transform=ax.transAxes,
                    fontsize=6.5, color=DIM, ha='center', va='top')
        ax.axis('off')

    ax_b = fig.add_subplot(gs[0, 0:2])
    show_img(ax_b, r['img_b'], 'BEFORE', 'Earlier state')

    ax_a = fig.add_subplot(gs[0, 2:4])
    show_img(ax_a, r['img_a'], 'AFTER', 'Current state')

    ax_heat = fig.add_subplot(gs[0, 4:6])
    delta_rgb = cv2.cvtColor(r['delta_heatmap'], cv2.COLOR_BGR2RGB)
    ax_heat.imshow(delta_rgb)
    ax_heat.set_title('ΔRGB HEATMAP', fontsize=8, color=DIM, pad=4)
    ax_heat.text(0.5, -0.08, 'black=stable · yellow=change · white=high delta',
                 transform=ax_heat.transAxes, fontsize=6, color=DIM, ha='center', va='top')
    ax_heat.axis('off')

    # ── ROW 1: EDGE MAPS + DAMAGE MASKS ───────────────────────
    def show_gray(ax, img, title, cmap='gray'):
        ax.imshow(img, cmap=cmap, vmin=0, vmax=255 if img.max() > 1 else 1)
        ax.set_title(title, fontsize=7.5, color=DIM, pad=3)
        ax.axis('off')

    ax_eb = fig.add_subplot(gs[1, 0])
    show_gray(ax_eb, r['edges_b'], 'EDGES — Before')

    ax_ea = fig.add_subplot(gs[1, 1])
    show_gray(ax_ea, r['edges_a'], 'EDGES — After')

    # Edge diff
    edge_diff = r['edges_a'].astype(np.float32) - r['edges_b'].astype(np.float32)
    ax_ed = fig.add_subplot(gs[1, 2])
    im = ax_ed.imshow(edge_diff, cmap='RdBu_r', vmin=-255, vmax=255)
    ax_ed.set_title('EDGE DELTA', fontsize=7.5, color=DIM, pad=3)
    ax_ed.axis('off')

    ax_mb = fig.add_subplot(gs[1, 3])
    show_gray(ax_mb, r['mask_b'], 'DAMAGE MASK — Before')

    ax_ma = fig.add_subplot(gs[1, 4])
    show_gray(ax_ma, r['mask_a'], 'DAMAGE MASK — After')

    # Mask diff
    mask_diff = r['mask_a'].astype(np.float32) - r['mask_b'].astype(np.float32)
    ax_md = fig.add_subplot(gs[1, 5])
    ax_md.imshow(mask_diff, cmap='RdBu_r', vmin=-255, vmax=255)
    ax_md.set_title('MASK DELTA', fontsize=7.5, color=DIM, pad=3)
    ax_md.axis('off')

    # ── ROW 2: METRIC BAR CHARTS ──────────────────────────────
    metrics = r['results']
    factor_scores = r['factor_scores']
    keys = list(metrics.keys())
    labels = [metrics[k]['label'].replace(' ', '\n') for k in keys]
    before_vals = [metrics[k]['before'] for k in keys]
    after_vals = [metrics[k]['after'] for k in keys]

    ax_bars = fig.add_subplot(gs[2, 0:4])
    x = np.arange(len(keys))
    w = 0.38
    bars_b = ax_bars.bar(x - w/2, before_vals, w, color='#336699', alpha=0.85, label='Before', zorder=3)
    bars_a = ax_bars.bar(x + w/2, after_vals, w, color='#4affb8', alpha=0.85, label='After', zorder=3)

    for i, (bb, ba) in enumerate(zip(bars_b, bars_a)):
        fs = factor_scores[keys[i]]
        if fs['direction'] == 'worsening':
            ba.set_color(RED)
            ba.set_alpha(0.9)
        elif fs['direction'] == 'improving':
            ba.set_color(GREEN)

    ax_bars.set_xticks(x)
    ax_bars.set_xticklabels(labels, fontsize=6, color=DIM)
    ax_bars.set_ylabel('Value', fontsize=7, color=DIM)
    ax_bars.set_title('ALL FACTORS — BEFORE vs AFTER', fontsize=8, color=DIM, pad=4)
    ax_bars.legend(fontsize=7, loc='upper right')
    ax_bars.set_facecolor(BG)
    ax_bars.grid(axis='y', color='#1a1a1a', zorder=0)
    ax_bars.tick_params(colors=DIM, labelsize=6)
    for spine in ax_bars.spines.values():
        spine.set_edgecolor('#2a2a2a')

    # ── ROW 2: WEIGHTED CONTRIBUTION ──────────────────────────
    ax_contrib = fig.add_subplot(gs[2, 4:6])
    weighted_vals = [factor_scores[k]['weighted'] for k in keys]
    colors = [RED if v > 0.01 else (GREEN if v < -0.01 else '#444') for v in weighted_vals]
    h_bars = ax_contrib.barh(range(len(keys)), weighted_vals, color=colors, alpha=0.85)
    ax_contrib.set_yticks(range(len(keys)))
    ax_contrib.set_yticklabels([metrics[k]['label'] for k in keys], fontsize=6, color=DIM)
    ax_contrib.axvline(0, color='#333', linewidth=1)
    ax_contrib.set_title('WEIGHTED CONTRIBUTION TO SCORE', fontsize=7.5, color=DIM, pad=4)
    ax_contrib.set_facecolor(BG)
    ax_contrib.grid(axis='x', color='#1a1a1a')
    for spine in ax_contrib.spines.values():
        spine.set_edgecolor('#2a2a2a')

    # ── ROW 3: HISTOGRAMS ─────────────────────────────────────
    # Color histograms per channel
    channels = [(0, '#5599ff', 'B'), (1, '#44cc66', 'G'), (2, '#ff5555', 'R')]
    for ci, (ch_idx, ch_color, ch_name) in enumerate(channels):
        ax_ch = fig.add_subplot(gs[3, ci])
        hist_b_vals = cv2.calcHist([r['img_b']], [ch_idx], None, [64], [0,256]).flatten()
        hist_a_vals = cv2.calcHist([r['img_a']], [ch_idx], None, [64], [0,256]).flatten()
        x_ch = np.arange(64)
        ax_ch.fill_between(x_ch, hist_b_vals/hist_b_vals.max(), alpha=0.4, color='#888', label='Before')
        ax_ch.fill_between(x_ch, hist_a_vals/hist_a_vals.max(), alpha=0.6, color=ch_color, label='After')
        ax_ch.set_title(f'CHANNEL {ch_name} DIST.', fontsize=7.5, color=DIM, pad=3)
        ax_ch.set_facecolor(BG)
        ax_ch.legend(fontsize=6)
        ax_ch.set_xticks([])
        for spine in ax_ch.spines.values():
            spine.set_edgecolor('#2a2a2a')
        ax_ch.tick_params(colors=DIM, labelsize=6)

    # Hue histograms
    ax_hue = fig.add_subplot(gs[3, 3])
    hue_b = r['results']['edge_color']['hue_hist_b']
    hue_a = r['results']['edge_color']['hue_hist_a']
    x_hue = np.arange(18) * 20
    ax_hue.step(x_hue, hue_b, color='#888', alpha=0.7, label='Before edges', where='mid')
    ax_hue.step(x_hue, hue_a, color=ACCENT, alpha=0.85, label='After edges', where='mid')
    ax_hue.set_title('EDGE HUE DISTRIBUTION', fontsize=7.5, color=DIM, pad=3)
    ax_hue.set_xlabel('Hue (°)', fontsize=6)
    ax_hue.set_facecolor(BG)
    ax_hue.legend(fontsize=6)
    for spine in ax_hue.spines.values():
        spine.set_edgecolor('#2a2a2a')
    ax_hue.tick_params(colors=DIM, labelsize=6)

    # LBP texture histograms
    def get_lbp_hist(img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.uint8)
        lbp = local_binary_pattern(gray, P=16, R=2, method='uniform')
        hist, _ = np.histogram(lbp, bins=18, range=(0,18))
        return hist.astype(float) / (hist.sum() + 1e-9)

    ax_lbp = fig.add_subplot(gs[3, 4])
    lbp_b = get_lbp_hist(r['img_b'])
    lbp_a = get_lbp_hist(r['img_a'])
    x_lbp = np.arange(18)
    ax_lbp.bar(x_lbp - 0.2, lbp_b, 0.4, color='#888', alpha=0.7, label='Before')
    ax_lbp.bar(x_lbp + 0.2, lbp_a, 0.4, color='#4a9eff', alpha=0.85, label='After')
    ax_lbp.set_title('LBP TEXTURE HISTOGRAM', fontsize=7.5, color=DIM, pad=3)
    ax_lbp.set_facecolor(BG)
    ax_lbp.legend(fontsize=6)
    for spine in ax_lbp.spines.values():
        spine.set_edgecolor('#2a2a2a')
    ax_lbp.tick_params(colors=DIM, labelsize=6)

    # Gradient energy comparison
    ax_ge = fig.add_subplot(gs[3, 5])
    ge_b_val = r['results']['gradient_energy']['before']
    ge_a_val = r['results']['gradient_energy']['after']
    ge_color = RED if ge_a_val > ge_b_val else GREEN
    ax_ge.bar(['Before', 'After'], [ge_b_val, ge_a_val],
              color=['#555', ge_color], alpha=0.9)
    ax_ge.set_title('GRADIENT ENERGY', fontsize=7.5, color=DIM, pad=3)
    ax_ge.set_facecolor(BG)
    for spine in ax_ge.spines.values():
        spine.set_edgecolor('#2a2a2a')
    ax_ge.tick_params(colors=DIM, labelsize=7)

    # ── ROW 4: FINDINGS TEXT ──────────────────────────────────
    ax_findings = fig.add_subplot(gs[4, :])
    ax_findings.axis('off')
    ax_findings.set_facecolor('#111111')

    findings_text = '  '.join(r['findings'][:5])
    ax_findings.text(0.01, 0.85, 'FINDINGS:', fontsize=7.5, color=ACCENT,
                     transform=ax_findings.transAxes, va='top', fontfamily='monospace', fontweight='bold')

    for fi, finding in enumerate(r['findings'][:6]):
        color = RED if finding.startswith('▲') or finding.startswith('⚠') else (GREEN if finding.startswith('▼') else DIM)
        ax_findings.text(0.01 + (fi % 3) * 0.33, 0.65 - (fi // 3) * 0.45,
                         finding[:80], fontsize=6.5, color=color,
                         transform=ax_findings.transAxes, va='top', fontfamily='monospace')

    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor=BG)
    plt.close(fig)
    print(f"\n  Report saved → {output_path}")


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='CONTINUUM — Damage Continuity Tracker',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python continuum.py wall_jan.jpg wall_mar.jpg --domain crack
  python continuum.py mole_before.jpg mole_after.jpg --domain skin --output report.png
  python continuum.py pipe_2023.jpg pipe_2024.jpg --domain corrosion

Domains: crack, skin, corrosion, rot, general
        """
    )
    parser.add_argument('before', help='Path to the earlier image')
    parser.add_argument('after', help='Path to the more recent image')
    parser.add_argument('--domain', default='general',
                        choices=list(DOMAINS.keys()),
                        help='Damage domain (affects factor weighting)')
    parser.add_argument('--output', default=None,
                        help='Output path for visual report PNG (default: continuum_report.png)')

    args = parser.parse_args()

    output_path = args.output or 'continuum_report.png'

    analysis = analyze(args.before, args.after, domain=args.domain)
    render_report(analysis, output_path)

    print(f"\n{'═'*60}")
    print(f"  Done. Deterioration index: {analysis['deterioration_index']:+d} ({analysis['verdict']})")
    print(f"  Confidence: {analysis['confidence']}")
    print(f"{'═'*60}\n")


if __name__ == '__main__':
    main()
