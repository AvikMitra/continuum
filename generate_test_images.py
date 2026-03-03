#!/usr/bin/env python3
"""
generate_test_images.py — Synthetic Test Image Generator for CONTINUUM
=======================================================================
Creates thousands of before/after image pairs with known ground-truth
verdicts across 4 domains and 3 verdict classes.

Default: 1200 pairs  (100 per domain × verdict combination)
         4 domains × 3 verdicts × 100 variants = 1200 total

Variation sources per pair:
  - Different base texture (seed)
  - Different damage intensity  (low / medium / high sweep)
  - Different damage color/pattern parameters
  - Different stable-shift magnitude and type
  - Different repair level for IMPROVING pairs

Usage:
    python generate_test_images.py                     # 1200 pairs
    python generate_test_images.py --count 3000        # 3000 pairs
    python generate_test_images.py --output my_dir
    python generate_test_images.py --count 500 --output small_test
"""

import argparse
import csv
import numpy as np
import cv2
from pathlib import Path
from collections import Counter

H, W = 384, 512   # Must match WORKING_SIZE in continuum.py


# ─────────────────────────────────────────────────────────────
# BASE TEXTURE GENERATORS
# All accept a seed so every call with the same seed is identical.
# ─────────────────────────────────────────────────────────────

def concrete_texture(seed):
    rng = np.random.default_rng(seed)
    brightness = rng.integers(130, 185)
    noise_std  = rng.integers(8, 25)
    base = np.full((H, W), brightness, dtype=np.int16)
    base += rng.integers(-noise_std, noise_std + 1, (H, W)).astype(np.int16)
    base = np.clip(base, 0, 255).astype(np.uint8)
    blur_k = int(rng.choice([5, 7, 9]))
    base = cv2.GaussianBlur(base, (blur_k, blur_k), rng.integers(1, 4))
    # Occasional subtle surface bands
    if rng.random() > 0.5:
        for _ in range(rng.integers(2, 6)):
            y = int(rng.integers(0, H))
            cv2.line(base, (0, y), (W, int(y + rng.integers(-8, 9))),
                     int(brightness - rng.integers(5, 20)), 1)
    return cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)


def metal_texture(seed):
    rng = np.random.default_rng(seed)
    b_base = rng.integers(95,  135)
    g_base = rng.integers(95,  135)
    r_base = rng.integers(105, 145)
    img = np.zeros((H, W, 3), dtype=np.uint8)
    for c, base_val in enumerate([b_base, g_base, r_base]):
        noise = rng.integers(-12, 13, (H, W)).astype(np.int16)
        ch = np.clip(base_val + noise, 0, 255).astype(np.uint8)
        img[:, :, c] = ch
    # Brushed-metal horizontal streaks
    if rng.random() > 0.4:
        for _ in range(rng.integers(3, 10)):
            y = int(rng.integers(0, H))
            shade = int(rng.integers(-15, 16))
            cv2.line(img, (0, y), (W, int(y + rng.integers(-3, 4))),
                     (int(max(0, b_base + shade)),
                      int(max(0, g_base + shade)),
                      int(max(0, r_base + shade))), 1)
    blur_k = int(rng.choice([3, 5]))
    return cv2.GaussianBlur(img, (blur_k, blur_k), 1)


def wood_texture(seed):
    rng = np.random.default_rng(seed)
    # Vary wood species: light pine, dark oak, mid mahogany
    species = rng.integers(0, 3)
    if species == 0:   b_c, g_c, r_c = (60, 110, 160)   # pine
    elif species == 1: b_c, g_c, r_c = (30,  65, 110)   # oak
    else:              b_c, g_c, r_c = (45,  85, 140)   # mahogany
    img = np.zeros((H, W, 3), dtype=np.uint8)
    noise = rng.integers(-15, 16, (H, W, 3)).astype(np.int16)
    img[:, :, 0] = np.clip(b_c + noise[:, :, 0], 0, 255)
    img[:, :, 1] = np.clip(g_c + noise[:, :, 1], 0, 255)
    img[:, :, 2] = np.clip(r_c + noise[:, :, 2], 0, 255)
    # Grain lines
    n_grain = rng.integers(6, 22)
    for _ in range(n_grain):
        y  = int(rng.integers(0, H))
        dy = int(rng.integers(-6, 7))
        v  = int(rng.integers(-30, 31))
        cv2.line(img, (0, y), (W, y + dy),
                 (max(0, min(255, b_c + v)),
                  max(0, min(255, g_c + v)),
                  max(0, min(255, r_c + v))),
                 int(rng.integers(1, 3)))
    return cv2.GaussianBlur(img, (3, 3), 1)


def generic_texture(seed):
    rng = np.random.default_rng(seed)
    style = rng.integers(0, 4)
    if style == 0:
        # Painted wall — muted solid color with texture
        col = rng.integers(80, 200, 3)
        base = np.tile(col, (H, W, 1)).astype(np.uint8)
        noise = rng.integers(-20, 21, (H, W, 3)).astype(np.int16)
        base = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    elif style == 1:
        # Gradient surface
        grad = np.linspace(80, 200, W, dtype=np.float32)
        base = np.stack([grad] * H, axis=0)
        base = np.stack([base] * 3, axis=2).astype(np.uint8)
    elif style == 2:
        # Tiled / repeated pattern
        tile = rng.integers(60, 200, (32, 32, 3), dtype=np.uint8)
        reps_h = H // 32 + 1
        reps_w = W // 32 + 1
        base = np.tile(tile, (reps_h, reps_w, 1))[:H, :W]
    else:
        # Random noise smoothed
        base = rng.integers(90, 200, (H, W, 3), dtype=np.uint8)
    return cv2.GaussianBlur(base, (5, 5), 2)


# ─────────────────────────────────────────────────────────────
# DAMAGE APPLICATORS
# Each returns a new image; inputs are not mutated.
# ─────────────────────────────────────────────────────────────

def add_cracks(img, intensity, seed):
    """Branching crack network. Intensity 0.5–5 controls density+depth."""
    result = img.copy()
    rng    = np.random.default_rng(seed)
    n_cracks = max(1, int(3 * intensity))
    crack_brightness = int(rng.integers(10, 30))  # vary crack darkness
    for _ in range(n_cracks):
        x, y   = rng.integers(50, W - 50), rng.integers(50, H - 50)
        n_segs = rng.integers(3, 10)
        for _ in range(n_segs):
            angle  = rng.uniform(0, 2 * np.pi)
            length = rng.integers(10, 50)
            x2 = int(np.clip(x + np.cos(angle) * length, 0, W - 1))
            y2 = int(np.clip(y + np.sin(angle) * length, 0, H - 1))
            thick  = int(rng.integers(1, max(2, int(intensity))))
            cv2.line(result, (x, y), (x2, y2),
                     (crack_brightness,) * 3, thick)
            x, y = x2, y2
    return result


def add_rust(img, intensity, seed, rust_variant=0):
    """
    rust_variant 0 = standard orange-brown
                 1 = dark heavy corrosion
                 2 = fresh bright orange rust
                 3 = black oxidation
    """
    result = img.astype(np.float32)
    rng    = np.random.default_rng(seed)
    n      = max(1, int(5 * intensity))
    rust_colors = {
        0: (30.0,  80.0, 160.0),   # standard rust BGR
        1: (15.0,  45.0,  90.0),   # dark heavy corrosion
        2: (50.0, 130.0, 210.0),   # fresh bright orange
        3: (10.0,  20.0,  30.0),   # black oxidation
    }
    rc = rust_colors[rust_variant % 4]
    for _ in range(n):
        cx, cy = rng.integers(25, W - 25), rng.integers(25, H - 25)
        rx = rng.integers(8, 50)
        ry = rng.integers(8, 40)
        angle  = rng.integers(0, 180)
        alpha  = rng.uniform(0.5, 0.9)
        mask   = np.zeros((H, W), dtype=np.float32)
        cv2.ellipse(mask, (cx, cy), (rx, ry), angle, 0, 360, 1.0, -1)
        blur_k = int(rng.choice([11, 15, 21]))
        mask   = cv2.GaussianBlur(mask, (blur_k, blur_k), blur_k // 3)
        for ch, val in zip([0, 1, 2], rc):
            result[:, :, ch] = (result[:, :, ch] * (1 - mask * alpha)
                                + val * (mask * alpha))
    return np.clip(result, 0, 255).astype(np.uint8)


def add_rot(img, intensity, seed):
    """Dark spreading fungal rot spots with varying size and darkness."""
    result = img.astype(np.float32)
    rng    = np.random.default_rng(seed)
    n      = max(1, int(6 * intensity))
    for _ in range(n):
        cx, cy = rng.integers(15, W - 15), rng.integers(15, H - 15)
        r      = rng.integers(6, 35)
        dark   = float(rng.integers(15, 75))
        alpha  = rng.uniform(0.4, 0.8)
        mask   = np.zeros((H, W), dtype=np.float32)
        cv2.circle(mask, (cx, cy), r, 1.0, -1)
        blur_k = int(rng.choice([9, 13, 17]))
        mask   = cv2.GaussianBlur(mask, (blur_k, blur_k), blur_k // 3)
        for ch in range(3):
            result[:, :, ch] = (result[:, :, ch] * (1 - mask * alpha)
                                + dark * (mask * alpha))
    return np.clip(result, 0, 255).astype(np.uint8)


def add_general_degradation(img, intensity, seed):
    """
    Generic degradation: mix of darkening, noise, blur, and color shift.
    Variety comes from seed-selected combination type.
    """
    rng    = np.random.default_rng(seed)
    result = img.astype(np.float32)
    combo  = rng.integers(0, 4)

    if combo == 0:
        # Uniform darkening
        factor = 1.0 - (0.1 + intensity * 0.12)
        result  = result * max(0.2, factor)
    elif combo == 1:
        # Noise injection
        std    = 15 + intensity * 12
        noise  = rng.normal(0, std, result.shape)
        result = result + noise
    elif combo == 2:
        # Progressive blur (loss of sharpness)
        k = max(3, int(3 + intensity * 4)) | 1   # ensure odd
        result = cv2.GaussianBlur(result.astype(np.uint8), (k, k), k // 2).astype(np.float32)
    else:
        # Color channel shift (simulates chemical staining / fading)
        ch = rng.integers(0, 3)
        shift = -(20 + intensity * 15)
        result[:, :, ch] = result[:, :, ch] + shift

    return np.clip(result, 0, 255).astype(np.uint8)


def make_stable(img, seed):
    """
    Tiny visually-imperceptible change: brightness micro-shift,
    minor contrast tweak, or slight per-channel noise — not all three.
    """
    rng   = np.random.default_rng(seed)
    style = rng.integers(0, 3)
    result = img.astype(np.float32)

    if style == 0:
        # Uniform brightness nudge ±5
        shift = rng.integers(-5, 6)
        result = result + shift
    elif style == 1:
        # Tiny contrast change (scale around mid-gray)
        factor = rng.uniform(0.97, 1.03)
        result = (result - 128) * factor + 128
    else:
        # Per-channel micro-noise
        noise = rng.normal(0, 2.5, result.shape)
        result = result + noise

    return np.clip(result, 0, 255).astype(np.uint8)


def apply_repair(damaged_img, clean_img, repair_level):
    """
    Blend from damaged to clean image.
    repair_level 0.0 = fully damaged, 1.0 = fully repaired.
    Values 0.4–1.0 give the IMPROVING signal.
    """
    alpha  = float(np.clip(repair_level, 0.0, 1.0))
    result = cv2.addWeighted(damaged_img, 1.0 - alpha, clean_img, alpha, 0)
    return result


# ─────────────────────────────────────────────────────────────
# PER-(DOMAIN, VERDICT) PAIR GENERATORS
# Each returns (before_img, after_img) as BGR uint8 arrays.
# ─────────────────────────────────────────────────────────────

def _crack_pair(verdict, i, base_seed):
    rng = np.random.default_rng(base_seed + i * 7)
    tex_seed = int(rng.integers(0, 10_000))
    dmg_seed = int(rng.integers(0, 10_000))

    before = concrete_texture(tex_seed)

    if verdict == 'DETERIORATING':
        intensity = 0.5 + (i % 20) * 0.22   # sweep 0.5 → 4.7 over 20 steps, repeated
        after = add_cracks(before, intensity, dmg_seed)

    elif verdict == 'STABLE':
        after = make_stable(before, dmg_seed)

    else:  # IMPROVING
        # Before = cracked, after = progressively repaired
        dmg_intensity = 1.5 + (i % 15) * 0.2
        damaged = add_cracks(before, dmg_intensity, dmg_seed)
        repair  = 0.4 + (i % 10) * 0.06   # repair level 0.4 → 1.0
        after   = apply_repair(damaged, before, repair)
        before  = damaged

    return before, after


def _corrosion_pair(verdict, i, base_seed):
    rng = np.random.default_rng(base_seed + i * 11)
    tex_seed  = int(rng.integers(0, 10_000))
    dmg_seed  = int(rng.integers(0, 10_000))
    rust_var  = i % 4   # cycle through 4 rust colour variants

    before = metal_texture(tex_seed)

    if verdict == 'DETERIORATING':
        intensity = 0.5 + (i % 20) * 0.22
        after = add_rust(before, intensity, dmg_seed, rust_variant=rust_var)

    elif verdict == 'STABLE':
        after = make_stable(before, dmg_seed)

    else:  # IMPROVING
        dmg_intensity = 1.5 + (i % 15) * 0.2
        damaged = add_rust(before, dmg_intensity, dmg_seed, rust_variant=rust_var)
        repair  = 0.4 + (i % 10) * 0.06
        after   = apply_repair(damaged, before, repair)
        before  = damaged

    return before, after


def _rot_pair(verdict, i, base_seed):
    rng = np.random.default_rng(base_seed + i * 13)
    tex_seed = int(rng.integers(0, 10_000))
    dmg_seed = int(rng.integers(0, 10_000))

    before = wood_texture(tex_seed)

    if verdict == 'DETERIORATING':
        intensity = 0.5 + (i % 20) * 0.22
        after = add_rot(before, intensity, dmg_seed)

    elif verdict == 'STABLE':
        after = make_stable(before, dmg_seed)

    else:  # IMPROVING
        dmg_intensity = 1.5 + (i % 15) * 0.2
        damaged = add_rot(before, dmg_intensity, dmg_seed)
        repair  = 0.4 + (i % 10) * 0.06
        after   = apply_repair(damaged, before, repair)
        before  = damaged

    return before, after


def _general_pair(verdict, i, base_seed):
    rng = np.random.default_rng(base_seed + i * 17)
    tex_seed = int(rng.integers(0, 10_000))
    dmg_seed = int(rng.integers(0, 10_000))

    before = generic_texture(tex_seed)

    if verdict == 'DETERIORATING':
        intensity = 0.5 + (i % 20) * 0.22
        after = add_general_degradation(before, intensity, dmg_seed)

    elif verdict == 'STABLE':
        after = make_stable(before, dmg_seed)

    else:  # IMPROVING
        dmg_intensity = 1.5 + (i % 15) * 0.2
        damaged = add_general_degradation(before, dmg_intensity, dmg_seed)
        repair  = 0.4 + (i % 10) * 0.06
        after   = apply_repair(damaged, before, repair)
        before  = damaged

    return before, after


_PAIR_FN = {
    'crack':     _crack_pair,
    'corrosion': _corrosion_pair,
    'rot':       _rot_pair,
    'general':   _general_pair,
}

# Base seeds per domain — well-separated so no cross-domain collision
_BASE_SEEDS = {
    'crack':     100_000,
    'corrosion': 200_000,
    'rot':       300_000,
    'general':   400_000,
}


# ─────────────────────────────────────────────────────────────
# MAIN GENERATOR
# ─────────────────────────────────────────────────────────────

DOMAINS  = ['crack', 'corrosion', 'rot', 'general']
VERDICTS = ['DETERIORATING', 'STABLE', 'IMPROVING']


def generate_all(output_dir='test_images', total=1200):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Distribute total pairs evenly across 12 (domain, verdict) combos
    n_combos    = len(DOMAINS) * len(VERDICTS)   # 12
    per_combo   = total // n_combos
    remainder   = total % n_combos
    # First `remainder` combos get one extra pair
    combo_sizes = {}
    for idx, (d, v) in enumerate(
            [(d, v) for d in DOMAINS for v in VERDICTS]):
        combo_sizes[(d, v)] = per_combo + (1 if idx < remainder else 0)

    cases = []   # list of (before_path, after_path, domain, verdict)
    global_idx = 0

    print(f"\n  Generating {total} pairs into '{out}/' …")
    print(f"  ({per_combo}–{per_combo + (1 if remainder else 0)} pairs per domain×verdict combination)\n")

    for domain in DOMAINS:
        for verdict in VERDICTS:
            n       = combo_sizes[(domain, verdict)]
            fn      = _PAIR_FN[domain]
            base_s  = _BASE_SEEDS[domain] + VERDICTS.index(verdict) * 1000

            for i in range(n):
                before_img, after_img = fn(verdict, i, base_s)

                b_name = f"{domain}_{verdict[:3].lower()}_{global_idx:05d}_before.jpg"
                a_name = f"{domain}_{verdict[:3].lower()}_{global_idx:05d}_after.jpg"

                b_path = str(out / b_name)
                a_path = str(out / a_name)
                cv2.imwrite(b_path, before_img)
                cv2.imwrite(a_path, after_img)

                cases.append((b_path, a_path, domain, verdict))
                global_idx += 1

            # Progress bar per combo
            bar = '█' * 20
            print(f"  {domain:<12} {verdict:<16} {n:>4} pairs  {bar}  done")

    # ── Write CSV ──────────────────────────────────────────────
    csv_path = out / 'test_cases.csv'
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['before', 'after', 'domain', 'ground_truth'])
        for row in cases:
            writer.writerow(row)

    # ── Summary ────────────────────────────────────────────────
    print(f"\n{'═'*62}")
    print(f"  Total pairs generated : {len(cases)}")
    print(f"  Output directory      : {out.resolve()}")
    print(f"  CSV file              : {csv_path}")
    print(f"{'═'*62}")
    print(f"\n  {'DOMAIN':<14} {'VERDICT':<16} {'COUNT':>6}")
    print(f"  {'─'*38}")
    dist = Counter((d, v) for _, _, d, v in cases)
    for domain in DOMAINS:
        for verdict in VERDICTS:
            print(f"  {domain:<14} {verdict:<16} {dist[(domain, verdict)]:>6}")
    print(f"  {'─'*38}")
    print(f"  {'TOTAL':<30} {len(cases):>6}")

    return str(csv_path)


# ─────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Generate synthetic test image pairs for CONTINUUM evaluation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python generate_test_images.py                       # 1200 pairs
  python generate_test_images.py --count 3000          # 3000 pairs
  python generate_test_images.py --count 500 --output small_test
        """
    )
    parser.add_argument('--output', default='test_images',
                        help='Output directory for images and CSV (default: test_images)')
    parser.add_argument('--count', type=int, default=1200,
                        help='Total number of pairs to generate (default: 1200, min: 12)')
    args = parser.parse_args()

    if args.count < 12:
        print("--count must be at least 12 (one per domain×verdict combo). Setting to 12.")
        args.count = 12

    generate_all(args.output, args.count)
