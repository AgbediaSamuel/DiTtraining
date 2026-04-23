"""
Data augmentation for stroke sequences and character images.
All stroke transforms are citation-backed:
  - Random scale per axis: Ha & Eck 2017 (SketchRNN)
  - Random rotation: Ciresan et al. 2012
  - Point dropout: Ha & Eck 2017 (SketchRNN)
  - Gaussian jitter: standard practice
  - Temporal resampling: standard practice
Three intensity profiles: CHAR (aggressive), WORD (moderate), SENTENCE (conservative).
"""
import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter


# augmentation configs per data type
CHAR_CONFIG = {
    'scale_range': (0.80, 1.20),
    'rotation_deg': 15,
    'dropout_prob': 0.10,
    'jitter_scale': 0.03,
    'resample_range': (0.85, 1.15),
    'transform_prob': 0.7,
}

WORD_CONFIG = {
    'scale_range': (0.90, 1.10),
    'rotation_deg': 8,
    'dropout_prob': 0.08,
    'jitter_scale': 0.02,
    'resample_range': (0.90, 1.10),
    'transform_prob': 0.5,
}

SENTENCE_CONFIG = {
    'scale_range': (0.95, 1.05),
    'rotation_deg': 3,
    'dropout_prob': 0.05,
    'jitter_scale': 0.01,
    'resample_range': (0.95, 1.05),
    'transform_prob': 0.3,
}


def random_scale(stroke3, cfg, rng):
    """Random independent scaling per axis (Ha & Eck 2017)."""
    lo, hi = cfg['scale_range']
    sx = rng.uniform(lo, hi)
    sy = rng.uniform(lo, hi)
    s = stroke3.copy()
    s[:, 0] *= sx
    s[:, 1] *= sy
    return s


def random_rotation(stroke3, cfg, rng):
    """Random 2D rotation on (dx, dy) offsets (Ciresan et al. 2012)."""
    max_deg = cfg['rotation_deg']
    angle = rng.uniform(-max_deg, max_deg) * np.pi / 180
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    s = stroke3.copy()
    dx, dy = s[:, 0].copy(), s[:, 1].copy()
    s[:, 0] = cos_a * dx - sin_a * dy
    s[:, 1] = sin_a * dx + cos_a * dy
    return s


def point_dropout(stroke3, cfg, rng):
    """Drop random points, redistributing offsets (Ha & Eck 2017).
    Never drops pen-up transitions to preserve stroke boundaries."""
    p = cfg['dropout_prob']
    s = stroke3.copy()
    n = len(s)
    if n < 5:
        return s
    
    keep = np.ones(n, dtype=bool)
    for i in range(1, n - 1):
        if s[i, 2] == 0 and rng.random() < p:
            keep[i] = False
            # redistribute offset to next kept point
            j = i + 1
            while j < n and not keep[j]:
                j += 1
            if j < n:
                s[j, 0] += s[i, 0]
                s[j, 1] += s[i, 1]
    
    return s[keep]


def gaussian_jitter(stroke3, cfg, rng):
    """Add Gaussian noise to coordinate offsets."""
    s = stroke3.copy()
    coords = s[:, :2]
    std = np.std(coords, axis=0)
    std = np.maximum(std, 1e-4)
    sigma = cfg['jitter_scale'] * std
    s[:, :2] += rng.normal(0, sigma, coords.shape)
    return s


def temporal_resample(stroke3, cfg, rng):
    """Resample stroke to different point density.
    Converts to absolute coords, interpolates, converts back."""
    lo, hi = cfg['resample_range']
    factor = rng.uniform(lo, hi)
    
    n = len(stroke3)
    if n < 5:
        return stroke3
    
    # convert to absolute
    abs_x = np.cumsum(stroke3[:, 0])
    abs_y = np.cumsum(stroke3[:, 1])
    pen = stroke3[:, 2]
    
    # new number of points
    new_n = max(3, int(n * factor))
    
    # interpolate
    old_t = np.linspace(0, 1, n)
    new_t = np.linspace(0, 1, new_n)
    new_x = np.interp(new_t, old_t, abs_x)
    new_y = np.interp(new_t, old_t, abs_y)
    new_pen = np.interp(new_t, old_t, pen)
    new_pen = (new_pen > 0.5).astype(np.float32)
    
    # convert back to deltas
    dx = np.diff(new_x, prepend=0)
    dy = np.diff(new_y, prepend=0)
    # first point gets the original first offset
    dx[0] = stroke3[0, 0] * factor
    dy[0] = stroke3[0, 1] * factor
    
    result = np.column_stack([dx, dy, new_pen]).astype(np.float32)
    return result


TRANSFORMS = [random_scale, random_rotation, point_dropout, gaussian_jitter, temporal_resample]


def augment_stroke3(stroke3, cfg=None, rng=None):
    """Apply random augmentations to a stroke-3 sequence.
    Each transform is applied independently with cfg['transform_prob']."""
    if cfg is None:
        cfg = WORD_CONFIG
    if rng is None:
        rng = np.random.default_rng()
    
    s = stroke3.copy()
    p = cfg['transform_prob']
    
    for transform in TRANSFORMS:
        if rng.random() < p:
            s = transform(s, cfg, rng)
    
    return s.astype(np.float32)


def augment_strokes_batch(samples, multiplier=10, cfg=None, seed=42):
    """Pre-augment a list of stroke sample dicts.
    Returns original + (multiplier-1) augmented copies."""
    if cfg is None:
        cfg = WORD_CONFIG
    rng = np.random.default_rng(seed)
    augmented = list(samples)
    
    for s in samples:
        for _ in range(multiplier - 1):
            new_sample = dict(s)
            new_sample['stroke3'] = augment_stroke3(s['stroke3'], cfg, rng)
            if 'absolute' in s and s['absolute'] is not None:
                # recompute absolute from augmented stroke3
                aug_s3 = new_sample['stroke3']
                abs_x = np.cumsum(aug_s3[:, 0])
                abs_y = np.cumsum(aug_s3[:, 1])
                t = np.arange(len(aug_s3), dtype=np.float32)
                pen = aug_s3[:, 2]
                new_sample['absolute'] = np.column_stack([abs_x, abs_y, t, pen]).astype(np.float32)
            new_sample['num_points'] = len(new_sample['stroke3'])
            augmented.append(new_sample)
    
    return augmented


def classify_label(label):
    """Classify a label as 'char', 'word', or 'sentence'."""
    if len(label) == 1:
        return 'char'
    elif ' ' not in label:
        return 'word'
    else:
        return 'sentence'


def get_config_for_label(label):
    """Return the appropriate augmentation config for a label."""
    label_type = classify_label(label)
    if label_type == 'char':
        return CHAR_CONFIG
    elif label_type == 'word':
        return WORD_CONFIG
    else:
        return SENTENCE_CONFIG


# image augmentation (for rendered character images)
def elastic_distortion(image, sigma=7, alpha=30, rng=None):
    """Elastic deformation (Simard et al. 2003).
    Parameters match Assignment 2: sigma=7, alpha=30."""
    if rng is None:
        rng = np.random.default_rng()
    shape = image.shape
    dx = gaussian_filter(rng.standard_normal(shape) * alpha, sigma)
    dy = gaussian_filter(rng.standard_normal(shape) * alpha, sigma)
    y, x = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing='ij')
    indices = [np.clip(y + dy, 0, shape[0]-1), np.clip(x + dx, 0, shape[1]-1)]
    return map_coordinates(image, indices, order=1, mode='reflect').astype(np.float32)


def augment_char_image(image, rng=None):
    """Augment a character image with elastic distortion + rotation.
    Matches A2 parameters (Simard et al. 2003)."""
    if rng is None:
        rng = np.random.default_rng()
    import cv2
    
    img = image.astype(np.float32)
    
    # elastic distortion
    img = elastic_distortion(img, sigma=7, alpha=30, rng=rng)
    
    # random rotation ±5 degrees
    angle = rng.uniform(-5, 5)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
    img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    
    return np.clip(img, 0, 255).astype(np.uint8)
