"""
Process personal handwriting data from the HTML5 canvas capture tool.
Converts the JSON export into:
1. Stroke-3 format for the stroke DiT
2. Rendered 32x32 images for the image DiT
"""
import json
import numpy as np
import os
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw


def load_canvas_json(json_path):
    with open(json_path) as f:
        samples = json.load(f)
    print(f'Loaded {len(samples)} samples from {json_path}')

    labels = {}
    for s in samples:
        lbl = s['label']
        labels[lbl] = labels.get(lbl, 0) + 1
    print(f'Labels: {len(labels)} unique')
    for lbl in sorted(labels.keys()):
        print(f'  {lbl}: {labels[lbl]} samples')

    return samples


def render_strokes_to_image(raw_strokes, img_size=32, padding=2):
    if not raw_strokes or len(raw_strokes) == 0:
        return np.zeros((img_size, img_size), dtype=np.uint8)

    all_x = [p['x'] for s in raw_strokes for p in s]
    all_y = [p['y'] for s in raw_strokes for p in s]

    if len(all_x) == 0:
        return np.zeros((img_size, img_size), dtype=np.uint8)

    min_x, max_x = min(all_x), max(all_x)
    min_y, max_y = min(all_y), max(all_y)
    w = max_x - min_x or 1
    h = max_y - min_y or 1

    render_size = img_size * 4
    usable = render_size - 2 * padding * 4
    scale = usable / max(w, h)
    off_x = (render_size - w * scale) / 2
    off_y = (render_size - h * scale) / 2

    img = Image.new('L', (render_size, render_size), 0)
    draw = ImageDraw.Draw(img)

    for stroke in raw_strokes:
        if len(stroke) < 2:
            continue
        coords = []
        for p in stroke:
            px = (p['x'] - min_x) * scale + off_x
            py = (p['y'] - min_y) * scale + off_y
            coords.append((px, py))
        draw.line(coords, fill=255, width=max(3, int(scale * 2)), joint='curve')

    img = img.resize((img_size, img_size), Image.LANCZOS)
    return np.array(img, dtype=np.uint8)


def process_personal_data(json_path, output_dir, img_size=32):
    os.makedirs(output_dir, exist_ok=True)
    samples = load_canvas_json(json_path)

    all_stroke3 = []
    all_images = []
    all_labels = []

    for s in samples:
        label = s['label']
        stroke3 = np.array(s['stroke3'], dtype=np.float32) if s.get('stroke3') else None
        raw = s.get('rawStrokes', [])

        if stroke3 is None or len(stroke3) < 3:
            print(f'  Skipping {label}: too few points')
            continue

        img = render_strokes_to_image(raw, img_size=img_size)

        all_stroke3.append(stroke3)
        all_images.append(img)
        all_labels.append(label)

    # save images
    images_array = np.array(all_images, dtype=np.uint8)
    labels_array = np.array(all_labels)
    np.savez(os.path.join(output_dir, 'personal_images.npz'),
             images=images_array, labels=labels_array)

    # save strokes as individual arrays in a dict
    stroke_dict = {'labels': labels_array}
    for i, s3 in enumerate(all_stroke3):
        stroke_dict[f'stroke_{i}'] = s3
    stroke_dict['num_samples'] = np.array(len(all_stroke3))
    np.savez(os.path.join(output_dir, 'personal_strokes.npz'), **stroke_dict)

    print(f'\nProcessed {len(all_labels)} samples:')
    print(f'  Strokes: {output_dir}/personal_strokes.npz')
    print(f'  Images:  {output_dir}/personal_images.npz ({img_size}x{img_size})')

    # preview grid
    unique_labels = sorted(set(all_labels))
    cols = min(12, len(unique_labels))
    rows = 2
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.2, rows * 1.2))
    for i, lbl in enumerate(unique_labels[:cols]):
        indices = [j for j, l in enumerate(all_labels) if l == lbl]
        for r in range(rows):
            ax = axes[r, i] if rows > 1 else axes[i]
            if r < len(indices):
                ax.imshow(all_images[indices[r]], cmap='gray')
                if r == 0:
                    ax.set_title(lbl, fontsize=8)
            ax.axis('off')
    plt.suptitle(f'{len(all_labels)} samples, {len(unique_labels)} labels', fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'personal_preview.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Preview: {output_dir}/personal_preview.png')


if __name__ == '__main__':
    json_path = sys.argv[1] if len(sys.argv) > 1 else 'personal_data/handwriting_strokes.json'
    output_dir = sys.argv[2] if len(sys.argv) > 2 else 'personal_data'
    img_size = int(sys.argv[3]) if len(sys.argv) > 3 else 32
    process_personal_data(json_path, output_dir, img_size=img_size)
