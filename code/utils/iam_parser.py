"""
IAM-OnDB stroke data parser.
Parses XML stroke files into (x, y, t, pen_state) sequences.
Maps each sample to its writer ID for style conditioning.
"""
import os
import xml.etree.ElementTree as ET
import numpy as np
from collections import defaultdict


def parse_stroke_xml(xml_path):
    """Parse a single IAM-OnDB stroke XML file.
    Returns list of strokes, each stroke is array of (x, y, t) points."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    stroke_set = root.find('StrokeSet')
    if stroke_set is None:
        return None

    strokes = []
    for stroke_elem in stroke_set.findall('Stroke'):
        points = []
        for point in stroke_elem.findall('Point'):
            x = float(point.get('x'))
            y = float(point.get('y'))
            t = float(point.get('time'))
            points.append([x, y, t])
        if len(points) > 1:
            strokes.append(np.array(points, dtype=np.float32))

    return strokes if len(strokes) > 0 else None


def strokes_to_stroke3(strokes):
    """Convert list of strokes to stroke-3 format (dx, dy, pen_state).
    pen_state: 0 = drawing, 1 = pen lifted (between strokes)."""
    points = []
    for s_idx, stroke in enumerate(strokes):
        for i in range(len(stroke)):
            if i == 0 and s_idx == 0:
                continue
            if i == 0:
                prev = strokes[s_idx - 1][-1]
                pen_up = 1
            else:
                prev = stroke[i - 1]
                pen_up = 0
            dx = stroke[i][0] - prev[0]
            dy = stroke[i][1] - prev[1]
            points.append([dx, dy, pen_up])

    return np.array(points, dtype=np.float32) if points else None


def strokes_to_absolute(strokes):
    """Convert strokes to absolute format with pen state.
    Returns array of (x, y, t, pen_state) per point."""
    points = []
    for s_idx, stroke in enumerate(strokes):
        for i in range(len(stroke)):
            pen_up = 1 if (i == 0 and s_idx > 0) else 0
            points.append([stroke[i][0], stroke[i][1], stroke[i][2], pen_up])

    return np.array(points, dtype=np.float32) if points else None


def parse_writer_map(data_dir):
    """Parse forms.txt to map form IDs to writer IDs.
    Falls back to XML parsing if forms.txt not found."""
    writer_map = {}

    # try forms.txt first (most complete)
    forms_path = os.path.join(data_dir, 'forms.txt')
    if os.path.exists(forms_path):
        with open(forms_path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                parts = line.split()
                if len(parts) >= 2:
                    form_id_raw = parts[0]
                    writer_id = parts[1]
                    # map with and without suffixes (u, x, z, w, etc.)
                    writer_map[form_id_raw] = writer_id
                    # also map the base form ID (strip trailing letter)
                    import re
                    base = re.sub(r'[a-z]$', '', form_id_raw)
                    if base != form_id_raw:
                        writer_map[base] = writer_id
        return writer_map

    # fallback: parse original XML files
    original_dir = os.path.join(data_dir, 'original')
    if not os.path.exists(original_dir):
        return writer_map

    for subdir in os.listdir(original_dir):
        subdir_path = os.path.join(original_dir, subdir)
        if not os.path.isdir(subdir_path):
            continue
        for form_dir in os.listdir(subdir_path):
            form_path = os.path.join(subdir_path, form_dir)
            if not os.path.isdir(form_path):
                continue
            for xml_file in os.listdir(form_path):
                if not xml_file.endswith('.xml'):
                    continue
                try:
                    tree = ET.parse(os.path.join(form_path, xml_file))
                    root = tree.getroot()
                    general = root.find('General')
                    if general is not None:
                        form_elem = general.find('Form')
                        if form_elem is not None:
                            form_id_raw = form_elem.get('id', '')
                            writer_id = form_elem.get('writerID', '')
                            form_id = form_id_raw.rstrip('z')
                            if form_id and writer_id:
                                writer_map[form_id] = writer_id
                                writer_map[form_id_raw] = writer_id
                except ET.ParseError:
                    continue
    return writer_map


def parse_ascii_transcriptions(ascii_dir):
    """Parse ASCII transcription files. Keys by line_id matching lineStrokes filenames."""
    transcriptions = {}
    for subdir in os.listdir(ascii_dir):
        subdir_path = os.path.join(ascii_dir, subdir)
        if not os.path.isdir(subdir_path):
            continue
        for form_dir in os.listdir(subdir_path):
            form_path = os.path.join(subdir_path, form_dir)
            if not os.path.isdir(form_path):
                continue
            for txt_file in os.listdir(form_path):
                if not txt_file.endswith('.txt'):
                    continue
                fpath = os.path.join(form_path, txt_file)
                try:
                    form_id = txt_file.replace('.txt', '')
                    with open(fpath, 'r', errors='replace') as fh:
                        in_content = False
                        line_num = 0
                        for file_line in fh:
                            file_line = file_line.strip()
                            if file_line == 'CSR:':
                                in_content = True
                                continue
                            if in_content and file_line:
                                line_num += 1
                                line_id = '%s-%02d' % (form_id, line_num)
                                transcriptions[line_id] = file_line
                except Exception:
                    continue
    return transcriptions


def load_split(split_file):
    """Load train/test split file."""
    with open(split_file) as f:
        return [line.strip() for line in f if line.strip()]


def load_iam_ondb(data_dir, max_seq_len=700):
    """Load the full IAM-OnDB dataset with writer IDs.

    Returns:
        samples: list of dicts with keys:
            'stroke3': np.array of (dx, dy, pen_state)
            'absolute': np.array of (x, y, t, pen_state)
            'writer_id': str
            'form_id': str
            'line_id': str
            'text': str (if available)
            'num_points': int
    """
    strokes_dir = os.path.join(data_dir, 'lineStrokes')
    original_dir = os.path.join(data_dir, 'original')
    ascii_dir = os.path.join(data_dir, 'ascii')

    print('Parsing writer map...')
    writer_map = parse_writer_map(data_dir)
    print(f'  Found {len(writer_map)} form->writer mappings')

    print('Parsing transcriptions...')
    transcriptions = parse_ascii_transcriptions(ascii_dir)
    print(f'  Found transcriptions for {len(transcriptions)} forms')

    print('Parsing stroke files...')
    samples = []
    skipped = 0

    for subdir in sorted(os.listdir(strokes_dir)):
        subdir_path = os.path.join(strokes_dir, subdir)
        if not os.path.isdir(subdir_path):
            continue
        for form_dir in sorted(os.listdir(subdir_path)):
            form_path = os.path.join(subdir_path, form_dir)
            if not os.path.isdir(form_path):
                continue
            for xml_file in sorted(os.listdir(form_path)):
                if not xml_file.endswith('.xml'):
                    continue

                xml_path = os.path.join(form_path, xml_file)
                strokes = parse_stroke_xml(xml_path)
                if strokes is None:
                    skipped += 1
                    continue

                stroke3 = strokes_to_stroke3(strokes)
                absolute = strokes_to_absolute(strokes)
                if stroke3 is None or len(stroke3) < 5:
                    skipped += 1
                    continue

                if len(stroke3) > max_seq_len:
                    skipped += 1
                    continue

                line_id = xml_file.replace('.xml', '')
                form_id = form_dir

                # extract writer ID from form ID
                writer_id = writer_map.get(form_id, 'unknown')

                # extract text - direct lookup by line_id
                text = transcriptions.get(line_id, '')

                samples.append({
                    'stroke3': stroke3,
                    'absolute': absolute,
                    'writer_id': writer_id,
                    'form_id': form_id,
                    'line_id': line_id,
                    'text': text,
                    'num_points': len(stroke3),
                })

    print(f'  Parsed {len(samples)} samples, skipped {skipped}')

    # writer stats
    writers = defaultdict(int)
    for s in samples:
        writers[s['writer_id']] += 1
    print(f'  {len(writers)} unique writers')
    counts = sorted(writers.values(), reverse=True)
    print(f'  Samples per writer: min={counts[-1]}, max={counts[0]}, median={counts[len(counts)//2]}')

    return samples


if __name__ == '__main__':
    import sys
    data_dir = sys.argv[1] if len(sys.argv) > 1 else 'iam_ondb'
    samples = load_iam_ondb(data_dir)

    print(f'\nDataset summary:')
    print(f'  Total samples: {len(samples)}')
    lengths = [s['num_points'] for s in samples]
    print(f'  Sequence lengths: min={min(lengths)}, max={max(lengths)}, mean={np.mean(lengths):.0f}')
    print(f'  With text: {sum(1 for s in samples if s["text"])}')
    print(f'  Sample: {samples[0]["line_id"]} by writer {samples[0]["writer_id"]}: "{samples[0]["text"]}"')
