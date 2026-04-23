"""
Convert NIST SD19 by_class.zip to npz without extracting.
Reads PNGs directly from zip using zipfile module with multiprocessing.
Saves 128x128 grayscale only. Separates train/test by HSF set.
Per NIST docs: hsf_0, hsf_1, hsf_2, hsf_3 = train; hsf_4 = test.
"""
import zipfile
import numpy as np
from PIL import Image
import io
import time
import os
from multiprocessing import Pool, cpu_count


def hex_to_emnist_label(hex_str):
    try:
        ascii_code = int(hex_str, 16)
    except ValueError:
        return -1, ''
    char = chr(ascii_code)
    if char.isdigit():
        return int(char), char
    elif char.isupper():
        return ord(char) - ord('A') + 10, char
    elif char.islower():
        return ord(char) - ord('a') + 36, char
    return -1, ''


def get_hsf_set(png_path):
    """Extract HSF set number from path like by_class/XX/hsf_N/file.png"""
    parts = png_path.split('/')
    for p in parts:
        if p.startswith('hsf_'):
            try:
                # handle hsf_0, hsf_1.mit, etc
                num = int(p.split('_')[1].split('.')[0])
                return num
            except (ValueError, IndexError):
                pass
    return -1


def process_chunk(args):
    zip_path, png_paths = args
    z = zipfile.ZipFile(zip_path, 'r')
    train_imgs, train_lbls = [], []
    test_imgs, test_lbls = [], []
    
    for png_path in png_paths:
        parts = png_path.split('/')
        if len(parts) < 3:
            continue
        emnist_idx, char = hex_to_emnist_label(parts[1])
        if emnist_idx < 0:
            continue
        
        hsf = get_hsf_set(png_path)
        
        data = z.read(png_path)
        img = Image.open(io.BytesIO(data)).convert('L')
        img_arr = np.array(img, dtype=np.uint8)
        
        if hsf == 4:
            test_imgs.append(img_arr)
            test_lbls.append(emnist_idx)
        else:
            train_imgs.append(img_arr)
            train_lbls.append(emnist_idx)
    
    z.close()
    return train_imgs, train_lbls, test_imgs, test_lbls


if __name__ == '__main__':
    start = time.time()
    zip_path = os.path.expanduser('~/CS156/by_class.zip')
    out_dir = os.path.expanduser('~/CS156/nist_sd19_data')
    os.makedirs(out_dir, exist_ok=True)

    z = zipfile.ZipFile(zip_path, 'r')
    pngs = [n for n in z.namelist() if n.endswith('.png')]
    z.close()
    print(f'Found {len(pngs)} PNGs')
    
    # check HSF distribution
    hsf_counts = {}
    for p in pngs[:1000]:
        h = get_hsf_set(p)
        hsf_counts[h] = hsf_counts.get(h, 0) + 1
    print(f'HSF sample (first 1000): {hsf_counts}')

    n_workers = min(32, cpu_count())
    chunk_size = len(pngs) // n_workers
    chunks = [(zip_path, pngs[i*chunk_size : (i+1)*chunk_size if i < n_workers-1 else len(pngs)]) 
              for i in range(n_workers)]

    print(f'Processing with {n_workers} workers...')
    with Pool(n_workers) as pool:
        results = pool.map(process_chunk, chunks)

    train_images, train_labels = [], []
    test_images, test_labels = [], []
    for tr_i, tr_l, te_i, te_l in results:
        train_images.extend(tr_i)
        train_labels.extend(tr_l)
        test_images.extend(te_i)
        test_labels.extend(te_l)

    train_images = np.array(train_images, dtype=np.uint8)
    train_labels = np.array(train_labels, dtype=np.int32)
    test_images = np.array(test_images, dtype=np.uint8)
    test_labels = np.array(test_labels, dtype=np.int32)

    print(f'Train: {train_images.shape}, Test: {test_images.shape}')
    
    np.savez_compressed(os.path.join(out_dir, 'sd19_128_train.npz'), 
                       images=train_images, labels=train_labels)
    np.savez_compressed(os.path.join(out_dir, 'sd19_128_test.npz'),
                       images=test_images, labels=test_labels)
    
    unique_tr, counts_tr = np.unique(train_labels, return_counts=True)
    unique_te, counts_te = np.unique(test_labels, return_counts=True)
    print(f'Train: {len(unique_tr)} classes, per-class min={counts_tr.min()} max={counts_tr.max()} mean={counts_tr.mean():.0f}')
    print(f'Test: {len(unique_te)} classes, per-class min={counts_te.min()} max={counts_te.max()} mean={counts_te.mean():.0f}')
    print(f'Total time: {time.time()-start:.0f}s')
