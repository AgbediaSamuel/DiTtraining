"""
Pre-augment IAM-OnDB and personal stroke data.
Saves augmented datasets as npz files for encoding through InkVAE.
"""
import numpy as np
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from augment import (augment_stroke3, augment_strokes_batch,
                     CHAR_CONFIG, WORD_CONFIG, SENTENCE_CONFIG,
                     classify_label, get_config_for_label)
from iam_parser import load_iam_ondb


def save_augmented(samples, path):
    stroke3_list = [s['stroke3'] for s in samples]
    writer_ids = [s.get('writer_id', 'unknown') for s in samples]
    texts = [s.get('text', '') for s in samples]
    lengths = [len(s['stroke3']) for s in samples]
    np.savez_compressed(path,
                        stroke3=np.array(stroke3_list, dtype=object),
                        writer_ids=np.array(writer_ids),
                        texts=np.array(texts),
                        lengths=np.array(lengths))
    print(f'  Saved {len(samples)} samples to {path}')


if __name__ == '__main__':
    start = time.time()
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, '..', 'iam_ondb')
    personal_dir = os.path.join(base_dir, '..', 'personal_data')
    out_dir = os.path.join(base_dir, '..', 'augmented_data')
    os.makedirs(out_dir, exist_ok=True)

    # IAM-OnDB
    print('Loading IAM-OnDB...')
    iam_samples = load_iam_ondb(data_dir, max_seq_len=2000)
    print(f'Loaded {len(iam_samples)} IAM samples')

    for mult, label in [(10, '10x'), (20, '20x')]:
        print(f'\nAugmenting IAM {label} with WORD_CONFIG...')
        aug = augment_strokes_batch(iam_samples, multiplier=mult, cfg=WORD_CONFIG, seed=42)
        save_augmented(aug, os.path.join(out_dir, f'iam_aug_{label}.npz'))

    # personal data
    print('\nLoading personal data...')
    personal_path = os.path.join(personal_dir, 'personal_strokes_merged.json')
    with open(personal_path) as f:
        personal = json.load(f)
    print(f'Loaded {len(personal)} personal samples')

    # categorize
    chars, words, sentences = [], [], []
    for s in personal:
        s['stroke3'] = np.array(s['stroke3'], dtype=np.float32)
        s['writer_id'] = 'samuel'
        label_type = classify_label(s['label'])
        if label_type == 'char':
            chars.append(s)
        elif label_type == 'word':
            words.append(s)
        else:
            sentences.append(s)

    print(f'  Chars: {len(chars)}, Words: {len(words)}, Sentences: {len(sentences)}')

    # augment each type with appropriate config
    print('\nAugmenting personal chars 20x (CHAR_CONFIG)...')
    aug_chars = augment_strokes_batch(chars, multiplier=20, cfg=CHAR_CONFIG, seed=42)
    save_augmented(aug_chars, os.path.join(out_dir, 'personal_chars_aug.npz'))

    # also save non-augmented for ablation
    save_augmented(chars, os.path.join(out_dir, 'personal_chars_noaug.npz'))

    print('Augmenting personal words 10x (WORD_CONFIG)...')
    aug_words = augment_strokes_batch(words, multiplier=10, cfg=WORD_CONFIG, seed=42)
    save_augmented(aug_words, os.path.join(out_dir, 'personal_words_aug.npz'))

    print('Augmenting personal sentences 5x (SENTENCE_CONFIG)...')
    aug_sents = augment_strokes_batch(sentences, multiplier=5, cfg=SENTENCE_CONFIG, seed=42)
    save_augmented(aug_sents, os.path.join(out_dir, 'personal_sentences_aug.npz'))

    print(f'\nDone! Total time: {time.time()-start:.0f}s')
