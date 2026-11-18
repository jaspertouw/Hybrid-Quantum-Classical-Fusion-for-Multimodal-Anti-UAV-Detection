#!/usr/bin/env python3
"""Verify full corruption coverage and unchanged clean-parent information."""
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.thesis_experiments.corruptions import conditions
from src.thesis_experiments.detector_cache import iter_cache, immutable_json
from src.thesis_experiments.provenance import sha256_file


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--clean', type=Path, required=True)
    a = p.parse_args()
    clean = {r['key']: r for r in iter_cache(a.clean)}
    assert len(clean) == 61999
    parent = json.loads((a.clean/'CACHE.json').read_text())
    records = []
    for c in [c for c in conditions() if c.severity is not None]:
        root = a.root/c.identifier
        metadata = json.loads((root/'CACHE.json').read_text())
        assert metadata['context']['clean_parent_context_id'] == parent['context_id']
        seen = set()
        other = 'thermal' if c.sensor == 'rgb' else 'rgb'
        for row in iter_cache(root):
            assert row['split'] == 'val' and row['condition'] == c.identifier
            reference = clean[row['key']]
            assert row[other] == reference[other]
            for key in ('paired_presence', 'ground_truth', 'attributes', 'sequence', 'frame'):
                assert row[key] == reference[key]
            assert row['key'] not in seen
            seen.add(row['key'])
        assert seen == set(clean)
        records.append({'condition': c.identifier, 'rows': len(seen),
                        'completion_sha256': sha256_file(root/'COMPLETED.json')})
        print(c.identifier, len(seen), 'verified', flush=True)
    immutable_json(a.root/'FULL_VALIDATION_VERIFIED.json', {
        'scope': '30 full corrupted validation conditions; no test',
        'clean_parent_context_id': parent['context_id'], 'conditions': records,
        'rows': sum(r['rows'] for r in records),
        'verification_source_sha256': sha256_file(Path(__file__))})


if __name__ == '__main__':
    main()
