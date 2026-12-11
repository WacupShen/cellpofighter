"""CPU checks for the actual protocol, transforms, sparse cache and object matching."""
import argparse
import ast
import importlib.util
import json
import pickle
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from lc_plan import (
    CELL_LEVELS,
    CROSS_TEST_SOURCES,
    EXCLUDED_SOURCES,
    MODALITIES,
    TRAIN_SOURCE_NAMES,
    TRAIN_SUBDOMAINS,
    digest,
    load_subset,
    make_plan,
    modality,
    modality_weights,
    pick_subsets,
    read_rows,
    subdomain,
)


def run(data, out):
    import config as C
    import draft_engine as E
    import torch
    from lc_evaluate import foreground, load_detections, metric, save_detections

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for path in Path(__file__).parent.glob('*.py'):
        ast.parse(path.read_text(encoding='utf8'))
    results['python_syntax'] = True
    protocol = make_plan(data, out)
    all_rows = read_rows(data)
    subsets, subdomain_counts, modality_counts = pick_subsets(all_rows)
    assert list(CELL_LEVELS) == [25, 50, 100, 200, 400, 800]
    forbidden = set(CROSS_TEST_SOURCES) | set(EXCLUDED_SOURCES)
    for c in CELL_LEVELS:
        assert all(r['source'] not in forbidden and r['split'] == 'train' for r in subsets[c])
        assert {subdomain(r) for r in subsets[c]} == set(TRAIN_SUBDOMAINS)
        assert digest(subsets[c]) == protocol['manifests'][str(c)]
        assert subsets[c] == load_subset(out, c)
    sources = sorted({r['source'] for r in subsets[800]})
    assert sources == sorted(TRAIN_SOURCE_NAMES) and len(sources) == 8
    weights = modality_weights(sources)
    alloc = E.allocate(C.SAMPLES_PER_EPOCH, weights, sources)
    by_mod_slots = defaultdict(int)
    for s, n in alloc.items():
        by_mod_slots[modality(s)] += n
    assert dict(by_mod_slots) == {m: 200 for m in MODALITIES}, by_mod_slots
    assert alloc['livecell_phase'] == 120 and alloc['yeaz_phase'] == 40 and alloc['deepsea_phase'] == 40, alloc
    results['nested_subdomain_doubling_and_modality_slots'] = True
    results['actual_subset_images'] = {str(c): len(subsets[c]) for c in CELL_LEVELS}
    results['actual_subset_cells'] = {str(c): sum(int(r['n_objects']) for r in subsets[c]) for c in CELL_LEVELS}
    assert C.TILE == 504 and C.TILE % E.BLOCK['large'] == 0 and C.LR == 1e-4 and C.LR_ENCODER == 1.5e-4
    assert C.D_MIN == 30 and C.D_MAX == 240 and C.TILE_OVERLAP == 252
    results['approved_configuration'] = True
    windows = E.plan_windows(1024, 1024)
    assert len(windows) < 100, 'Unexpectedly many tiling windows'
    coverage = np.zeros((1024, 1024), np.int32)
    for y, x, (y0, y1), (x0, x1) in windows:
        for yy in range(y, min(y + C.TILE, 1024)):
            lo = max(x, 0, int(np.ceil(x0)) if np.isfinite(x0) else 0)
            hi = min(x + C.TILE, 1024, int(np.ceil(x1)) if np.isfinite(x1) else 1024)
            if y0 <= yy < y1:
                coverage[yy, lo:hi] += 1
    assert np.all(coverage == 1), 'Ownership ranges leave a gap or claim a pixel twice'
    results['tiling_coverage_and_runtime_guard'] = True
    lab = np.zeros((48, 48), np.int32)
    lab[10:30, 10:30] = 1
    values, _ = metric(E, lab, lab)
    assert values['f1_50'] == values['dice'] == values['f1_90'] == 1
    duplicate = np.zeros_like(lab)
    duplicate[10:30, 10:20] = 1
    duplicate[10:30, 20:30] = 2
    m = E.match(lab, duplicate)
    assert m['tp'][.5] == 1 and m['tp'][.75] == 0
    assert E.match(lab, np.zeros_like(lab))['tp'][.5] == 0
    assert foreground(lab, np.zeros_like(lab))['dice'] == 0
    g = np.zeros((2, 4), np.int32)
    g[:, :2] = 1
    p = np.ones_like(g)
    assert E.match(g, p)['tp'][.5] == 1 and E.match(g, p)['tp'][.55] == 0
    results['object_matching_empty_duplicate_and_iou_threshold'] = True
    dets = [(.73, 3, 4, lab[5:35, 5:35] > 0), (.22, 12, 7, np.ones((3, 5), bool))]
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / 'dets.npz'
        save_detections(path, dets)
        decoded = load_detections(path)
        assert len(decoded) == len(dets)
        for a, b in zip(dets, decoded):
            assert a[:3] == b[:3] and np.array_equal(a[3], b[3])
        assert np.array_equal(E.paint(dets, (64, 64), .5), E.paint(decoded, (64, 64), .5))
    results['candidate_cache_numeric_roundtrip'] = True
    labs = E.warp_labels(lab, E.affine_grid(48, 48, 48, E.inverse_affine(0, 0, 0, 1)), False)
    assert np.array_equal(labs, lab)
    shape = E.to_model_input(np.ones((C.TILE, C.TILE), np.float32)).shape
    assert tuple(shape) == (3, C.TILE, C.TILE)
    results['mask_identity_geometry_and_channel_tensor'] = True
    original = Path(__file__).parent / 'draft_original/run.py'
    spec = importlib.util.spec_from_file_location('original_draft_for_test', original)
    O = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(O)
    O.C = C
    raw = np.linspace(0, 1, 128 * 128, dtype=np.float32).reshape(128, 128)
    masks = np.zeros((128, 128), np.int32)
    masks[35:85, 35:85] = 1
    area = np.bincount(masks.ravel())
    for seed in range(4):
        x, y, info = E.augment(raw, masks, area, 50, np.random.default_rng(seed), torch.Generator().manual_seed(seed))
        ox, oy, oi = O.augment(raw, masks, area, 50, np.random.default_rng(seed), torch.Generator().manual_seed(seed))
        assert np.array_equal(x, ox) and np.array_equal(y, oy) and info == oi
        assert np.isfinite(x).all() and x.shape == (C.TILE, C.TILE)
    results['augmentation_exactly_matches_supplied_draft_at_new_settings'] = True
    real = []
    for source in ['livecell_phase', 'deepsea_phase', 'qpi_phase_adherent', 'revvity_brightfield', 'bbbc030_dic']:
        row = next(r for r in all_rows if r['source'] == source and r['split'] == 'train' and int(r['n_objects']) > 0)
        ip = E.find_file(Path(data) / 'images' / source, row['name'])
        mp = E.find_file(Path(data) / 'masks' / source, row['name'])
        image, _, _ = E.read_image(ip, E.source_settings(source)['rgb'])
        labels, _, _, _ = E.clean_labels(E.read_mask(mp), E.source_settings(source)['crumb_frac'], E.source_settings(source)['pieces'])
        area = np.bincount(labels.ravel())
        diam = E.cellpose_diameter(area[1:][area[1:] > 0])
        image = E.normalize_field(image, *np.percentile(image, (1, 99)))
        seed = 19
        x, y, info = E.augment(image, labels, area, diam, np.random.default_rng(seed), torch.Generator().manual_seed(seed))
        assert x.shape == y.shape == (C.TILE, C.TILE) and np.isfinite(x).all()
        target = E.target_from_labels(y, torch.tensor([1]), 0, C.TILE)
        assert target['masks'].shape[0] == y.max() and target['boxes'].shape[1] == 4
        assert (target['boxes'] >= 0).all() and (target['boxes'] <= 1).all()
        real.append(dict(source=source, selected_cells=int(y.max()), degradation=info['degradation']))
    results['real_training_image_checks'] = real
    source = 'revvity_brightfield'
    mini = [next(r for r in all_rows if r['source'] == source and r['split'] == split) for split in ('train', 'valid')]
    E.read_splits = lambda path: mini
    C.WORK = out / 'mini_pipeline'
    C.STORE_BASE = out / 'mini_shared'
    C.STORE_OVERLAYS = 2
    sel = E.Sel(type('Args', (), dict(data=Path(data), work=C.WORK, store=C.STORE_BASE, train=[source],
                                       test=list(CROSS_TEST_SOURCES), scope='all', run='local_cpu_pipeline'))())
    original_preview = E.write_aug_preview
    E.write_aug_preview = lambda selection, ds, dest, n=24, n_stats=None: original_preview(selection, ds, dest, n=6, n_stats=8)
    ds = E.ensure_dataset(sel)
    assert 'RESULT: OK' in (ds / 'check_report.txt').read_text()
    assert not any((C.STORE_BASE / 'store' / s).exists() for s in CROSS_TEST_SOURCES)
    transform = E.CellposeTrainTransform(ds / 'train/_cellpose_fields.json', C.STORE_BASE)
    x, target = transform(None, dict(image_id=torch.tensor([1]), labels=torch.tensor([0])))
    assert x.shape == (3, C.TILE, C.TILE) and target['masks'].shape[1:] == (C.TILE, C.TILE)
    assert pickle.loads(pickle.dumps(transform))._cache is None
    results['small_real_data_coco_float_tiles_and_spawn_serialization'] = True
    results['gpu_training_executed'] = False
    results['reason'] = 'Local requested env is Python 3.9; RF-DETR 1.11.2 needs Python >=3.10. No environment was modified.'
    (out / 'local_validation.json').write_text(json.dumps(results, indent=2), encoding='utf8')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    run(a.data, a.out)
