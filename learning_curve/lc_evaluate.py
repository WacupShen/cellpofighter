"""Whole-field evaluation; tune one score threshold on development sources, never PSC."""
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from lc_plan import CROSS_TEST_SOURCES, TRAIN_SOURCE_NAMES, fixed_valid, modality, read_rows, write_csv


def foreground(gt, pr):
    a, b = gt > 0, pr > 0
    inter = int(np.count_nonzero(a & b))
    union = int(np.count_nonzero(a | b))
    den = int(a.sum() + b.sum())
    return dict(dice=2 * inter / den if den else 1., foreground_iou=inter / union if union else 1.,
                foreground_intersection=inter, foreground_union=union, foreground_sum=den)


def matched_boundaries(gt, pr, match, max_objects=20):
    from scipy.ndimage import binary_erosion, distance_transform_edt
    values = []
    pairs = list(zip(match['gt_ids'], match['pr_ids']))
    # Fixed, model-independent reference-ID selection among matched objects, not worst/best cases.
    pairs = sorted(pairs, key=lambda x: hashlib.sha256(str(int(x[0])).encode()).hexdigest())[:max_objects]
    for g, p in pairs:
        a, b = gt == g, pr == p
        ys, xs = np.nonzero(a | b)
        region = np.s_[max(0, ys.min() - 1):ys.max() + 2, max(0, xs.min() - 1):xs.max() + 2]
        a, b = a[region], b[region]
        ea = a & ~binary_erosion(a)
        eb = b & ~binary_erosion(b)
        distances = np.concatenate([distance_transform_edt(~ea)[eb], distance_transform_edt(~eb)[ea]])
        if distances.size:
            values.append((float(distances.mean()), float(np.percentile(distances, 95))))
    return dict(boundary_sampled_matched_objects=len(values), matched_objects_total=len(match['gt_ids']),
                boundary_assd_px=float(np.mean([x[0] for x in values])) if values else float('nan'),
                boundary_hd95_px=float(np.mean([x[1] for x in values])) if values else float('nan'))


def metric(E, gt, pr, boundary=False):
    m = E.match(gt, pr)
    result = E.scores(m['n_gt'], m['n_pr'], m['tp'], m['ious'])
    result.update(foreground(m['gt'], m['pr']))
    for threshold in (0.5, 0.75, 0.9):
        tag = str(int(round(100 * threshold)))
        tp = m['tp'][threshold]
        result['tp' + tag] = int(tp)
        result['precision' + tag] = tp / m['n_pr'] if m['n_pr'] else float('nan')
        result['recall' + tag] = tp / m['n_gt'] if m['n_gt'] else float('nan')
        result['f1_' + tag] = 2 * tp / (m['n_gt'] + m['n_pr']) if m['n_gt'] + m['n_pr'] else float('nan')
    if boundary:
        result.update(matched_boundaries(m['gt'], m['pr'], m))
    return result, m


def save_detections(path, dets):
    info = []
    arrays = []
    offset = 0
    for score, y, x, mask in dets:
        packed = np.packbits(mask.reshape(-1))
        info.append((score, y, x, *mask.shape, offset, len(packed)))
        arrays.append(packed)
        offset += len(packed)
    np.savez_compressed(path, info=np.array(info, dtype=np.float64).reshape(-1, 7),
                        packed=np.concatenate(arrays) if arrays else np.zeros(0, np.uint8))


def load_detections(path):
    with np.load(path, allow_pickle=False) as f:
        info, packed = f['info'], f['packed']
        return [(float(s), int(y), int(x), np.unpackbits(packed[int(o):int(o + n)])[:int(h * w)].reshape(int(h), int(w)).astype(bool))
                for s, y, x, h, w, o, n in info]


def aggregate(rows):
    n_gt = sum(r['n_gt'] for r in rows)
    n_pr = sum(r['n_pred'] for r in rows)
    result = dict(fields=len(rows), n_gt=n_gt, n_pred=n_pr)
    for tag in ('50', '75', '90'):
        tp = sum(r['tp' + tag] for r in rows)
        result.update({f'tp{tag}': tp, f'precision{tag}': tp / n_pr if n_pr else float('nan'),
                       f'recall{tag}': tp / n_gt if n_gt else float('nan'),
                       f'f1_{tag}': 2 * tp / (n_gt + n_pr) if n_gt + n_pr else float('nan')})
    den = sum(r['foreground_sum'] for r in rows)
    result['dice'] = 2 * sum(r['foreground_intersection'] for r in rows) / den if den else 1.
    union = sum(r['foreground_union'] for r in rows)
    result['foreground_iou'] = sum(r['foreground_intersection'] for r in rows) / union if union else 1.
    return result


def evaluate(a, final=False):
    from learning_curve import configured_engine, hash_file, json_write, paths
    data, out = paths(a)
    E, C, sel, protocol = configured_engine(a, a.cells, a.seed, final=final)
    original_work = out / 'jobs' / f'c{a.cells:04d}_s{a.seed}'
    checkpoint = original_work / 'runs' / sel.run / 'checkpoint_best_total.pth'
    assert (checkpoint.parent / 'TRAINING_COMPLETE.json').exists(), 'Complete the corresponding training run first'
    stage = 'final' if final else 'dev'
    directory = original_work / 'evaluation' / stage
    dev_result = original_work / 'evaluation/dev/summary.json'
    if final:
        assert dev_result.exists(), 'Run dev first to freeze a validation-only threshold'
    fingerprint = dict(protocol_hash=protocol['protocol_hash'], checkpoint_sha256=hash_file(checkpoint),
                       stage=stage, full_in_domain_test=bool(final and a.full_in_domain_test))
    if (directory / 'COMPLETE.json').exists():
        assert json.loads((directory / 'COMPLETE.json').read_text()) == fingerprint, 'Evaluation settings changed; use a separate output folder'
        print('Evaluation already complete:', directory)
        return
    directory.mkdir(parents=True, exist_ok=True)
    cross_set = set(CROSS_TEST_SOURCES)
    train_set = set(TRAIN_SOURCE_NAMES)
    sources = (list(sel.train) if (not final or a.full_in_domain_test) else []) + (list(CROSS_TEST_SOURCES) if final else [])
    E.ensure_store(sel, sources)
    records = {(r['source'], r['name']): r for s in sources for r in E.load_fields(sel, s)}
    raw_rows = read_rows(data)
    if final:
        wanted = [('cross_test', r) for r in raw_rows if r['source'] in cross_set]
        if a.full_in_domain_test:
            wanted += [('in_domain_test', r) for r in raw_rows if r['source'] in train_set and r['split'] == 'test']
    else:
        wanted = [('valid', r) for r in fixed_valid(raw_rows)]
    fields = [(group, records[r['source'], r['name']]) for group, r in wanted]
    assert all(f['source'] not in cross_set for g, f in fields) if not final else True
    pred = E.Predictor(SimpleArgs(cpu=False), checkpoint)
    cache = directory / 'candidate_cache'
    cache.mkdir(exist_ok=True)

    def field_path(f):
        return cache / (hashlib.sha256((f['source'] + '|' + f['name']).encode()).hexdigest() + '.npz')

    def load(f):
        image = E.imread(sel.store_base / f['image']).astype(np.float32)
        norm = E.normalize_field(image, f['p1'], f['p99'])
        cleaned = E.imread(sel.store_base / f['labels']).astype(np.int32)
        path = E.find_file(data / 'masks' / f['source'], f['name'])
        raw = E.read_mask(path)
        return norm, cleaned, raw

    timings = []
    if final:
        dev = json.loads(dev_result.read_text(encoding='utf8'))
        assert dev['checkpoint_sha256'] == fingerprint['checkpoint_sha256'], 'The checkpoint changed after threshold selection'
        chosen = dev['threshold']
    else:
        # Each field is inferred once; the score sweep reuses exactly those candidates.
        sweep = defaultdict(list)
        for i, (group, f) in enumerate(fields, 1):
            img, cleaned, raw = load(f)
            start = time.perf_counter()
            dets, ntiles = E.predict_field(pred, img, cleaned)
            seconds = time.perf_counter() - start
            save_detections(field_path(f), dets)
            timings.append(dict(source=f['source'], name=f['name'], tiles=ntiles, predict_seconds=seconds))
            for threshold in C.SCORE_GRID:
                pr = E.paint(dets, img.shape, threshold)
                values, _ = metric(E, raw, pr)
                sweep[threshold].append(dict(source=f['source'], **values))
            print(f'Development inference {i}/{len(fields)}', flush=True)
        sweep_rows = []
        for threshold, rs in sweep.items():
            by_source = [aggregate([r for r in rs if r['source'] == s]) for s in sorted({r['source'] for r in rs})]
            sweep_rows.append(dict(threshold=threshold, source_macro_f1_50=float(np.nanmean([r['f1_50'] for r in by_source])),
                                   **aggregate(rs)))
        write_csv(directory / 'threshold_sweep_valid.csv', sweep_rows)
        chosen = max(sweep_rows, key=lambda r: (round(r['source_macro_f1_50'], 8), -abs(r['threshold'] - 0.5)))['threshold']

    evaluators = {key: E.Evaluator(directory / key, 'RF-DETR', f'score >= {thr:.2f}', fields)
                  for key, thr in [('chosen', chosen), ('fixed_0.5', 0.5)]}
    all_metrics = []
    objects = []
    for i, (group, f) in enumerate(fields, 1):
        img, cleaned, raw = load(f)
        if final:
            start = time.perf_counter()
            dets, ntiles = E.predict_field(pred, img, cleaned)
            timings.append(dict(source=f['source'], name=f['name'], tiles=ntiles, predict_seconds=time.perf_counter() - start))
        else:
            dets = load_detections(field_path(f))
        for operating_point, threshold in [('chosen', chosen), ('fixed_0.5', 0.5)]:
            start = time.perf_counter()
            pr = E.paint(dets, img.shape, threshold)
            paint_seconds = time.perf_counter() - start
            evaluators[operating_point].add(group, f, img, raw, pr)
            for reference, gt in [('native_public', raw), ('draft_cleaned', cleaned)]:
                values, m = metric(E, gt, pr, boundary=operating_point == 'chosen' and reference == 'native_public')
                values.setdefault('boundary_sampled_matched_objects', 0)
                values.setdefault('matched_objects_total', len(m['gt_ids']))
                values.setdefault('boundary_assd_px', float('nan'))
                values.setdefault('boundary_hd95_px', float('nan'))
                all_metrics.append(dict(cells=a.cells, seed=a.seed, stage=stage, group=group, source=f['source'],
                                        modality=modality(f['source']), name=f['name'], acquisition_group=f['group'],
                                        reference=reference, operating_point=operating_point, threshold=threshold,
                                        paint_seconds=paint_seconds, **values))
                if reference == 'native_public' and operating_point == 'chosen':
                    area = np.bincount(m['gt'].ravel())
                    matched = dict(zip(m['gt_ids'], m['ious']))
                    ids = sorted(int(v) for v in np.unique(raw) if v)
                    for k in range(1, m['n_gt'] + 1):
                        ys, xs = np.nonzero(m['gt'] == k)
                        objects.append(dict(source=f['source'], name=f['name'], original_gt_id=ids[k - 1],
                                            area_native_px=int(area[k]), matched_iou50=k in matched,
                                            iou_if_matched=float(matched.get(k, float('nan'))),
                                            touches_image_edge=bool((ys == 0).any() or (ys == img.shape[0] - 1).any() or
                                                                    (xs == 0).any() or (xs == img.shape[1] - 1).any())))
        print(f'Evaluation {i}/{len(fields)}', flush=True)
    for ev in evaluators.values():
        ev.finish()
    write_csv(directory / 'metrics_per_field.csv', all_metrics)
    write_csv(directory / 'objects_native_public.csv', objects)
    write_csv(directory / 'timing.csv', timings)
    pooled = []
    for group in sorted({r['group'] for r in all_metrics}):
        for reference in ('native_public', 'draft_cleaned'):
            for op in ('chosen', 'fixed_0.5'):
                rs = [r for r in all_metrics if r['group'] == group and r['reference'] == reference and r['operating_point'] == op]
                for source in sorted({r['source'] for r in rs}):
                    pooled.append(dict(group=group, reference=reference, operating_point=op, source=source,
                                       modality=modality(source), **aggregate([r for r in rs if r['source'] == source])))
    write_csv(directory / 'metrics_by_source.csv', pooled)
    source_rows = [r for r in pooled if r['reference'] == 'native_public' and r['operating_point'] == 'chosen']
    mod_f1 = [float(np.nanmean([r['f1_50'] for r in source_rows if r['modality'] == m]))
              for m in sorted({r['modality'] for r in source_rows})]
    mod_dice = [float(np.nanmean([r['dice'] for r in source_rows if r['modality'] == m]))
                for m in sorted({r['modality'] for r in source_rows})]
    summary = dict(**fingerprint, cells=a.cells, seed=a.seed, threshold=chosen,
                   threshold_reference='native public masks; development sources only; equal-source macro F1@0.5',
                   fields=len(fields), sources_evaluated=sorted({r['source'] for r in source_rows}),
                   source_macro_f1_50=float(np.nanmean([r['f1_50'] for r in source_rows])),
                   source_macro_dice=float(np.nanmean([r['dice'] for r in source_rows])),
                   modality_macro_f1_50=float(np.nanmean(mod_f1)) if mod_f1 else float('nan'),
                   modality_macro_dice=float(np.nanmean(mod_dice)) if mod_dice else float('nan'),
                   cross_test_used_for_selection=False,
                   psc_used_for_selection=False,
                   boundary_note='At most 20 matched objects per field; native-pixel distances, coverage is recorded',
                   timing_note='Predict seconds includes tile preparation, network/postprocess, device transfer and candidate ownership; paint is separate; disk I/O and metric computation excluded')
    json_write(directory / 'summary.json', summary)
    json_write(directory / 'COMPLETE.json', fingerprint)
    print(json.dumps(summary, indent=2))


class SimpleArgs:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)
