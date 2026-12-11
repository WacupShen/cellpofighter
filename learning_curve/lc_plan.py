"""No ML imports: freeze per-subdomain doubling cell-budget subsets and multi-modality OOD manifests."""
import csv
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

CELL_LEVELS = (25, 50, 100, 200, 400, 800)
MODALITIES = ('BF', 'DIC', 'PhC', 'QPI')
PSC = 'ctc_phc_psc'  # retained for backwards compatibility
CROSS_TEST_SOURCES = (
    'ctc_bf_hsc_brightfield',
    'ctc_bf_musc_brightfield',
    'ctc_dic_hela',
    'ctc_phc_psc',
    'ctc_phc_u373',
)
EXCLUDED_SOURCES = ('bbbc009_dic',)
LIVECELL_TRAIN_LINES = ('A172', 'BV2', 'SKOV3')
TRAIN_SUBDOMAINS = (
    'yeaz_brightfield',
    'revvity_brightfield',
    'yeast_microstructures_brightfield',
    'bbbc030_dic',
    'yeaz_phase',
    'deepsea_phase',
    'livecell_A172',
    'livecell_BV2',
    'livecell_SKOV3',
    'qpi_phase_adherent',
)
TRAIN_SOURCE_NAMES = (
    'yeaz_brightfield',
    'revvity_brightfield',
    'yeast_microstructures_brightfield',
    'bbbc030_dic',
    'yeaz_phase',
    'deepsea_phase',
    'livecell_phase',
    'qpi_phase_adherent',
)
SUBSET_SEED = 20261126
REVISION = '1795a901f965202011a72c107fcd40e192c60a45'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


def modality(source):
    if source == 'qpi_phase_adherent':
        return 'QPI'
    if source.endswith('_dic') or source == 'ctc_dic_hela':
        return 'DIC'
    return 'BF' if 'brightfield' in source else 'PhC'


def subdomain(row):
    if row['source'] == 'livecell_phase':
        return f"livecell_{row['group'].split('_')[0]}"
    return row['source']


def subdomain_source(sd):
    return 'livecell_phase' if sd.startswith('livecell_') else sd


def subdomain_modality(sd):
    return modality(subdomain_source(sd))


def modality_weights(sources=None):
    allowed = set(TRAIN_SOURCE_NAMES) if sources is None else set(sources)
    assert allowed == set(TRAIN_SOURCE_NAMES), f'Expected exact training sources {sorted(TRAIN_SOURCE_NAMES)}, got {sorted(allowed)}'
    by_mod = defaultdict(list)
    for sd in TRAIN_SUBDOMAINS:
        by_mod[subdomain_modality(sd)].append(sd)
    assert set(by_mod) == set(MODALITIES), f'Expected all modalities {MODALITIES}, got {sorted(by_mod)}'
    src_weights = defaultdict(float)
    for m, sds in by_mod.items():
        w_sd = 1.0 / (len(MODALITIES) * len(sds))
        for sd in sds:
            src_weights[subdomain_source(sd)] += w_sd
    return {s: src_weights[s] for s in sorted(allowed)}


def read_rows(data):
    with (Path(data) / 'splits.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    ids = [(r['source'], r['name']) for r in rows]
    assert len(set(ids)) == len(ids), 'Duplicate image IDs in splits.csv'
    groups = defaultdict(set)
    for r in rows:
        assert r['split'] in {'train', 'valid', 'test'} and r['group'], 'Invalid group/split'
        for part in (r['source'], r['name']):
            assert not Path(part).is_absolute() and '..' not in Path(part).parts and ':' not in part
        groups[r['source'], r['group']].add(r['split'])
    assert all(len(v) == 1 for v in groups.values()), 'An acquisition group crosses splits'
    return rows


def image_id(r):
    return r['source'], r['name']


def _interleaved_queue(rows, sd):
    by_grp = defaultdict(list)
    for r in rows:
        by_grp[r['group']].append(r)
    gkeys = sorted(by_grp.keys(), key=lambda g: digest([SUBSET_SEED, sd, g]))
    glists = [sorted(by_grp[g], key=lambda r: digest([SUBSET_SEED, sd, g, r['name']])) for g in gkeys]
    q = []
    idx = 0
    while True:
        added = False
        for gl in glists:
            if idx < len(gl):
                q.append(gl[idx])
                added = True
        if not added:
            break
        idx += 1
    return q


def pick_subsets(rows):
    train_sd_set = set(TRAIN_SUBDOMAINS)
    by_sd = defaultdict(list)
    for r in rows:
        if r['split'] == 'train' and int(r['n_objects']) > 0:
            sd = subdomain(r)
            if sd in train_sd_set:
                by_sd[sd].append(r)

    assert set(by_sd) == train_sd_set, f'Missing training sub-domains: {sorted(train_sd_set - set(by_sd))}'
    sd_queues = {sd: _interleaved_queue(by_sd[sd], sd) for sd in TRAIN_SUBDOMAINS}
    sd_avail_imgs = {sd: len(by_sd[sd]) for sd in TRAIN_SUBDOMAINS}
    sd_avail_objs = {sd: sum(int(r['n_objects']) for r in by_sd[sd]) for sd in TRAIN_SUBDOMAINS}

    subsets = {lvl: [] for lvl in CELL_LEVELS}
    subdomain_counts = []
    mod_acc = defaultdict(lambda: dict(cells=0, images=0, sources=set(), groups=set()))

    for sd in TRAIN_SUBDOMAINS:
        q = sd_queues[sd]
        selected = []
        used = set()
        cur_cells = 0
        for lvl in CELL_LEVELS:
            while cur_cells < lvl:
                rem = [(idx, r) for idx, r in enumerate(q) if image_id(r) not in used]
                if not rem:
                    break
                deficit = lvl - cur_cells
                min_rem = min(int(r['n_objects']) for _, r in rem)
                if cur_cells >= 0.85 * lvl and min_rem > 2 * deficit:
                    break
                max_fit = deficit + max(15, int(0.35 * deficit))
                fit = next(((idx, r) for idx, r in rem if int(r['n_objects']) <= max_fit), None)
                if fit is None:
                    fit = min(rem, key=lambda x: (abs(int(x[1]['n_objects']) - deficit), x[0]))
                chosen = fit[1]
                selected.append(chosen)
                used.add(image_id(chosen))
                cur_cells += int(chosen['n_objects'])

            row_out = dict(
                cells=lvl,
                subdomain=sd,
                source=subdomain_source(sd),
                modality=subdomain_modality(sd),
                target_cells=lvl,
                actual_cells=cur_cells,
                images=len(selected),
                groups=len({r['group'] for r in selected}),
                available_images=sd_avail_imgs[sd],
                available_objects=sd_avail_objs[sd],
            )
            subdomain_counts.append(row_out)
            subsets[lvl].extend(selected)

            ma = mod_acc[(lvl, subdomain_modality(sd))]
            ma['cells'] += cur_cells
            ma['images'] += len(selected)
            ma['sources'].add(subdomain_source(sd))
            ma['groups'].update((subdomain_source(sd), r['group']) for r in selected)

    modality_counts = [
        dict(
            cells=lvl,
            modality=m,
            target_cells=lvl * sum(1 for sd in TRAIN_SUBDOMAINS if subdomain_modality(sd) == m),
            actual_cells=mod_acc[(lvl, m)]['cells'],
            images=mod_acc[(lvl, m)]['images'],
            sources=len(mod_acc[(lvl, m)]['sources']),
            groups=len(mod_acc[(lvl, m)]['groups']),
        )
        for lvl in CELL_LEVELS
        for m in MODALITIES
    ]

    forbidden = set(CROSS_TEST_SOURCES) | set(EXCLUDED_SOURCES)
    previous = set()
    for lvl in CELL_LEVELS:
        subsets[lvl] = sorted(subsets[lvl], key=image_id)
        selected_ids = {image_id(r) for r in subsets[lvl]}
        assert previous <= selected_ids, f'Nesting violated at level {lvl}'
        assert all(r['split'] == 'train' and r['source'] not in forbidden for r in subsets[lvl])
        assert {subdomain(r) for r in subsets[lvl]} == train_sd_set, f'Missing sub-domain at level {lvl}'
        previous = selected_ids
    return subsets, subdomain_counts, modality_counts


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows and not fields:
        return
    temp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    with temp.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    temp.replace(path)


def make_plan(data, out):
    data = Path(data).resolve()
    out = Path(out).resolve()
    directory = out / 'plan'
    rows = read_rows(data)
    subsets, subdomain_counts, modality_counts = pick_subsets(rows)

    train_src_set = set(TRAIN_SOURCE_NAMES)
    cross_src_set = set(CROSS_TEST_SOURCES)
    validation = [r for r in rows if r['source'] in train_src_set and r['split'] == 'valid']
    reserved_cross = [r for r in rows if r['source'] in cross_src_set]
    reserved_in_domain = [r for r in rows if r['source'] in train_src_set and r['split'] == 'test']
    sources = sorted({r['source'] for r in subsets[CELL_LEVELS[-1]]})
    assert sources == sorted(TRAIN_SOURCE_NAMES), f'Unexpected sources: {sources}'
    assert len(reserved_cross) == 213, f'Expected 213 cross-test fields, got {len(reserved_cross)}'

    expected_train_images = {str(c): len(subsets[c]) for c in CELL_LEVELS}
    expected_train_cells = {str(c): sum(int(r['n_objects']) for r in subsets[c]) for c in CELL_LEVELS}
    expected_subdomain_cells = {
        str(c): {r['subdomain']: r['actual_cells'] for r in subdomain_counts if r['cells'] == c}
        for c in CELL_LEVELS
    }
    expected_modality_cells = {
        str(c): {r['modality']: r['actual_cells'] for r in modality_counts if r['cells'] == c}
        for c in CELL_LEVELS
    }
    protocol = dict(
        version=4,
        revision=REVISION,
        subset_seed=SUBSET_SEED,
        cell_levels=list(CELL_LEVELS),
        modalities=list(MODALITIES),
        train_seeds=[0, 1, 2],
        train_subdomains=list(TRAIN_SUBDOMAINS),
        sources=sources,
        cross_test_sources=list(CROSS_TEST_SOURCES),
        excluded_sources=list(EXCLUDED_SOURCES),
        source_weights=modality_weights(sources),
        selection='nested whole-field group-interleaved per homogeneous sub-domain targeting 25,50,100,200,400,800 cells',
        sampling='equal weight per modality (25% each of 800 samples/epoch); equal weight per sub-domain within modality',
        crop=504,
        lr=1e-4,
        lr_encoder=1.5e-4,
        epochs=100,
        samples_per_epoch=800,
        effective_batch=16,
        inference_overlap=252,
        training_diameter=[30, 240],
        validation_fields_per_source_cap=20,
        cross_test_reserved_fields=len(reserved_cross),
        cross_test_in_standard_run=True,
        expected_train_images=expected_train_images,
        expected_train_cells=expected_train_cells,
        expected_subdomain_cells=expected_subdomain_cells,
        expected_modality_cells=expected_modality_cells,
        manifests={str(c): digest(subsets[c]) for c in CELL_LEVELS},
        splits_sha256=hashlib.sha256((data / 'splits.csv').read_bytes()).hexdigest(),
    )
    protocol['implementation_sha256'] = {
        name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
        for name in ('config.py', 'draft_engine.py', 'learning_curve.py', 'lc_plan.py', 'lc_evaluate.py')
    }
    protocol['protocol_hash'] = digest(protocol)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / 'protocol.json'
    expected_csvs = (
        [f'train_c{c:04d}.csv' for c in CELL_LEVELS]
        + [
            'subdomain_summary.csv',
            'modality_summary.csv',
            'subset_summary.csv',
            'validation_all.csv',
            'reserved_cross_test.csv',
            'reserved_in_domain_test.csv',
        ]
    )
    if target.exists():
        previous = json.loads(target.read_text(encoding='utf8'))
        assert previous == protocol, 'Protocol/data changed. Use a new --out folder; old results will not be overwritten.'
        if all((directory / name).is_file() for name in expected_csvs):
            return protocol
    for c in CELL_LEVELS:
        write_csv(directory / f'train_c{c:04d}.csv', subsets[c])
    write_csv(directory / 'subdomain_summary.csv', subdomain_counts)
    write_csv(directory / 'modality_summary.csv', modality_counts)
    write_csv(directory / 'validation_all.csv', validation)
    write_csv(directory / 'reserved_cross_test.csv', reserved_cross)
    write_csv(directory / 'reserved_in_domain_test.csv', reserved_in_domain)

    train_pool = [r for r in rows if r['source'] in train_src_set and r['split'] == 'train']
    summary = []
    for c in CELL_LEVELS:
        for s in sources:
            rs = [r for r in subsets[c] if r['source'] == s]
            avail = [r for r in train_pool if r['source'] == s]
            summary.append(dict(
                cells=c, modality=modality(s), source=s, images=len(rs),
                groups=len({r['group'] for r in rs}),
                annotated_objects=sum(int(r['n_objects']) for r in rs),
                available_images=len(avail),
                available_objects=sum(int(r['n_objects']) for r in avail),
            ))
    write_csv(directory / 'subset_summary.csv', summary)
    temp_target = target.with_name(f'{target.name}.{os.getpid()}.tmp')
    temp_target.write_text(json.dumps(protocol, indent=2), encoding='utf8')
    temp_target.replace(target)
    return protocol


def load_subset(out, cells):
    with (Path(out) / 'plan' / f'train_c{cells:04d}.csv').open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def fixed_valid(rows, cap=20):
    allowed = set(TRAIN_SOURCE_NAMES)
    result = []
    for s in sorted(allowed):
        rs = sorted([r for r in rows if r['source'] == s and r['split'] == 'valid'], key=lambda r: r['name'])
        if not rs:
            continue
        if cap and len(rs) > cap:
            ids = [round(i * (len(rs) - 1) / (cap - 1)) for i in range(cap)] if cap > 1 else [len(rs) // 2]
            rs = [rs[i] for i in ids]
        result.extend(rs)
    return result
