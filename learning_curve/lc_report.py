"""Make charts from completed real runs; never fabricate missing experiment points."""
import csv
import json
from collections import defaultdict
from pathlib import Path


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def _log_budget_ticks(ax, levels):
    import matplotlib.ticker as mtick
    ax.set_xscale('log', base=2)
    ax.set_xticks(levels)
    ax.xaxis.set_major_formatter(mtick.ScalarFormatter())
    ax.xaxis.set_minor_formatter(mtick.NullFormatter())


def report(out):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from lc_plan import CELL_LEVELS, CROSS_TEST_SOURCES, MODALITIES, TRAIN_SUBDOMAINS, write_csv

    out = Path(out)
    dest = out / 'report'
    dest.mkdir(parents=True, exist_ok=True)
    mod_manifest = read_csv(out / 'plan/modality_summary.csv')
    sd_manifest = read_csv(out / 'plan/subdomain_summary.csv')
    total_cells = defaultdict(int)
    total_images = defaultdict(int)
    mod_actual_cells = {}
    mod_images = {}
    for row in mod_manifest:
        c = int(row['cells'])
        m = row['modality']
        ac = int(row['actual_cells'])
        im = int(row['images'])
        total_cells[c] += ac
        total_images[c] += im
        mod_actual_cells[(c, m)] = ac
        mod_images[(c, m)] = im

    sd_actual_cells = {(int(r['cells']), r['subdomain']): int(r['actual_cells']) for r in sd_manifest}
    sd_images = {(int(r['cells']), r['subdomain']): int(r['images']) for r in sd_manifest}

    rows = []
    source_rows = []
    for path in sorted((out / 'jobs').glob('c*_s*/evaluation/*/summary.json')):
        info = json.loads(path.read_text(encoding='utf8'))
        if not (path.parent / 'COMPLETE.json').exists():
            continue
        by_source = read_csv(path.parent / 'metrics_by_source.csv')
        c = int(info['cells'])
        for reference in ('native_public', 'draft_cleaned'):
            for op in ('chosen', 'fixed_0.5'):
                rs = [r for r in by_source if r['reference'] == reference and r['operating_point'] == op]
                for group in sorted({r['group'] for r in rs}):
                    selected = [r for r in rs if r['group'] == group]
                    base = dict(
                        cells=c, seed=info['seed'], stage=info['stage'], group=group,
                        reference=reference, operating_point=op,
                        train_cells_total=total_cells[c], train_images=total_images[c],
                        threshold=info['threshold'] if op == 'chosen' else 0.5,
                        sources=len(selected),
                    )
                    for key in ('f1_50', 'f1_75', 'f1_90', 'precision50', 'recall50', 'dice'):
                        base[key] = float(np.nanmean([float(r[key]) for r in selected]))
                    rows.append(base)
                    source_rows.extend([
                        dict(
                            cells=c, seed=info['seed'],
                            train_cells_total=total_cells[c],
                            train_cells_modality=mod_actual_cells.get((c, r['modality']), c),
                            train_images=total_images[c],
                            stage=info['stage'], **r,
                        )
                        for r in selected
                    ])

    if rows:
        write_csv(dest / 'learning_curve_runs.csv', rows)
        write_csv(dest / 'learning_curve_sources.csv', source_rows)
        for group in sorted({r['group'] for r in rows}):
            fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
            for ax, key, label in zip(axes, ('f1_50', 'dice', 'recall50'), ('Object F1 @ IoU 0.5', 'Foreground Dice', 'Object recall @ IoU 0.5')):
                for op, color in [('chosen', '#1768ac'), ('fixed_0.5', '#d47716')]:
                    rs = [r for r in rows if r['group'] == group and r['reference'] == 'native_public' and r['operating_point'] == op]
                    points = []
                    for c in sorted({r['cells'] for r in rs}):
                        values = [r[key] * 100 for r in rs if r['cells'] == c]
                        points.append((c, float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else 0, len(values)))
                    if points:
                        x, y, e, n = zip(*points)
                        ax.errorbar(x, y, yerr=e, marker='o', capsize=3, color=color, label=op)
                        for xx, yy, nn in zip(x, y, n):
                            ax.annotate(f'n={nn}', (xx, yy), xytext=(0, 7), textcoords='offset points', fontsize=7)
                _log_budget_ticks(ax, list(CELL_LEVELS))
                ax.set_xlabel('Target cells per sub-domain (log scale)')
                ax.set_ylabel(label + ' (%)')
                ax.set_ylim(0, 100)
                ax.grid(alpha=.2)
                ax.legend(fontsize=8)
            fig.suptitle(group + ' | native public masks | error bars: training-seed SD, not a generalization CI')
            fig.tight_layout()
            fig.savefig(dest / f'learning_curve_{group}.png', dpi=180)
            plt.close(fig)

        # Modality-level 2x2 curves showing valid + cross_test vs target cells per sub-domain
        fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
        for ax, m in zip(axes.flat, MODALITIES):
            mrs = [r for r in source_rows if r['modality'] == m and r['reference'] == 'native_public' and r['operating_point'] == 'chosen']
            for group in sorted({r['group'] for r in mrs}):
                pts = []
                for c in sorted({r['cells'] for r in mrs if r['group'] == group}):
                    by_seed = []
                    for s in sorted({r['seed'] for r in mrs if r['group'] == group and r['cells'] == c}):
                        vs = [100 * float(r['f1_50']) for r in mrs if r['group'] == group and r['cells'] == c and r['seed'] == s]
                        by_seed.append(float(np.nanmean(vs)))
                    pts.append((c, float(np.mean(by_seed)), float(np.std(by_seed, ddof=1)) if len(by_seed) > 1 else 0))
                if pts:
                    x, y, e = zip(*pts)
                    ax.errorbar(x, y, yerr=e, marker='o', capsize=3, label=group)
            _log_budget_ticks(ax, list(CELL_LEVELS))
            ax.set_title(f'{m} (valid vs. cross_test)', fontsize=10)
            ax.set_xlabel('Target cells per sub-domain')
            ax.set_ylabel('F1@0.5 (%)')
            ax.set_ylim(0, 100)
            ax.grid(alpha=.2)
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(dest / 'learning_curve_by_modality.png', dpi=180)
        plt.close(fig)

        # Per-source curves avoid a large dataset hiding a source-specific failure.
        sources = sorted({r['source'] for r in source_rows})
        if sources:
            fig, axes = plt.subplots((len(sources) + 2) // 3, 3, figsize=(13, 3.2 * ((len(sources) + 2) // 3)), squeeze=False)
            for ax, source in zip(axes.flat, sources):
                rs = [r for r in source_rows if r['source'] == source and r['reference'] == 'native_public' and r['operating_point'] == 'chosen']
                for group in sorted({r['group'] for r in rs}):
                    values = []
                    for c in sorted({r['cells'] for r in rs if r['group'] == group}):
                        vs = [100 * float(r['f1_50']) for r in rs if r['cells'] == c and r['group'] == group]
                        values.append((c, float(np.mean(vs))))
                    if values:
                        ax.plot(*zip(*values), marker='o', label=group)
                _log_budget_ticks(ax, list(CELL_LEVELS))
                ax.set_title(source, fontsize=9)
                ax.set_xlabel('Target cells / sub-domain')
                ax.set_ylim(0, 100)
                ax.set_ylabel('F1@0.5 (%)')
                ax.grid(alpha=.2)
                ax.legend(fontsize=7)
            for ax in list(axes.flat)[len(sources):]:
                ax.set_visible(False)
            fig.tight_layout()
            fig.savefig(dest / 'learning_curve_per_source.png', dpi=170)
            plt.close(fig)

    # Plot per-subdomain subset construction even before any model has been trained.
    cs = sorted(total_cells)
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5))
    for sd in TRAIN_SUBDOMAINS:
        axes[0].plot(cs, [sd_actual_cells[(c, sd)] for c in cs], marker='o', markersize=4, label=sd)
        axes[1].plot(cs, [sd_images[(c, sd)] for c in cs], marker='o', markersize=4, label=sd)
    axes[0].plot(cs, cs, '--', color='gray', linewidth=1.2, label='target')
    axes[0].set_title('Actual annotated cells per sub-domain')
    axes[0].set_xlabel('Target cells per sub-domain (log scale)')
    axes[0].set_ylabel('Actual selected cells')
    axes[1].set_title('Selected whole fields per sub-domain')
    axes[1].set_xlabel('Target cells per sub-domain (log scale)')
    axes[1].set_ylabel('Selected training images')
    for ax in axes:
        _log_budget_ticks(ax, cs)
        ax.grid(alpha=.2)
        ax.legend(fontsize=6.8, ncol=2)
    fig.tight_layout()
    fig.savefig(dest / 'subset_sizes.png', dpi=180)
    plt.close(fig)

    completed = 0
    for path in sorted((out / 'jobs').glob('c*_s*/runs/*/metrics.csv')):
        if '_smoke' in path.parent.name:
            continue
        data = read_csv(path)
        epoch_rows = [r for r in data if r.get('epoch') not in ('', None)]
        keys = [k for k in (data[0] if data else {}) if ('segm_mAP' in k or 'train/loss' in k)]
        if not keys:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
        for k in keys:
            points = []
            for r in epoch_rows:
                try:
                    points.append((float(r['epoch']), float(r[k])))
                except (ValueError, TypeError):
                    pass
            if points:
                axes[0 if 'mAP' in k else 1].plot(*zip(*points), label=k)
        for ax in axes:
            ax.set_xlabel('Epoch')
            ax.grid(alpha=.2)
            ax.legend(fontsize=6)
        tag = path.parent.parent.parent.name
        fig.suptitle(tag + ' (COCO training-validation mAP; distinct from Cellpose AP)')
        fig.tight_layout()
        fig.savefig(dest / f'training_{tag}.png', dpi=160)
        plt.close(fig)
        completed += 1

    notes = (
        f'Completed evaluation summaries: {len(rows)} aggregate rows; training plots: {completed}.\n'
        'No point is drawn for an unfinished run. Error bars show training-seed SD only.\n'
        'Design: 10 homogeneous training sub-domains across 8 sources and 4 modalities (BF, DIC, PhC, QPI), each targeting 25, 50, 100, 200, 400, 800 nested whole-field cells (bbbc030_dic caps at 489 cells); 504x504 crops, 252 px inference overlap.\n'
        'Online sampling uses equal weight per modality (25% = 200 of 800 samples/epoch each), split equally across sub-domains within each modality.\n'
        'Primary curves: equal-source macro metrics against native public masks; draft-cleaned reference is supplementary.\n'
        'In-domain valid covers all 8 training sources (group=valid; LIVECell valid tests unseen cell lines Huh7/MCF7/SHSY5Y).\n'
        f'Held-out cross-dataset OOD test (group=cross_test; {len(CROSS_TEST_SOURCES)} sources across BF/DIC/PhC: {", ".join(CROSS_TEST_SOURCES)}) never enters training, checkpoint selection, or threshold tuning, and is evaluated automatically after dev using the frozen dev threshold.\n'
        'bbbc009_dic (median diameter 4.3 px) is excluded cleanly from both training and cross-test.\n'
        'Review per-modality, per-source, valid vs. cross_test curves, and saturation at 95% of max performance before setting final manual-labeling quotas.\n'
    )
    (dest / 'READ_RESULTS.txt').write_text(notes, encoding='utf8')
    print('Report:', dest)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    report(p.parse_args().out)
