#!/usr/bin/env python
"""Portable entry point. ctc_phc_psc is held out from training/selection/thresholding and evaluated via final using the frozen dev threshold."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from lc_plan import (
    CELL_LEVELS,
    CROSS_TEST_SOURCES,
    EXCLUDED_SOURCES,
    MODALITIES,
    PSC,
    SUBSET_SEED,
    TRAIN_SOURCE_NAMES,
    digest,
    load_subset,
    make_plan,
    modality_weights,
    read_rows,
)

HERE = Path(__file__).resolve().parent


def json_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding='utf8')
    temp.replace(path)


def paths(a):
    data = Path(a.data or HERE / 'data/spacr_lcs').expanduser().resolve()
    out = Path(a.out or HERE / 'outputs').expanduser().resolve()
    # Deleting/rebuilding derived data must never reach the input repository or source tree.
    assert out != data and out not in data.parents and data not in out.parents, 'Use a separate output directory'
    return data, out


def setup_caches():
    for key, sub in [('RF_HOME', 'pretrained'), ('HF_HOME', 'cache/huggingface'), ('TORCH_HOME', 'cache/torch')]:
        os.environ.setdefault(key, str(HERE / sub))


def versions():
    result = dict(python=sys.version, platform=platform.platform())
    for name in ['rfdetr', 'torch', 'torchvision', 'numpy', 'pytorch-lightning', 'transformers', 'pycocotools',
                 'opencv-python-headless', 'tifffile', 'imagecodecs', 'scipy', 'matplotlib', 'tensorboard']:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def doctor(a):
    setup_caches()
    data, out = paths(a)
    report = versions()
    print(json.dumps(report, indent=2))
    assert sys.version_info >= (3, 10), 'RF-DETR 1.11.2 requires Python >=3.10; Python 3.11 is recommended'
    assert report['rfdetr'] == '1.11.2', 'Install this package requirements.txt in a dedicated environment'
    missing_runtime = []
    for mod_name, pkg_name in [('cv2', 'opencv-python-headless'), ('tifffile', 'tifffile'),
                               ('imagecodecs', 'imagecodecs'), ('scipy', 'scipy'),
                               ('matplotlib', 'matplotlib'), ('pycocotools', 'pycocotools')]:
        try:
            __import__(mod_name)
        except Exception:
            missing_runtime.append(pkg_name)
    if missing_runtime:
        raise RuntimeError(f"Missing required runtime packages: {', '.join(missing_runtime)}. "
                           f"Install with: pip install {' '.join(missing_runtime)}")
    try:
        import tensorboard  # noqa: F401
        report['tensorboard_available'] = True
    except Exception:
        report['tensorboard_available'] = False
    import torch
    report.update(cuda_available=torch.cuda.is_available(), cuda_runtime=torch.version.cuda)
    if torch.cuda.is_available():
        report['gpu'] = torch.cuda.get_device_name(0)
        report['gpu_memory_GiB'] = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    else:
        raise RuntimeError('GPU training requires a CUDA-enabled PyTorch build and a working NVIDIA driver')
    import rfdetr
    from rfdetr.training.module_data import RFDETRDataModule
    import rfdetr.datasets.coco as rc
    assert hasattr(rc, 'make_coco_transforms_square_div_64')
    assert hasattr(RFDETRDataModule, '_setup_kornia_pipeline')
    import config as C
    from rfdetr.config import RFDETRSegLargeConfig, SegmentationTrainConfig
    cfg = RFDETRSegLargeConfig(resolution=C.TILE)
    assert cfg.resolution % (cfg.patch_size * cfg.num_windows) == 0
    assert cfg.num_select == 200
    pretrained = HERE / 'pretrained/rf-detr-seg-large.pt'
    provenance = json.loads((pretrained.parent / 'provenance.json').read_text(encoding='utf8'))
    assert pretrained.is_file() and hash_file(pretrained) == provenance['sha256'], 'Bundled pretrained weights are missing/corrupt'
    SegmentationTrainConfig(dataset_dir='unused', lr=1e-4, lr_encoder=1.5e-4, multi_scale=False,
                            augmentation_backend='torchvision', lr_scheduler='step', lr_scheduler_kwargs={'lr_drop': 100})
    protocol = make_plan(data, out)
    report['protocol_hash'] = protocol['protocol_hash']
    json_write(out / 'doctor.json', report)
    print(json.dumps(report, indent=2))
    print('Doctor passed. Run smoke before the long experiment.')


def configured_engine(a, cells, seed, final=False):
    data, out = paths(a)
    protocol = make_plan(data, out)
    import config as C
    import draft_engine as E
    C.SEED = int(seed)
    C.DATA_ROOT = data
    C.WORK = out / 'jobs' / f'c{cells:04d}_s{seed}'
    C.STORE_BASE = out / ('shared_final' if final else 'shared_trainvalid')
    C.NUM_WORKERS = a.workers
    C.TRAIN_SOURCES = modality_weights(TRAIN_SOURCE_NAMES)
    C.TEST_SOURCES = list(CROSS_TEST_SOURCES)
    args = SimpleNamespace(data=data, work=C.WORK, store=C.STORE_BASE, train=None, test=None, scope='all',
                           run=f'c{cells:04d}_s{seed}')
    sel = E.Sel(args)
    train_ids = {(r['source'], r['name']) for r in load_subset(out, cells)}
    original_read = E.read_splits

    train_set = set(TRAIN_SOURCE_NAMES)
    excluded_set = set(EXCLUDED_SOURCES)

    def guarded_read(path):
        rs = original_read(path)
        if final:
            return [r for r in rs if r['source'] not in excluded_set]
        return [r for r in rs if r['source'] in train_set and r['split'] in ('train', 'valid')]

    E.read_splits = guarded_read
    original_signature = E.store_signature

    def store_signature(selection, source):
        value = original_signature(selection, source)
        value['learning_curve_store_scope'] = 'final' if final else 'trainvalid_only'
        value['learning_curve_splits_sha256'] = protocol['splits_sha256']
        return value

    E.store_signature = store_signature

    def roles(selection):
        result = {}
        for source in sorted(selection.train):
            fs = E.load_fields(selection, source)
            tr = [f for f in fs if f['split'] == 'train' and (source, f['name']) in train_ids]
            va = [f for f in fs if f['split'] == 'valid']
            va = sorted(va, key=lambda f: f['name'])
            n_all = len(va)
            va = [va[i] for i in E.evenly(n_all, C.MAX_VALID_FIELDS_PER_SOURCE)]
            assert tr, f'No selected training field for {source}'
            assert len(tr) == sum(s == source for s, n in train_ids), f'Missing/invalid input fields for {source}'
            # Unselected annotation masks must not influence a small-data run's empty-field scale.
            import numpy as np
            diameters = [f['diameter'] for f in tr if f['n_cells'] > 0]
            fallback = float(np.median(diameters)) if diameters else 30.0
            tr = [dict(f, diameter=fallback, diameter_from='selected_train_median') if f['n_cells'] == 0 else f for f in tr]
            result[source] = dict(train=tr, valid=va, test=[f for f in fs if f['split'] == 'test'],
                                  n_valid_all=n_all, valid_from='fixed original spaCR validation split')
        return result

    E.field_roles = roles
    original_settings = E.dataset_settings

    def settings(selection):
        value = original_settings(selection)
        value['learning_curve'] = dict(protocol_hash=protocol['protocol_hash'], cells=cells,
                                       manifest_sha256=protocol['manifests'][str(cells)],
                                       source_weights=C.TRAIN_SOURCES)
        return value

    E.dataset_settings = settings
    return E, C, sel, protocol


def update_audit_callback(directory):
    import torch
    from pytorch_lightning import Callback

    class Audit(Callback):
        def __init__(self):
            self.actual = 0
            self.hooks = []
            self.start = time.perf_counter()

        def on_fit_start(self, trainer, module):
            self.start_step = int(trainer.global_step)
            for opt in trainer.optimizers:
                self.hooks.append(opt.register_step_post_hook(lambda *args: self.count()))
            json_write(directory / 'optimizer_groups.json', [
                [dict(lr=g['lr'], weight_decay=g.get('weight_decay'), parameters=sum(p.numel() for p in g['params']))
                 for g in opt.param_groups] for opt in trainer.optimizers])
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

        def count(self):
            self.actual += 1

        def on_train_epoch_end(self, trainer, module):
            record = dict(epoch=int(trainer.current_epoch), global_step=int(trainer.global_step),
                          actual_optimizer_steps_since_start=self.actual,
                          attempted_steps_since_start=int(trainer.global_step) - self.start_step,
                          seconds_since_start=time.perf_counter() - self.start,
                          learning_rates=[[float(g['lr']) for g in opt.param_groups] for opt in trainer.optimizers],
                          peak_gpu_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0)
            with (directory / 'update_audit.jsonl').open('a', encoding='utf8') as f:
                f.write(json.dumps(record) + '\n')

        def on_fit_end(self, trainer, module):
            for hook in self.hooks:
                hook.remove()

    return Audit()


def train_one(a):
    setup_caches()
    if a.gpu is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(a.gpu)
    E, C, sel, protocol = configured_engine(a, a.cells, a.seed)
    assert versions()['rfdetr'] == C.RFDETR_VERSION, 'Run setup first; exact rfdetr 1.11.2 is required'
    import torch
    import cv2
    cv2.setNumThreads(1)
    assert torch.cuda.is_available(), 'CUDA GPU not available; this is not a CPU training package'
    batch = a.batch
    accum = a.accum
    assert batch * accum == 16, 'Keep batch * accumulation = 16 across all official runs'
    ds = E.ensure_dataset(sel)
    directory = sel.run_dir
    if a.smoke:
        directory = directory.parent / (directory.name + f'_smoke_b{batch}_a{accum}_w{a.workers}')
    directory.mkdir(parents=True, exist_ok=True)
    spec = dict(protocol_hash=protocol['protocol_hash'], cells=a.cells, seed=a.seed,
                manifest_sha256=protocol['manifests'][str(a.cells)], batch=batch, accum=accum,
                workers=a.workers, epochs=2 if a.smoke else 100, crop=C.TILE, lr=1e-4, lr_encoder=1.5e-4, smoke=a.smoke)
    spec_path = directory / 'experiment.json'
    if spec_path.exists():
        assert json.loads(spec_path.read_text(encoding='utf8')) == spec, 'Existing experiment settings differ; use another output folder'
    json_write(spec_path, spec)
    if (directory / 'TRAINING_COMPLETE.json').exists():
        print('Already completed:', directory)
        return
    resume = directory / 'last.ckpt'
    if (directory / 'run_settings.json').exists() and not resume.exists():
        raise RuntimeError('An interrupted run has settings but no resumable last.ckpt. Preserve it and use a new --out.')
    data_dir = E.make_smoke_dataset(ds, directory / 'smoke_data') if a.smoke else ds
    table_path = data_dir / 'train/_cellpose_fields.json'
    table = json.loads(table_path.read_text())
    table.pop('visit_dir', None)
    json_write(table_path, table)
    E.install_patch(data_dir, sel.work, sel.store_base)
    E.preflight(data_dir)
    if not resume.exists():
        E.write_aug_preview(sel, ds, directory)
    table['visit_dir'] = str(directory / 'sample_visits')
    json_write(table_path, table)
    from rfdetr import RFDETRSegLarge
    import rfdetr.training as RT
    build_trainer = RT.build_trainer

    def audited_trainer(*args, **kwargs):
        trainer = build_trainer(*args, **kwargs)
        trainer.callbacks.append(update_audit_callback(directory))
        return trainer

    RT.build_trainer = audited_trainer
    E._PATCH_CALLS.update(train=0, val=0, backend=None)
    pretrained = HERE / 'pretrained/rf-detr-seg-large.pt'
    weights_info = json.loads((pretrained.parent / 'provenance.json').read_text(encoding='utf8'))
    assert hash_file(pretrained) == weights_info['sha256'], 'Pretrained checkpoint changed'
    model = RFDETRSegLarge(resolution=C.TILE, device='cuda', pretrain_weights=str(pretrained))
    kwargs = dict(dataset_dir=str(data_dir), output_dir=str(directory), epochs=spec['epochs'], batch_size=batch,
                  grad_accum_steps=accum, lr=1e-4, lr_encoder=1.5e-4, lr_scheduler='step',
                  lr_scheduler_kwargs={'lr_drop': 100}, multi_scale=False, augmentation_backend='torchvision',
                  num_workers=a.workers, seed=a.seed, device='cuda', tensorboard=True, run_test=False,
                  early_stopping=False, progress_bar='tqdm' if sys.stdout.isatty() else None,
                  notes=dict(protocol_hash=protocol['protocol_hash'], cells=a.cells, seed=a.seed,
                             cross_test_used_for_training_or_selection=False, psc_used_for_training_or_selection=False))
    if resume.exists():
        kwargs['resume'] = str(resume)
    settings = dict(spec=spec, versions=versions(), training_kwargs=kwargs, selection=dict(train=sel.train, test=sel.test),
                    config={k: str(getattr(C, k)) for k in dir(C) if k.isupper()}, started=time.time())
    json_write(directory / ('run_settings_resume.json' if resume.exists() else 'run_settings.json'), settings)
    start = time.perf_counter()
    model.train(**kwargs)
    assert E._PATCH_CALLS['train'] and E._PATCH_CALLS['val'], 'Custom transforms were not used'
    best = directory / 'checkpoint_best_total.pth'
    assert best.is_file(), 'No best checkpoint was written'
    completion = dict(seconds=time.perf_counter() - start, best_sha256=hash_file(best), experiment=spec,
                      custom_transforms=E._PATCH_CALLS)
    json_write(directory / 'TRAINING_COMPLETE.json', completion)
    print('Completed', directory, flush=True)


def hash_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(2 ** 20), b''):
            h.update(chunk)
    return h.hexdigest()


def sequential(a, seeds):
    data, out = paths(a)
    make_plan(data, out)
    for seed in seeds:
        for c in a.cell_levels:
            common = ['--data', str(data), '--out', str(out), '--cells', str(c), '--seed', str(seed),
                      '--workers', str(a.workers), '--batch', str(a.batch), '--accum', str(a.accum)]
            if a.gpu is not None:
                common += ['--gpu', a.gpu]
            subprocess.run([sys.executable, str(HERE / 'learning_curve.py'), 'train', *common], check=True)
            subprocess.run([sys.executable, str(HERE / 'learning_curve.py'), 'dev', *common], check=True)
            eval_common = ['--data', str(data), '--out', str(out), '--cells', str(c), '--seed', str(seed),
                           '--workers', str(a.workers)]
            if a.gpu is not None:
                eval_common += ['--gpu', a.gpu]
            subprocess.run([sys.executable, str(HERE / 'learning_curve.py'), 'final', '--confirm-final-protocol', *eval_common], check=True)
    subprocess.run([sys.executable, str(HERE / 'learning_curve.py'), 'report', '--out', str(out)], check=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    for name in ['plan', 'doctor', 'prepare', 'smoke', 'train', 'first-pass', 'all-seeds', 'dev', 'final', 'report', 'verify-data']:
        q = sub.add_parser(name)
        q.add_argument('--data', type=Path)
        q.add_argument('--out', type=Path)
        q.add_argument('--cells', type=int, choices=CELL_LEVELS, default=800)
        q.add_argument('--seed', type=int, default=0)
        q.add_argument('--cell-levels', nargs='+', type=int, choices=CELL_LEVELS, default=list(CELL_LEVELS))
        q.add_argument('--workers', type=int, default=0 if os.name == 'nt' else 4)
        q.add_argument('--batch', type=int, default=4)
        q.add_argument('--accum', type=int, default=4)
        q.add_argument('--gpu', default=None, help='One GPU. When omitted the first already-visible CUDA GPU is used.')
        q.add_argument('--confirm-final-protocol', action='store_true', help='Open held-out test fields only after freezing decisions')
        q.add_argument('--full-in-domain-test', action='store_true', help='Also evaluate all 2197 held-out same-source test fields (expensive)')
    return p


def main():
    a = parser().parse_args()
    if a.command == 'report':
        from lc_report import report
        report(paths(a)[1])
        return
    if a.command == 'doctor':
        doctor(a)
        return
    data, out = paths(a)
    if a.command == 'verify-data':
        manifest = json.loads((HERE / 'data_manifest.json').read_text(encoding='utf8'))
        for i, r in enumerate(manifest['files'], 1):
            path = data / r['path']
            assert path.is_file() and path.stat().st_size == r['size'], str(path)
            h = hashlib.sha256() if r['kind'] == 'sha256' else hashlib.sha1()
            if r['kind'] == 'git_blob_sha1':
                h.update(f"blob {r['size']}\0".encode())
            with path.open('rb') as f:
                for chunk in iter(lambda: f.read(2 ** 20), b''):
                    h.update(chunk)
            assert h.hexdigest() == r['hash'], str(path)
            if i % 5000 == 0:
                print('Verified', i, flush=True)
        print('All official dataset files verified.')
        return
    protocol = make_plan(data, out)
    if a.command == 'plan':
        print(json.dumps(protocol, indent=2))
        return
    if a.command in ('first-pass', 'all-seeds'):
        sequential(a, [0] if a.command == 'first-pass' else [0, 1, 2])
        return
    if a.command in ('dev', 'final'):
        if a.command == 'final' and not a.confirm_final_protocol:
            raise SystemExit('Held-out evaluation requires --confirm-final-protocol. Do not tune parameters using these results.')
        setup_caches()
        if a.gpu is not None:
            os.environ['CUDA_VISIBLE_DEVICES'] = str(a.gpu)
        from lc_evaluate import evaluate
        evaluate(a, final=a.command == 'final')
        return
    if a.command == 'prepare':
        E, C, sel, _ = configured_engine(a, a.cells, a.seed)
        print(E.ensure_dataset(sel))
        return
    a.smoke = a.command == 'smoke'
    train_one(a)


if __name__ == '__main__':
    main()
