"""E3. Synerise Category-100 reruns with one common internal validation protocol."""
import argparse
import copy
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DATA = Path(os.environ.get('SM_DATA', REPO / 'inputs')).expanduser().resolve()
INPUT = DATA / 'synerise'
ORIGIN = REPO / 'vendor/e3/synerise_adapter_v10_ema_pos20'
sys.path.insert(0, str(ORIGIN.parent))
from synerise_adapter_v10_ema_pos20 import pretrain_finetune as legacy
from synerise_adapter_v10_ema_pos20.targets import SparseMultiLabelTargets

STOP = False


def interrupt(*_):
    global STOP
    STOP = True
    print('Will exit after committing current epoch', flush=True)


def check(value, msg):
    if not value:
        raise RuntimeError(msg)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for b in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def dump(path, obj):
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    if path.suffix == '.pt':
        torch.save(obj, temporary)
    elif path.suffix == '.npz':
        with temporary.open('wb') as stream:
            np.savez(stream, **obj)
    else:
        temporary.write_text(json.dumps(obj, indent=2, allow_nan=False))
    os.replace(temporary, path)


def read_split(seed):
    source = INPUT / 'seeds' / str(seed)
    proto = source/'prototypes'
    audit = json.loads((source/'data_isolation_audit.json').read_text())
    sidecar = json.loads((proto/'summary.json').read_text())
    with np.load(source/'pretrain_split.npz', allow_pickle=False) as f:
        train, inner = f['train_indices'], f['val_indices']
        check(int(f['seed']) == seed and int(f['num_users']) == 1000000, 'split metadata')
    expected = np.random.default_rng(seed + 17).permutation(1000000)
    check(np.array_equal(train, expected[100000:]) and np.array_equal(inner, expected[:100000]),
          'recomputed training users differ')
    tr = legacy._indices_hash(train)
    va = legacy._indices_hash(inner)
    check(tr == audit['pretrain_train_indices_sha256'] == sidecar['fit_indices_sha256'] and
          va == audit['pretrain_val_indices_sha256'] and sidecar['fit_pool_users'] == 900000 and
          sidecar['official_validation_targets_used'] is False, 'threshold fit did not use the same train subset')
    return train, inner, proto, dict(train_sha256=tr, inner_sha256=va, seed=seed,
                                    thresholds_sha256=digest(proto/'thresholds.json'),
                                    threshold_fit_users=sidecar['fit_users'])


class TemporalBlock(nn.Module):
    """Nearly parameter matched to the original two-layer numeric sketch MLP."""
    def __init__(self, dropout):
        super().__init__()
        self.gru = nn.GRU(26, 124, batch_first=True)
        self.output = nn.Sequential(nn.Dropout(dropout), nn.Linear(124, 192), nn.GELU(),
                                    nn.Dropout(dropout), nn.LayerNorm(192))

    def forward(self, rows):
        _, hidden = self.gru(rows)
        return self.output(hidden[-1])


class SequenceMatch(legacy.SyneriseScaleMatch):
    def __init__(self, cfg, manifest, embeddings):
        super().__init__(cfg, manifest, embeddings)
        self.macro_numeric_to_model = TemporalBlock(cfg['model']['dropout'])

    def _macro_numeric_sketch(self, batch, reference):
        cat = (batch['macro_cat'].float() / self.macro_cat_denominator).clamp(0, 1)
        # The same five ordered 28-day buckets. No extra semantic/difference fields.
        return torch.cat([batch['macro_dense'].float(), cat], dim=-1)


def target_array(targets, idx):
    # Sparse train labels. Only train rows are passed when computing class priors.
    n = np.diff(targets.indptr)
    users = np.repeat(np.arange(targets.num_users), n)
    allowed = np.zeros(targets.num_users, dtype=bool)
    allowed[idx] = True
    keep = allowed[users]
    counts = np.bincount(targets.indices[keep], minlength=100)
    return counts


def read_labels(targets, idx):
    # Efficient batched CSR to dense.
    n = targets.indptr[idx + 1] - targets.indptr[idx]
    ids = np.repeat(np.arange(len(idx)), n)
    pos = np.repeat(targets.indptr[idx] - (np.cumsum(n) - n), n) + np.arange(len(ids))
    labels = np.zeros((len(idx), 100), dtype=np.uint8)
    labels[ids, targets.indices[pos]] = 1
    return labels


def warm_features(dataset):
    """Sequential, once-per-process read. DataLoader children share the read-only pages."""
    def warm(item):
        if isinstance(item, dict):
            return {k: warm(v) for k, v in item.items()}
        if not isinstance(item, np.memmap):
            return item
        result = np.array(item, copy=True)
        result.setflags(write=False)
        return result

    started = time.monotonic()
    for key, value in list(vars(dataset).items()):
        if isinstance(value, (dict, np.memmap)):
            setattr(dataset, key, warm(value))
            print(f'cache {key} elapsed={time.monotonic()-started:.1f}s', flush=True)
    return dataset


class Events:
    def __init__(self, history, targets, idx, batch, shuffle, seed, crops):
        self.history = history
        self.targets = targets
        self.idx = idx
        self.batch = batch
        self.shuffle = shuffle
        self.seed = seed
        self.crops = crops

    def __len__(self):
        return math.ceil(len(self.idx) / self.batch)

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        users = rng.permutation(self.idx) if self.shuffle else self.idx
        for i in range(0, len(users), self.batch):
            idx = users[i:i+self.batch]
            examples = self.history.batch(idx, rng if self.crops else None)
            label = None if self.crops else torch.from_numpy(read_labels(self.targets, idx))
            yield idx, examples, label


class Meter:
    def __init__(self, loader, stage):
        self.loader = loader
        self.stage = stage

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        start = time.monotonic()
        for step, b in enumerate(self.loader, 1):
            if step == 1 or step % 500 == 0:
                print(f'{self.stage} {step}/{len(self)} elapsed={time.monotonic()-start:.1f}s', flush=True)
            yield b


class Experiment:
    def __init__(self, args):
        self.args = args
        self.seed, self.variant, self.out = args.seed, args.variant, args.out
        self.coles = args.variant == 'coles'
        self.device = torch.device('cpu' if args.cpu_check else 'cuda')
        if self.device.type == 'cuda':
            check(torch.cuda.device_count() == 1, 'E3 expects one visible GPU')
        self.amp = self.device.type == 'cuda'
        self.cfg = legacy.load_config(ORIGIN/'config_v4.yaml', INPUT / 'cache')
        self.cfg['experiment'].update(seed=args.seed, num_workers=0 if args.smoke else 4)
        self.root = Path(self.cfg['data']['output_root'])
        self.manifest = json.loads((self.root/'manifest.json').read_text())
        check(self.manifest['macro']['num_buckets'] == 5 and self.manifest['macro']['dense_dim'] == 24
              and self.manifest['anchor'] == '2022-11-10T00:00:00' and
              self.manifest['macro']['view_days'] == 140 and self.manifest['num_users'] == 1000000,
              'Unexpected cache protocol')
        self.clients = np.load(self.root/'clients.npy', mmap_mode='r')
        self.targets = SparseMultiLabelTargets(self.root/'labels/category_train.npz')
        self.train, self.inner, self.proto, audit = read_split(args.seed)
        self.batch = 128 if self.coles else 256
        if args.cpu_check:
            self.batch = 8
        if self.coles:
            from ebes_adapter import History, CoLES, CFG, CONFIG
            self.history = History(self.clients, args.smoke)
            self.model_cls = CoLES
            self.coles_optim = CFG['optimizer']['params']
            audit['ebes_config_sha256'] = digest(CONFIG)
        if args.smoke:
            if self.coles:
                tr = np.isin(self.history.indices, self.train)
                self.train, self.inner = self.history.indices[tr], self.history.indices[~tr]
            self.train = self.train[:2*self.batch]
            self.inner = self.inner[:max(32, self.batch)]
        self.counts = target_array(self.targets, self.train)
        self.base = None
        audit.update(variant=args.variant, smoke=args.smoke, train_users=len(self.train),
                     internal_users=len(self.inner), train_counts=self.counts.tolist(),
                     batch_size=self.batch, anchor=self.manifest['anchor'],
                     train_labels_sha256=digest(self.root/'labels/category_train.npz'),
                     config_sha256=digest(ORIGIN/'config_v4.yaml'),
                     selection='max internal macro ROC on EMA from epoch 2, unaveraged at epoch 1, earliest tie',
                     official_validation='post-selection only; same users, later targets',
                     train_source='official training endpoints only',
                     source={str(f.relative_to(REPO)): digest(f) for f in list(HERE.glob('*.py')) +
                             list(ORIGIN.parent.rglob('*.py'))})
        self.audit = audit
        self.key = hashlib.sha256(json.dumps(audit, sort_keys=True).encode()).hexdigest()
        dest = self.out / 'protocol.json'
        if dest.exists():
            check(json.loads(dest.read_text()) == audit, 'Changed protocol or source, use a new output folder')
        else:
            dump(dest, audit)
        print('E3', self.variant, self.seed, 'train/inner', len(self.train), len(self.inner),
              'device', self.device, 'batch', self.batch, flush=True)

    def model(self):
        if self.coles:
            return self.model_cls().to(self.device)
        embeddings = legacy._load_prototype_embeddings(Path(self.cfg['pretraining']['reuse_prototype_embeddings']))
        cls = SequenceMatch if self.variant == 'sequence' else legacy.SyneriseScaleMatch
        return cls(self.cfg, self.manifest, embeddings).to(self.device)

    def loader(self, users, pt, train, epoch, final=False):
        split = 'validation' if final else 'train'
        seed = self.seed * 1000 + epoch + int(pt) * 100 + int(train) * 200
        if self.coles:
            targets = self.targets
            if final:
                targets = SparseMultiLabelTargets(self.root/'labels/category_validation.npz')
                check(np.array_equal(targets.candidate_values, self.targets.candidate_values), 'category order')
            loader = Events(self.history, targets, users, self.batch, train, seed, pt)
        else:
            if self.args.smoke:
                dataset = legacy.SyneriseScaleDataset(self.root, 'category', split, users, self.proto)
            else:
                if self.base is None:
                    # No classification targets beyond the training period are opened here.
                    ds = legacy.SyneriseScaleDataset(self.root, 'category', 'train', self.train, self.proto)
                    self.base = warm_features(ds)
                dataset = copy.copy(self.base)
                dataset.indices = users
                if final:
                    dataset.targets = SparseMultiLabelTargets(self.root/'labels/category_validation.npz')
            check(dataset.semantic_prototypes is not None, 'missing fitted prototypes')
            check(np.array_equal(dataset.targets.candidate_values, self.targets.candidate_values), 'category order')
            loader = torch.utils.data.DataLoader(
                dataset, batch_size=self.batch, shuffle=train,
                num_workers=self.cfg['experiment']['num_workers'], pin_memory=self.amp,
                multiprocessing_context='fork' if self.cfg['experiment']['num_workers'] else None,
                collate_fn=legacy.synerise_collate_fn, generator=torch.Generator().manual_seed(seed))
        return Meter(loader, ('PT' if pt else 'FT') + (' train' if train else ' eval') + str(epoch))

    @torch.no_grad()
    def predict(self, model, users, epoch, final=False):
        loader = self.loader(users, False, False, epoch, final)
        model.eval()
        y = np.empty((len(users), 100), 'u1')
        p = np.empty((len(users), 100), 'f4')
        n = 0
        for b in loader:
            if self.coles:
                idx, examples, truth = b
                features = examples.to(self.device)
            else:
                idx, truth = b['user_idx'].numpy(), b['label']
                features = legacy._move_batch({k:v for k,v in b.items() if k != 'label'}, self.device)
            end = n + len(idx)
            check(np.array_equal(idx, users[n:end]), 'evaluation user alignment')
            with torch.amp.autocast('cuda', enabled=self.amp):
                pred = model(features)
                logits = pred if self.coles else pred['logits']
            p[n:end] = logits.float().sigmoid().cpu().numpy()
            y[n:end] = truth.numpy()
            n = end
        check(n == len(users) and np.isfinite(p).all(), 'incomplete or nonfinite predictions')
        return y, p

    def coles_epoch(self, model, loader, pt, opt, scheduler, scaler, criterion, ema):
        train = opt is not None
        model.train(train)
        loss_sum = 0.
        with torch.set_grad_enabled(train):
            for _, b, y in loader:
                b = b.to(self.device)
                if train:
                    opt.zero_grad(set_to_none=True)
                with torch.amp.autocast('cuda', enabled=self.amp):
                    loss = model.pretrain(b) if pt else criterion(model(b), y.to(self.device).float())
                if train:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.)
                    scaler.step(opt)
                    scaler.update()
                    if scheduler is not None:
                        scheduler.step()
                    if ema is not None:
                        ema.update_parameters(model)
                loss_sum += loss.item()
        return {'loss': loss_sum / len(loader)}

    def fit(self, pt, initial=None):
        stage = 'pretraining' if pt else 'training'
        cfg = self.cfg[stage]
        steps = math.ceil(len(self.train) / self.batch)
        legacy.seed_everything(self.seed + int(not pt) * 100)
        model = self.model()
        count = torch.as_tensor(self.counts, device=self.device)
        criterion = ema = None
        if not pt:
            model.load_state_dict(initial, strict=True)
            model.initialize_label_prior(count, len(self.train))
            criterion = legacy.build_loss(self.cfg, positive_counts=count, num_users=len(self.train)).to(self.device)
            ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.999)).to(self.device)
        if self.coles:
            opt = torch.optim.Adam(model.parameters(), **self.coles_optim)
            scheduler = None
        else:
            opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
            scheduler = legacy._build_scheduler(cfg, opt, steps)
        scaler = torch.amp.GradScaler('cuda', enabled=self.amp)
        epochs = 1 if self.args.smoke else int(cfg['epochs'])
        epoch, wait, history, best, selected, winner = 0, 0, [], -math.inf, None, None
        path = self.out / (stage + '_last.pt')
        if path.exists() and not self.args.smoke:
            ck = torch.load(path, map_location='cpu', weights_only=False)
            check(ck['key'] == self.key and ck['stage'] == stage, 'checkpoint protocol mismatch')
            model.load_state_dict(ck['model'])
            opt.load_state_dict(ck['optimizer'])
            if ema is not None:
                ema.load_state_dict(ck['ema'])
            if scheduler is not None:
                scheduler.load_state_dict(ck['scheduler'])
            scaler.load_state_dict(ck['scaler'])
            epoch, wait, best = ck['epoch'], ck['wait'], ck['best']
            history, selected, winner = ck['history'], ck['selected'], ck['winner']
            del ck
            print('resumed', stage, epoch, flush=True)
        while epoch < epochs and (pt or wait < cfg['early_stopping_patience']):
            epoch += 1
            start = time.monotonic()
            # Epoch-local RNG restores both the shuffling order and dropout/masks on handoff.
            legacy.seed_everything(self.seed * 10000 + (1000 if pt else 2000) + epoch)
            train = self.loader(self.train, pt, True, epoch)
            active_ema = ema if epoch >= 2 else None
            if self.coles:
                summary = self.coles_epoch(model, train, pt, opt, scheduler, scaler, criterion, active_ema)
            elif pt:
                summary = legacy._pretrain_epoch(model, train, opt, scheduler, scaler, self.device, cfg,
                                                 self.amp, 0, True)
            else:
                summary = legacy._finetune_epoch(model, train, criterion, opt, scheduler, scaler, self.device,
                                                 cfg, self.amp, 0, epoch, ema, 2)
            check(math.isfinite(summary['loss']), 'nonfinite train loss')
            candidate = active_ema.module if active_ema is not None else model
            if pt:
                val = self.loader(self.inner, True, False, epoch)
                if self.coles:
                    internal = self.coles_epoch(model, val, True, None, None, scaler, None, None)
                else:
                    internal = legacy._pretrain_epoch(model, val, None, None, scaler, self.device,
                                                      cfg, self.amp, 0, False)
                score = -internal['loss']
            else:
                y, p = self.predict(candidate, self.inner, epoch)
                internal = summarize(y, p, self.args.smoke)[0]
                score = internal['roc'] if internal['roc'] is not None else 0.
            check(math.isfinite(score), 'nonfinite internal score')
            if score > best:
                selected, best, wait = epoch, score, 0
                winner = {k: v.detach().cpu().clone() for k, v in candidate.state_dict().items()}
            else:
                wait += 1
            step = dict(stage=stage, epoch=epoch, train=summary, internal=internal, best_epoch=selected,
                        seconds=round(time.monotonic()-start, 3), peak_MiB=self.peak())
            history.append(step)
            print(json.dumps(step), flush=True)
            if not self.args.smoke:
                dump(path, dict(stage=stage, epoch=epoch, key=self.key, wait=wait, best=best, selected=selected,
                                winner=winner, model=model.state_dict(), optimizer=opt.state_dict(),
                                scheduler=scheduler.state_dict() if scheduler else None, scaler=scaler.state_dict(),
                                ema=ema.state_dict() if ema else None, history=history))
                dump(self.out / (stage + '_history.json'), history)
            if STOP:
                raise SystemExit(75)
        return selected, winner

    def peak(self):
        return int(torch.cuda.max_memory_reserved() / 2**20) if self.amp else 0

    def run(self):
        start = time.monotonic()
        pt_epoch, initial = self.fit(True)
        ft_epoch, winner = self.fit(False, initial)
        del initial
        gc.collect()
        model = self.model()
        model.load_state_dict(winner, strict=True)
        params = sum(t.numel() for t in model.parameters())
        numeric = None if self.coles else sum(t.numel() for t in model.macro_numeric_to_model.parameters())
        report = dict(seed=self.seed, variant=self.variant, selected_epoch=ft_epoch, pretrain_epoch=pt_epoch,
                      params=params, macro_numeric_params=numeric, key=self.key, batch_size=self.batch,
                      peak_MiB=self.peak(), smoke=self.args.smoke)
        if self.args.smoke:
            report.update(complete=True, official_validation_read=False, seconds=time.monotonic()-start)
            dump(self.out/'smoke.json', report)
            print('SMOKE', json.dumps(report), flush=True)
            return
        # An interrupted final evaluation may repeat, always from the exact same committed winner.
        dump(self.out/'best.pt', dict(key=self.key, model=winner, selected_epoch=ft_epoch))
        y, prob = self.predict(model, np.arange(len(self.clients)), ft_epoch, final=True)
        check(y.shape == (1000000, 100), 'official evaluation incomplete')
        full, per_class = summarize(y, prob, False)
        volume = self.history_volume()
        grouped = stratify(self.counts, volume, self.train, y, prob, per_class)
        dump(self.out/'subgroups.json', grouped)
        dest = self.out/'test_predictions.npz'
        dump(dest, dict(client_id=np.asarray(self.clients), labels=y, predictions=prob, history_events=volume,
                        train_counts=self.counts, category=self.targets.candidate_values))
        report.update(complete=True, test_rows=len(self.clients), predictions=str(dest),
                      predictions_sha256=digest(dest), elapsed=time.monotonic()-start, peak_MiB=self.peak(),
                      metrics=dict(test_pr_auc_macro=full['ap'], test_roc_auc_macro=full['roc']),
                      evaluable_labels=full['labels'], train_sha256=self.audit['train_sha256'],
                      inner_sha256=self.audit['inner_sha256'])
        dump(self.out/'result.json', report)
        print('COMPLETE', json.dumps(report), flush=True)

    def history_volume(self):
        path = self.root / 'scales/macro_base_dense.npy'
        check(self.manifest['dense_feature_names'][0] == 'log_total_events', 'unexpected first statistic')
        macro = np.load(path, mmap_mode='r')
        return np.rint(np.expm1(macro[:, :, 0].astype('f8'))).sum(1).astype('i4')


def summarize(y, p, allow_empty):
    out = []
    for j in range(y.shape[1]):
        target = y[:, j]
        positive = int(target.sum())
        row = dict(label=j, positives=positive, prevalence=positive / max(1, len(y)), ap=None, roc=None)
        if 0 < positive < len(y):
            row.update(ap=float(average_precision_score(target, p[:, j])),
                       roc=float(roc_auc_score(target, p[:, j])))
        out.append(row)
    summary = average(out)
    check(summary['labels'] > 0 or allow_empty, 'no evaluable labels')
    return summary, out


def average(items):
    ok = [r for r in items if r['ap'] is not None]
    return dict(labels=len(ok), unavailable=[r['label'] for r in items if r['ap'] is None],
                ap=float(np.mean([r['ap'] for r in ok])) if ok else None,
                roc=float(np.mean([r['roc'] for r in ok])) if ok else None)


def stratify(counts, volume, train, y, p, rows):
    rank = np.argsort(counts, kind='stable')
    cuts = np.quantile(volume[train], [1/3, 2/3], method='higher')
    out = dict(train_counts=counts.tolist(), label_rows=rows, frequency={}, history={},
               history_cuts=cuts.tolist())
    for name, group in zip(('rare', 'middle', 'common'), np.split(rank, [33, 67])):
        pick = [rows[j] for j in group]
        out['frequency'][name] = dict(label_ids=group.tolist(), users=len(y), **average(pick))
    buckets = np.searchsorted(cuts, volume, side='left')
    for i, name in enumerate(('low', 'middle', 'high')):
        keep = buckets == i
        summary, per_class = summarize(y[keep], p[keep], True)
        out['history'][name] = dict(users=int(keep.sum()), label_rows=per_class, **summary)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', choices=('full','sequence','coles'), required=True)
    ap.add_argument('--seed', type=int, choices=range(42,46), required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--cpu-check', action='store_true', help='Small real minibatch, no official targets')
    args = ap.parse_args()
    args.smoke = args.smoke or args.cpu_check
    args.out = args.out.resolve()
    check(not args.out.is_relative_to(DATA) and not args.out.is_relative_to(ORIGIN.parent),
          'Use a separate output folder outside SM_DATA and vendor/e3')
    args.out.mkdir(parents=True, exist_ok=True)
    if args.cpu_check:
        torch.set_num_threads(2)
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGUSR1, interrupt)
    Experiment(args).run()


if __name__ == '__main__':
    main()
