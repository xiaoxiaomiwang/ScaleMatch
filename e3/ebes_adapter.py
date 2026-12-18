"""Original EBES multimodal CoLES encoder/loss, on the common Synerise client order.

Only pre-anchor, label-free columns from the EBES training features are read.
The vectorized collator follows the EBES crop and feature conventions.
"""
import os
from pathlib import Path
from types import ModuleType
import sys
import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
import yaml

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / 'vendor/e3/EBES'
HISTORY = Path(os.environ.get('SM_DATA', REPO / 'inputs')).expanduser().resolve() / 'synerise/ebes/train.parquet'
CONFIG = ROOT / 'config.yaml'
# Isolated import paths avoid executing EBES's entire optional tuning/metrics stack.
for sub in ('', 'data', 'model', 'losses'):
    name = '_e3_ebes' + ('.' + sub if sub else '')
    pkg = ModuleType(name)
    pkg.__path__ = [str(ROOT / 'ebes' / sub)]
    sys.modules.setdefault(name, pkg)
from _e3_ebes.model.multimodal_coles import MultiModalCoLESEncoder
from _e3_ebes.data.multimodal_loading import MultiModalBatch
from _e3_ebes.types import Batch
from _e3_ebes.losses.contrastive import HardNegativePairSelector, ContrastiveLoss

CFG = yaml.safe_load(CONFIG.read_text())
CATS = CFG['model_params']['trx_cat_cardinalities']
COLUMNS = ['client_id', 'commerce_event_time', 'commerce_price', 'page_event_time',
           'search_event_time', 'page_url', 'search_query'] + ['commerce_' + k for k in CATS]


class CoLES(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = MultiModalCoLESEncoder(**CFG['model']['encoder']['params'])
        self.head = nn.Linear(self.encoder.output_dim, 100)
        params = CFG['unsupervised_loss']['params']
        self.objective = ContrastiveLoss(params['margin'], HardNegativePairSelector(params['neg_count']))

    def forward(self, batch):
        return self.head(self.encoder(batch))

    def pretrain(self, batch):
        features = self.encoder(batch)
        return self.objective(features.float(), batch.target)

    def initialize_label_prior(self, positive_counts, num_users):
        rate = (positive_counts.float() / num_users).clamp(1e-6, 1 - 1e-6)
        with torch.no_grad():
            self.head.bias.copy_(torch.logit(rate))


def load_table(smoke):
    only = HISTORY
    if smoke:
        return next(pq.ParquetFile(only).iter_batches(4096, columns=COLUMNS))
    return pq.read_table(only, columns=COLUMNS).combine_chunks()


def _np(a):
    return a.to_numpy(zero_copy_only=False)


def _time(values):
    return ((values - np.datetime64('2022-01-01')) / np.timedelta64(365, 'D')).astype('f4')


class History:
    """Three compact ragged arrays in the EBES physical order, with client-ID join."""
    def __init__(self, clients, smoke):
        data = load_table(smoke)
        get = (lambda k: data[k]) if smoke else (lambda k: data[k].chunk(0))
        ids = _np(get('client_id'))
        order = np.argsort(clients)
        pos = np.searchsorted(clients[order], ids)
        if (len(np.unique(ids)) != len(ids) or np.any(pos >= len(clients)) or
                not np.array_equal(clients[order[pos]], ids) or (not smoke and len(ids) != len(clients))):
            raise ValueError('EBES and ScaleMatch client sets differ')
        self.indices = order[pos]
        self.mapping = np.full(len(clients), -1, dtype=np.int64)
        self.mapping[self.indices] = np.arange(len(ids))
        self.limits = {}
        self.time = {}
        for tag, cap in [('commerce', 512), ('page', 512), ('search', 128)]:
            col = get(tag + '_event_time')
            offsets = _np(col.offsets).astype('i8')
            names = dict(commerce=['commerce_' + n for n in CATS] + ['commerce_price'],
                         page=['page_url'], search=['search_query'])[tag]
            for name in names:
                if not np.array_equal(offsets, _np(get(name).offsets)):
                    raise ValueError('Feature/time alignment failure ' + name)
            raw = _np(col.values)
            if np.isnat(raw).any():
                raise ValueError('Invalid event time')
            # Require time-ordered histories, then restrict before any crop.
            bad = np.flatnonzero(raw[1:] < raw[:-1]) + 1
            if len(np.setdiff1d(bad, offsets, assume_unique=False)):
                raise ValueError('Nonmonotonic history')
            end = np.datetime64('2022-11-10')
            first = end - np.timedelta64(140, 'D')
            def before(t):
                prefix = np.concatenate(([0], np.cumsum(raw < t, dtype=np.int64)))
                return np.diff(prefix[offsets])
            stop = offsets[:-1] + before(end)
            start = np.maximum(offsets[:-1] + before(first), stop - cap)
            self.limits[tag] = (start, stop)
            self.time[tag] = _time(raw)
        self.commerce = np.stack([_np(get('commerce_' + name).values) for name in CATS], axis=1)
        self.page = _np(get('page_url').values)[:, None]
        self.price = _np(get('commerce_price').values).astype('f4')
        self.price = np.sign(self.price) * np.log1p(np.abs(self.price))
        query = get('search_query').values
        if not np.all(np.diff(_np(query.offsets)) == 16):
            raise ValueError('Search code length')
        self.search = _np(query.values).reshape(-1, 16).astype('f4')
        for matrix, sizes in [(self.commerce, CATS), (self.page, CFG['model_params']['geo_cat_cardinalities'])]:
            if (matrix < 0).any() or np.any(np.amax(matrix, axis=0) >= list(sizes.values())):
                raise ValueError('EBES category out of bounds')

    def crop(self, tag, rows, rng=None, interval=None):
        starts, stops = (a[rows] for a in self.limits[tag])
        lengths = stops - starts
        if tag == 'commerce' and rng is not None:
            # Five contiguous commerce crops, following MultiModalRandomSlices.
            low = np.minimum(10, np.maximum(1, (0.8 * lengths).astype('i8')))
            hi = np.minimum(lengths, 100)
            kept = np.minimum(lengths, rng.integers(low, np.maximum(low + 1, hi)))
            starts += rng.integers(0, lengths - kept + 1)
            lengths = kept
        pad = np.maximum(lengths, 1)
        idx = starts[:, None] + np.minimum(np.arange(pad.max()), pad[:, None] - 1)
        idx[lengths == 0] = 0
        times = self.time[tag][idx]
        if interval is not None:
            lo, hi = interval
            keep = ((times >= lo[:, None]) & (times <= hi[:, None]) &
                    (np.arange(idx.shape[1]) < lengths[:, None]))
            lengths = keep.sum(axis=1)
            pad = np.maximum(lengths, 1)
            ii = np.argmax(keep, axis=1)[:, None] + np.minimum(np.arange(pad.max()), pad[:, None] - 1)
            idx = np.take_along_axis(idx, ii, axis=1)
            times = self.time[tag][idx]
        missing = lengths == 0
        times[missing] = 0
        time = torch.from_numpy(times.T.copy())
        if tag == 'search':
            emb = np.concatenate([self.search[idx], times[..., None]], axis=-1)
            emb[missing] = 0
            return torch.from_numpy(emb.transpose(1, 0, 2).copy()), time, torch.from_numpy(pad), torch.from_numpy((~missing).astype('f4'))
        cats = getattr(self, tag)[idx]
        cats[missing] = 0
        if tag == 'commerce':
            nums = np.stack([self.price[idx], times], axis=-1)
            nums[missing] = 0
        else:
            nums = times[..., None]
        seq = Batch(lengths=torch.from_numpy(pad), time=time,
                    cat_features=torch.tensor(cats.transpose(1, 0, 2), dtype=torch.long),
                    cat_features_names=list(CATS) if tag == 'commerce' else ['url'],
                    num_features=torch.from_numpy(nums.transpose(1, 0, 2).copy()),
                    num_features_names=['price', 'time'] if tag == 'commerce' else ['time'])
        return seq, torch.from_numpy((~missing).astype('f4')), (times[:, 0], times[:, -1])

    def batch(self, indices, rng):
        idx = np.asarray(indices, dtype='i8')
        if rng is not None:
            idx = np.repeat(idx, 5)
        rows = self.mapping[idx]
        if np.any(rows < 0):
            raise ValueError('Missing EBES user')
        trx, _, span = self.crop('commerce', rows, rng=rng)
        interval = span if rng is not None else None
        geo, present, _ = self.crop('page', rows, interval=interval)
        dialog, times, lengths, valid = self.crop('search', rows, interval=interval)
        return MultiModalBatch(trx=trx, geo=geo, dialog_embeddings=dialog, dialog_time=times,
                               dialog_lengths=lengths, geo_present=present, dialog_present=valid,
                               index=idx, target=torch.from_numpy(idx) if rng is not None else None)
