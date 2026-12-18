"""Select only files used by the standalone Synerise training/evaluation protocol."""
import os
from pathlib import Path


def items():
    workspace = Path(os.environ.get('SM_SOURCE', Path(__file__).resolve().parents[2])).expanduser().resolve()
    data = workspace / 'datasets/Synerise_UBM_ScaleMatch_cache_v4_resolution_5_20_64'
    model = workspace / 'Campaign_Forecasting/synerise_adapter_v10_ema_pos20'
    ebes = Path(os.environ.get('SM_EBES', workspace.parent / 'public_video_dataset/000MBD/EBES')).expanduser().resolve()
    for name in ['manifest.json', 'clients.npy', 'labels/category_train.npz',
                 'labels/category_validation.npz', 'semantic_prototypes/prototype_embeddings.npz']:
        yield data / name, 'synerise/cache/' + name
    for name in ('macro_base_dense', 'macro_cat', 'macro_semantic', 'macro_semantic_mask',
                 'meso_dense', 'meso_cat', 'meso_semantic', 'meso_semantic_mask',
                 'micro_offsets', 'micro_event_type', 'micro_entity_hash', 'micro_category',
                 'micro_price', 'micro_semantic', 'micro_semantic_mask', 'micro_delta_hours',
                 'micro_hour', 'micro_day_of_week'):
        yield data / 'scales' / (name + '.npy'), f'synerise/cache/scales/{name}.npy'
    base = 'synerise_category_100_v10_ema_pos20'
    for seed in (42, 43, 44, 45):
        run = (model / 'runs' / base / 'seed_42_20260728_144125' if seed == 42
               else model / 'runs_seed_sweep' / f'{base}_seed{seed}')
        for name in ('data_isolation_audit.json', 'pretrain_split.npz'):
            yield run / name, f'synerise/seeds/{seed}/{name}'
        for name in ('summary.json', 'thresholds.json', 'macro_soft.npy', 'macro_mask.npy',
                     'meso_soft.npy', 'meso_mask.npy'):
            yield run / 'pretrain_artifacts/semantic_prototypes' / name, f'synerise/seeds/{seed}/prototypes/{name}'
    parquet, = (ebes / 'data/synerise-category-100-coles/official/preprocessed/train').glob('*.parquet')
    yield parquet, 'synerise/ebes/train.parquet'
