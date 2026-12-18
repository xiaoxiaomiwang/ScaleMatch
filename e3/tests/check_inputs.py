"""Check the transfer layout and all four splits without reading validation labels."""
from pathlib import Path
import sys
import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import INPUT, legacy, read_split, check
from ebes_adapter import COLUMNS, HISTORY


def main():
    root = INPUT / 'cache'
    check((root / 'labels/category_validation.npz').stat().st_size > 0, 'missing final labels')
    embeddings = legacy._load_prototype_embeddings(root / 'semantic_prototypes/prototype_embeddings.npz')
    check(embeddings['macro'].shape == (10, 1024) and embeddings['meso'].shape == (8, 1024),
          'incorrect prototype dimensions')
    table = pq.ParquetFile(HISTORY)
    check(table.metadata.num_rows == 1_000_000, 'EBES user count')
    check(not set(COLUMNS).difference(table.schema_arrow.names), 'EBES columns')
    for seed in range(42, 46):
        train, valid, proto, _ = read_split(seed)
        data = legacy.SyneriseScaleDataset(root, 'category', 'train', train, proto)
        check(data.semantic_prototypes is not None, 'missing prototypes')
        check(data.macro_dense.shape == (1_000_000, 5, 24), 'macro dimensions')
        check(data.meso_dense.shape == (1_000_000, 20, 76), 'meso dimensions')
        check(len(data.micro_offsets) == 1_000_001, 'offset shape')
        for key, array in data.micro_arrays.items():
            check(len(array) == data.micro_offsets[-1], 'micro shape ' + key)
        print(f'Seed {seed} OK. Train {len(train)}, internal validation {len(valid)}.')
    print('PASS. Four splits, features, embeddings and EBES schema validated.')


if __name__ == '__main__':
    main()
