"""Small CPU-only check. A local socket is required to exchange DataLoader tensors."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import Experiment, legacy, warm_features


def check_cache():
    torch.set_num_threads(2)
    with TemporaryDirectory(prefix='e3-cache-test-') as td:
        args = SimpleNamespace(seed=42, variant='sequence', smoke=True, cpu_check=True, out=Path(td))
        exp = Experiment(args)
        ds = legacy.SyneriseScaleDataset(exp.root, 'category', 'train', np.arange(40), exp.proto)
        idx = np.arange(10, 34)
        expected = legacy.synerise_collate_fn([ds[i] for i in idx])
        for name, arr in vars(ds).copy().items():
            if isinstance(arr, np.memmap):
                setattr(ds, name, arr[:42])
        ds.micro_arrays = {k:v[:int(ds.micro_offsets[40])] for k,v in ds.micro_arrays.items()}
        ds.semantic_prototypes = {k:v[:42] for k,v in ds.semantic_prototypes.items()}
        exp.base = warm_features(ds)
        for arr in [exp.base.meso_dense, exp.base.micro_arrays['hour'], exp.base.semantic_prototypes['macro_proto_soft']]:
            assert not arr.flags.writeable and not isinstance(arr, np.memmap)
        exp.args.smoke = False
        exp.cfg['experiment']['num_workers'] = 2
        exp.batch = len(idx)
        both = []
        for us in (idx,idx[::-1]):
            probe = exp.loader(us, False, False, 1)
            probe.loader.timeout = 30
            both.append(next(iter(probe)))
        assert np.array_equal(exp.base.indices, np.arange(40))
        for key, value in expected.items():
            if torch.is_tensor(value):
                assert torch.equal(both[0][key], value), key
                assert torch.equal(both[1][key].flip(0), value), key
            else:
                assert both[0][key] == value and both[1][key][::-1] == value
        assert torch.isfinite(exp.model()(both[0])['logits']).all()
        print('PASS 24 users, forward/reverse alignment, 2 workers, shared read-only cache')


if __name__ == '__main__':
    check_cache()
