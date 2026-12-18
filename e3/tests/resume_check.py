"""Small real CPU batches. Verify both checkpoints after moving the output tree."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import Experiment


def tiny(path):
    args = SimpleNamespace(seed=42, variant='sequence', smoke=True, cpu_check=True, out=path)
    model = Experiment(args)
    # Keep the smoke user subset. Enable checkpointing, but keep the small,
    # non-materializing loader instead of warming the entire 8 GiB cache.
    model.args.smoke = False
    model.cfg['pretraining']['epochs'] = 1
    model.cfg['training']['epochs'] = 2
    load = model.loader

    def tiny_loader(*args, **kwargs):
        model.args.smoke = True
        try:
            return load(*args, **kwargs)
        finally:
            model.args.smoke = False

    model.loader = tiny_loader
    return model


def main():
    torch.set_num_threads(2)
    with TemporaryDirectory(prefix='e3-resume-') as tmp:
        original = Path(tmp) / 'original'
        original.mkdir()
        a = tiny(original)
        epoch_pt, initial = a.fit(True)
        epoch_ft, best = a.fit(False, initial)
        moved = original.rename(Path(tmp) / 'moved')
        b = tiny(moved)
        resumed_pt, resumed_initial = b.fit(True)
        resumed_ft, resumed_best = b.fit(False, resumed_initial)
        assert a.key == b.key and (epoch_pt, epoch_ft) == (resumed_pt, resumed_ft)
        for before, after in [(initial, resumed_initial), (best, resumed_best)]:
            assert before.keys() == after.keys()
            for name in before:
                assert torch.equal(before[name], after[name]), name
    print('PASS. Moved output directory, both stages restored with identical selected weights.')


if __name__ == '__main__':
    main()
