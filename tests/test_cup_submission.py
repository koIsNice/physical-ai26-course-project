"""Fast submission checks without a simulator, GPU or network."""
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_exclusion_with_portable_manifest(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("pyarrow")
    monkeypatch.syspath_prepend(str(ROOT / "training"))
    from placement_sampler import TrainerTorch

    class IndexDataset:
        root = tmp_path

        def __len__(self):
            return 5

        def __getitem__(self, i):
            return i

    meta = tmp_path / "meta"
    meta.mkdir()
    mask = meta / "grasp-detour-mask.npy"
    np.save(mask, np.array([True, True, False, False, False]))
    report = meta / "grasp-training-indices.json"
    report.write_text(json.dumps(dict(dataset=tmp_path.name, excluded_anchors=2)))
    adapter = TrainerTorch(mask, exclude=True)
    loader = adapter.dataloader(IndexDataset(), batch_size=3, shuffle=True)
    assert sorted(next(iter(loader)).tolist()) == [2, 3, 4]
    report.write_text(json.dumps(dict(dataset="wrong-dataset", excluded_anchors=2)))
    with pytest.raises(ValueError):
        adapter.dataloader(IndexDataset(), batch_size=3, shuffle=True)


def test_w3_pairs(monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(ROOT / "analysis"))
    from verify_results import read_runs, compare

    runs = read_runs()
    assert len(runs) == 66
    compare(runs, 0)
    compare(runs, 1)
    compare(runs, 1, high_y=True)
    output = capsys.readouterr().out
    assert "188/450 vs 328/450" in output
    assert "315/450 vs 328/450" in output
    assert "44/123 vs 66/123" in output
