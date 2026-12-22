"""Phase 10: the full-profile pipeline is wired (without running full training)."""
from __future__ import annotations

import torch
from torch.utils.data import TensorDataset

from croppulse_ml import train as T
from croppulse_ml.models import build_model


def test_full_budget_enables_finetune_and_official_test():
    full = T.BUDGETS["full"]["mobilenet_v3_small"]
    assert "backbone_lr" in full and full["augmented_views"] >= 1
    import inspect

    from croppulse_ml import evaluate

    src = inspect.getsource(evaluate.main)
    assert 'primary = "official_test" if args.profile == "full"' in src  # full profile reports on the official test list
    assert 'else args.profile == "full"' in inspect.getsource(T.main)  # fine-tuning is the full-profile default


def test_finetune_trains_only_last_blocks_and_head(monkeypatch):
    torch.manual_seed(0)
    x = torch.randn(8, 3, 224, 224)
    y = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    xv, yv = torch.randn(4, 3, 224, 224), torch.tensor([0, 1, 2, 3]).numpy()
    budget = {"epochs": 1, "patience": 1, "batch_size": 4, "lr": 1e-2, "backbone_lr": 1e-2, "weight_decay": 0.0}

    captured: dict = {}

    def build_and_keep(arch, pretrained=False):
        m = build_model(arch, pretrained=False)  # no ImageNet download in tests
        captured["before"] = {k: v.clone() for k, v in m.state_dict().items()}
        return m

    monkeypatch.setattr(T, "build_model", build_and_keep)
    history: list[dict] = []
    model, best_epoch = T.train_mobilenet_finetune(TensorDataset(x, y), xv, yv, budget, history)
    after = model.state_dict()
    before = captured["before"]
    changed = {k for k in after if after[k].dtype.is_floating_point and not torch.equal(after[k], before[k])}
    assert changed, "something must train"
    assert all(k.startswith(("features.11.", "features.12.", "classifier.")) for k in changed), sorted(changed)[:5]
    assert not any("running_mean" in k or "running_var" in k for k in changed), "BatchNorm statistics must stay frozen"
    assert len(history) == 1 and best_epoch == 1
