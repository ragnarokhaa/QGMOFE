"""CPU regression tests with synthetic inputs and substitute encoders."""
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
import model
import run
from stability import checked_step, optimizer_for, safe_clip_grad_norm_


class Tiny(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.blocks = nn.ModuleList(nn.Conv2d(channels, c, 1, stride=4 << i)
                                    for i, c in enumerate([64, 128, 256, 512]))

    def forward(self, x):
        return [m(x) for m in self.blocks]


def synthetic(*args, **kwargs):
    return [(torch.rand(3, 64, 64), torch.rand(1, 64, 64),
             torch.randint(2, (64, 64)), str(i), 30.) for i in range(2)]


def test_retry_and_fp64_clip():
    net = nn.Sequential(nn.BatchNorm1d(2), nn.Linear(2, 1))
    net.dino = False
    opt, schedule = optimizer_for(net)
    assert opt.param_groups[0]['weight_decay'] == 5e-4
    assert opt.param_groups[1]['weight_decay'] == 0.0

    def forward(amp):
        out = net(torch.ones(3, 2))
        return out, out.mean() * (float('nan') if amp else 1.)

    assert checked_step(net, opt, forward, True, 'expected retry')[-1] == 1
    assert net[0].num_batches_tracked.item() == 1
    before = [p.clone() for p in net.parameters()]
    try:
        checked_step(net, opt, lambda _: forward(True), False, 'expected rejection')
    except FloatingPointError:
        pass
    else:
        raise AssertionError
    assert all(torch.equal(p, q) for p, q in zip(before, net.parameters()))
    assert net[0].num_batches_tracked.item() == 1

    # Huge finite FP32 gradients (1e25, whose square overflows FP32 max 3.4e38) must clip cleanly via FP64.
    p = nn.Parameter(torch.ones(4))
    p.grad = torch.full((4,), 1e25, dtype=torch.float32)
    norm = safe_clip_grad_norm_([p], max_norm=1.0)
    assert torch.isfinite(norm) and abs(p.grad.norm().item() - 1.0) < 1e-4

    for _ in range(120):
        schedule.step(.25)
    assert [g['lr'] for g in opt.param_groups] == [1e-5, 1e-5, 1e-6, 1e-6]


def test_mofe_gradients():
    torch.manual_seed(0)
    x, s = torch.rand(2, 3, 64, 64), torch.rand(2, 1, 64, 64)
    y = torch.zeros(2, 64, 64, dtype=torch.long)
    y[:, 4:10, 4:10] = 1
    y[:, :2] = 255
    for k in (0, 1, 2):
        net = model.QGMoFE('resnet', 32, 8, top_k=k)
        out = net(x, s, (y != 255)[:, None])
        loss = model.objective(out, y)
        loss.backward()
        assert torch.isfinite(loss)
        assert torch.allclose(out['routing'].sum(-1), torch.ones(2, 4))
        if 0 < k < 4:
            assert (out['routing'] > 0).sum(-1).max() <= k
        assert any(p.grad is not None and p.grad.abs().sum() > 0
                   for p in net.fusion[0].router.parameters())


def test_pipeline():
    with tempfile.TemporaryDirectory() as tmp, patch.object(model, 'ResNet', Tiny), patch.dict(
            sys.modules, {'dataset': SimpleNamespace(Yulin=synthetic), 'rasterio': SimpleNamespace()}):
        def invoke(mode, *args):
            with patch.object(sys, 'argv', ['run.py', mode, '--cpu', '--out', tmp, '--width', '32',
                                            '--workers', '0', '--backbone', 'resnet', *args]):
                run.main()

        invoke('train', '--epochs', '1')
        invoke('train', '--epochs', '2', '--checkpoint', tmp + '/last.pt')
        assert len((Path(tmp) / 'history.jsonl').read_text().splitlines()) == 2
        invoke('eval', '--checkpoint', tmp + '/best.pt', '--scan')
        val = json.loads((Path(tmp) / 'val.json').read_text())
        assert val['curve'][8]['IoU'] == val['IoU']
        assert val['recommended']['IoU'] >= val['IoU']


if __name__ == '__main__':
    torch.set_num_threads(2)
    test_retry_and_fp64_clip()
    test_mofe_gradients()
    test_pipeline()
    print('PASS')
