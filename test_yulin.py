"""CPU tests, using the repository's lightweight stand-in for both encoders."""
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch._dynamo  # load once before temporary sys.modules patches
import model
import run
import test_v3


def test_refiner():
    torch.manual_seed(7)
    head = model.FootprintRefiner(16)
    x = torch.randn(1, 16, 256, 256)
    z = torch.randn(1, 1, 256, 256)
    s = torch.rand(1, 1, 512, 512)
    valid = torch.ones_like(s, dtype=torch.bool)
    valid[:, :, :64] = False
    assert torch.equal(head(x, z, s, valid), model.resize(z, (512, 512)))
    with torch.no_grad():
        head.detail[1].weight.normal_()
    a = head(x, z, s, valid)
    b = head(x, z, s.masked_fill(~valid, -9999), valid)
    assert torch.equal(a, b)
    a.mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in head.parameters())


def test_penalty():
    y = torch.tensor([[[0, 0, 1, 255]]])
    z = torch.tensor([[[4., -4., 2., 4.]]], requires_grad=True)
    out = {'logits': z}
    (model.objective(out, y, 2., .2) - model.objective(out, y, 2.)).backward()
    assert z.grad[0, 0, 0] > z.grad[0, 0, 1] > 0
    assert not z.grad[..., 2:].any()


def test_contrast():
    z = torch.zeros(1, 10, 10, requires_grad=True)
    y = torch.zeros_like(z, dtype=torch.long)
    s = torch.ones_like(z)[:, None]
    y[0, 0, 0] = 1
    s[0, 0, 0, 0] = 0
    y[0, 9, 9] = 255
    with torch.no_grad():
        z[0, 0, 1] = 8
        z[0, 9, 9] = 9
        z[0, 5, 5] = 3
    model.slope_contrast(z, y, s).backward()
    assert z.grad[0, 0, 0] < 0 and z.grad[0, 5, 5] > 0
    assert z.grad.count_nonzero() == 2
    z.grad = None
    empty = model.slope_contrast(z, torch.full_like(y, 255), s)
    empty.backward()
    assert empty.item() == 0 and not z.grad.any()


def test_calibration():
    with tempfile.TemporaryDirectory() as tmp, patch.object(model, 'ResNet', test_v3.Tiny), patch.dict(
            sys.modules, {'dataset': SimpleNamespace(Yulin=test_v3.synthetic), 'rasterio': SimpleNamespace()}):
        def invoke(mode, *args):
            with patch.object(sys, 'argv', ['run.py', mode, '--cpu', '--out', tmp, '--width', '32',
                                            '--workers', '0', '--backbone', 'resnet', '--grid', '8', *args]):
                run.main()
        invoke('train', '--epochs', '1', '--footprint', '--hard-negative', '.2', '--pos-weight', '2', '--slope-contrast', '.1')
        invoke('train', '--epochs', '2', '--checkpoint', tmp + '/last.pt')
        path = tmp + '/best_calibrated.pt'
        ck = torch.load(path, map_location='cpu', weights_only=True)
        assert ck['config']['footprint'] and ck['hard_negative'] == .2 and ck['pos_weight'] == 2
        assert ck['keep_slope'] and ck['slope_contrast'] == .1
        rows = [json.loads(line) for line in (Path(tmp) / 'history.jsonl').read_text().splitlines()]
        assert ck['best_cal'] == max(r['val']['recommended']['IoU'] for r in rows)
        invoke('eval', '--checkpoint', path, '--split', 'test', '--calibrated')
        result = json.loads((Path(tmp) / 'test.json').read_text())
        assert 0 <= result['slope_pixels']['steep_fpr'] <= 1
        assert result['threshold'] == ck['val_threshold'] and 'curve' not in result


def test_finetune():
    with tempfile.TemporaryDirectory() as tmp, patch.object(model, 'ResNet', test_v3.Tiny), patch.dict(
            sys.modules, {'dataset': SimpleNamespace(Yulin=test_v3.synthetic), 'rasterio': SimpleNamespace()}):
        src, dst = Path(tmp) / 'best.pt', Path(tmp) / 'new'
        cfg = dict(backbone='resnet', width=32, grid=8, rgb_only=False, top_k=0)
        old = model.QGMoFE(**cfg)
        torch.save(dict(version=4, config=cfg, model=old.state_dict(), epoch=16, pos_weight=5.), src)

        def invoke(n, *args):
            with patch.object(sys, 'argv', ['run.py', 'train', '--cpu', '--out', str(dst), '--workers', '0',
                                            '--epochs', str(n), *args]):
                run.main()
        invoke(1, '--finetune', str(src), '--footprint')
        invoke(2, '--checkpoint', str(dst / 'last.pt'))
        base = json.loads((dst / 'baseline.json').read_text())
        assert len(base['curve']) == 91 and base['curve'][45]['IoU'] == base['IoU']
        rows = [base] + [json.loads(line)['val'] for line in (dst / 'history.jsonl').read_text().splitlines()]
        last = torch.load(dst / 'last.pt', map_location='cpu', weights_only=True)
        assert last['finetune']['source_epoch'] == 16 and last['keep_slope']
        assert last['pos_weight'] == 5. and last['config']['footprint']
        for k, v in old.opt.state_dict().items():
            assert torch.equal(v, last['model']['opt.' + k])
        fixed = torch.load(dst / 'best.pt', map_location='cpu', weights_only=True)
        cal = torch.load(dst / 'best_calibrated.pt', map_location='cpu', weights_only=True)
        summary = json.loads((dst / 'comparison.json').read_text())
        assert summary['fixed_gain_pp'] >= 0 and summary['calibrated_gain_pp'] >= 0
        assert fixed['best'] == max(r['IoU'] for r in rows)
        assert cal['best_cal'] == max(r['recommended']['IoU'] for r in rows)
        assert cal['val_threshold'] == rows[cal['epoch']]['recommended']['threshold']


if __name__ == '__main__':
    torch.set_num_threads(2)
    test_finetune()
    test_contrast()
    test_refiner()
    test_penalty()
    test_calibration()
    print('PASS')
