"""CPU tests, using the repository's lightweight stand-in for both encoders."""
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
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


def test_calibration():
    with tempfile.TemporaryDirectory() as tmp, patch.object(model, 'ResNet', test_v3.Tiny), patch.dict(
            sys.modules, {'dataset': SimpleNamespace(Yulin=test_v3.synthetic), 'rasterio': SimpleNamespace()}):
        def invoke(mode, *args):
            with patch.object(sys, 'argv', ['run.py', mode, '--cpu', '--out', tmp, '--width', '32',
                                            '--workers', '0', '--backbone', 'resnet', '--grid', '8', *args]):
                run.main()
        invoke('train', '--epochs', '1', '--footprint', '--hard-negative', '.2', '--pos-weight', '2')
        invoke('train', '--epochs', '2', '--checkpoint', tmp + '/last.pt')
        path = tmp + '/best_calibrated.pt'
        ck = torch.load(path, map_location='cpu', weights_only=True)
        assert ck['config']['footprint'] and ck['hard_negative'] == .2 and ck['pos_weight'] == 2
        rows = [json.loads(line) for line in (Path(tmp) / 'history.jsonl').read_text().splitlines()]
        assert ck['best_cal'] == max(r['val']['recommended']['IoU'] for r in rows)
        invoke('eval', '--checkpoint', path, '--split', 'test', '--calibrated')
        result = json.loads((Path(tmp) / 'test.json').read_text())
        assert result['threshold'] == ck['val_threshold'] and 'curve' not in result


if __name__ == '__main__':
    torch.set_num_threads(2)
    test_refiner()
    test_penalty()
    test_calibration()
    print('PASS')
