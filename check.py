"""Fast CPU checks for the Yulin archive and QG-MoFE v4 fusion gradients."""
import sys
from pathlib import Path
import zipfile

import torch
from dataset import Yulin, degrade
from model import QGMoFE, objective
from run import STRATA, stratum

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / 'Yulin512_GE25'
torch.set_num_threads(4)
seen = set()
files = None
for split, count in [('train', 7883), ('val', 1700), ('test', 1626), ('buffer', 340)]:
    d = Yulin(root, split)
    if d.packed and files is None:
        with zipfile.ZipFile(d.zip_path) as archive:
            files = set(archive.namelist())
    assert len(set(d.ids)) == len(d) == count and seen.isdisjoint(d.ids)
    seen.update(d.ids)
    for name in d.ids:
        for key in ('rgb', 'slope', 'mask'):
            path = f'{key}/{name}.tif'
            assert (path in files if d.packed else (root / path).is_file()), path
    x, s, y, name, deg = d[0]
    assert (x[:, y == 255] == 0).all() and (s[:, y == 255] == 0).all()
    assert -1.0 <= deg <= 90.0, deg
    print(split, len(d), name, round(deg, 3))

torch.manual_seed(42)
x, s = torch.rand(2, 3, 64, 64), torch.rand(2, 1, 64, 64)
y = torch.zeros(2, 64, 64, dtype=torch.long)
y[:, 2:5, 2:5] = 1
y[:, :2] = 255
net = QGMoFE('resnet', 64, 0)
out = net(x, s, (y != 255)[:, None])
out['logits'].retain_grad()
objective(out, y).backward()
assert out['logits'].grad[:, :2].abs().sum() == 0
assert torch.allclose(out['routing'].sum(-1), torch.ones(2, 4))
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())

rgb = QGMoFE('resnet', 32, 0, True).eval()
with torch.no_grad():
    assert torch.equal(rgb(x, s)['logits'], rgb(x, s * 0)['logits'])

# Top-k routing keeps at most k experts, normalizes to 1, and preserves router gradients even at top_k=1.
for k in (1, 2):
    topk_net = QGMoFE('resnet', 64, 0, top_k=k)
    out_k = topk_net(x, s, (y != 255)[:, None])
    pk = out_k['routing']
    assert torch.allclose(pk.sum(-1), torch.ones_like(pk.sum(-1)))
    assert (pk > 0).sum(-1).max() <= k
    objective(out_k, y).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in topk_net.fusion[0].router.parameters())

try:
    QGMoFE('resnet', 32, 0, top_k=5)
    raise AssertionError('top_k out of range was accepted')
except ValueError:
    pass

# Verify slope quantization keeps 23 deg and 27 deg distinct across the 25 deg boundary.
s23 = torch.full((1, 8, 8), 23.0 / 90.0)
s27 = torch.full((1, 8, 8), 27.0 / 90.0)
assert ((s23 * 60.0).round() / 60.0 < 25.0 / 90.0).all()
assert ((s27 * 60.0).round() / 60.0 > 25.0 / 90.0).all()

# Slope strata bin boundaries.
assert [stratum(v) for v in (-1, 0, 9.99, 10, 25, 25.01)] == [None, '0-10', '0-10', '10-25', '10-25', '>25']
assert STRATA == ('0-10', '10-25', '>25')
print('Checks passed.')
