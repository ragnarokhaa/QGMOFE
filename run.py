import argparse
import json
import math
import os
import random
from pathlib import Path

from stability import apply_warmup, checked_step, optimizer_for
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from model import QGMoFE, objective, slope_contrast, SLOPE_THRESHOLD

STRATA = ('0-10', '10-25', '>25')
CHECKPOINT_VERSION = 4


def stratum(deg):
    """Bins tile-mean slope (degrees) like the reference stratified evaluation."""
    if deg < 0:
        return None
    if deg < 10.0:
        return '0-10'
    if deg <= 25.0:
        return '10-25'
    return '>25'


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['train', 'eval', 'smoke'])
    p.add_argument('--data', type=Path, default=Path(__file__).resolve().parent.parent / 'Yulin512_GE25')
    p.add_argument('--out', type=Path, default=Path('runs/v4'))
    p.add_argument('--checkpoint', type=Path, help='resume training or evaluate')
    p.add_argument('--split', choices=['val', 'test'], default='val')
    p.add_argument('--export', action='store_true')
    p.add_argument('--backbone', choices=['dino', 'resnet'], default='dino')
    p.add_argument('--weights', type=str, help='Local timm DINOv3-S/16 pretrained weights')
    p.add_argument('--rgb-only', action='store_true')
    p.add_argument('--width', type=int, choices=[32, 64, 128, 256], default=256)
    p.add_argument('--grid', type=int, default=0, help='0: full attention, otherwise pool K,V')
    p.add_argument('--top-k', type=int, choices=[0, 1, 2, 3, 4], default=0,
                   help='0 or 4: dense soft routing; 1-3: keep top-k experts')
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--epochs', type=int, default=80)
    p.add_argument('--warmup', type=int, default=3, help='linear LR warmup epochs (0 disables)')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--pos-weight', type=float, default=5.)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--limit', type=int, help='debug subset per split')
    p.add_argument('--cpu', action='store_true')
    p.add_argument('--patience', type=int, default=12, help='epochs without IoU improvement, 0 disables')
    p.add_argument('--fp32', action='store_true')
    p.add_argument('--threshold', type=float, default=.5, help='evaluation probability cutoff')
    p.add_argument('--scan', action='store_true', help='validation-only threshold search')
    p.add_argument('--footprint', action='store_true', help='add local slope and subpixel refinement')
    p.add_argument('--hard-negative', type=float, default=0., help='extra false-positive penalty')
    p.add_argument('--calibrated', action='store_true', help='evaluate at checkpoint validation cutoff')
    p.add_argument('--slope-contrast', type=float, default=0., help='weight for low-slope positives and steep hard backgrounds')
    p.add_argument('--keep-slope', action='store_true', help='skip slope blur and quantization')
    p.add_argument('--finetune', type=Path, help='start a new regularized run from a v4 best.pt')
    a = p.parse_args()
    if a.finetune:
        if a.mode != 'train' or a.checkpoint or a.weights or a.rgb_only:
            p.error('--finetune requires train without --checkpoint, --weights or --rgb-only')
        if a.out.resolve() == a.finetune.resolve().parent or any(
                (a.out / f).exists() for f in ('best.pt', 'last.pt', 'best_calibrated.pt', 'history.jsonl', 'baseline.json')):
            p.error('use a fresh --out directory separate from the source weights')
    if not math.isfinite(a.slope_contrast) or a.slope_contrast < 0:
        p.error('invalid slope contrast weight')
    if a.slope_contrast and a.rgb_only:
        p.error('slope contrast requires slope supervision')
    if not math.isfinite(a.hard_negative) or a.hard_negative < 0:
        p.error('invalid hard-negative weight')
    if a.calibrated and (a.mode != 'eval' or a.scan or a.threshold != .5):
        p.error('--calibrated requires eval without --scan or a manual cutoff')
    if a.footprint and a.rgb_only:
        p.error('--footprint requires slope')
    if a.scan and (a.mode != 'eval' or a.split != 'val'):
        p.error('--scan requires eval --split val')
    if not 0 < a.threshold < 1 or (a.mode != 'eval' and a.threshold != .5) or a.patience < 0 or a.warmup < 0:
        p.error('invalid threshold, patience, or warmup')
    if not math.isfinite(a.pos_weight):
        p.error('invalid pos-weight')
    if a.mode == 'eval' and not a.checkpoint:
        p.error('eval requires --checkpoint')
    if a.mode == 'smoke':
        a.limit, a.workers, a.batch, a.warmup = 1, 0, 1, 0
    if a.grid < 0 or min(a.batch, a.epochs, a.pos_weight, a.limit or 1) <= 0 or a.limit == 0:
        p.error('invalid training parameters')
    return a


def save(state, path):
    temp = path.with_suffix('.tmp')
    torch.save(state, temp)
    temp.replace(path)


def main():
    a = arguments()
    from dataset import Yulin
    import rasterio
    world, rank, local = (int(os.environ.get(k, v)) for k, v in
                          [('WORLD_SIZE', 1), ('RANK', 0), ('LOCAL_RANK', 0)])
    cuda = not a.cpu and torch.cuda.is_available()
    if not cuda and a.mode != 'smoke' and not a.cpu:
        raise RuntimeError('CUDA unavailable. Use --cpu for debugging.')
    device = torch.device('cuda', local) if cuda else torch.device('cpu')
    if cuda:
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision('high')
    else:
        torch.set_num_threads(4)
    if world > 1:
        dist.init_process_group('nccl' if cuda else 'gloo')
    torch.manual_seed(a.seed + rank)
    random.seed(a.seed + rank)
    if a.mode != 'smoke':
        a.out.mkdir(parents=True, exist_ok=True)
    if a.mode == 'train' and not a.checkpoint and (a.out / 'last.pt').exists():
        raise FileExistsError('Select another --out or resume with --checkpoint last.pt')
    config = dict(backbone=a.backbone, width=a.width, grid=a.grid, rgb_only=a.rgb_only, top_k=a.top_k, footprint=a.footprint)
    ck = {}
    if a.checkpoint:
        ck = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
        config = ck['config']
        a.slope_contrast = ck.get('slope_contrast', 0.)
        a.keep_slope = ck.get('keep_slope', False)
        a.hard_negative = ck.get('hard_negative', 0.)
        if a.calibrated:
            if 'val_threshold' not in ck:
                raise ValueError('No stored validation cutoff. Run eval --split val --scan first and pass --threshold.')
            a.threshold = ck['val_threshold']
        a.pos_weight = ck.get('pos_weight', a.pos_weight)
    profile = ck.get('finetune', {})
    source = None
    if a.finetune:
        source = torch.load(a.finetune, map_location='cpu', weights_only=True)
        if source.get('version') != CHECKPOINT_VERSION or source['config'].get('rgb_only'):
            raise ValueError('Expected a multimodal v4 checkpoint')
        config = dict(source['config'])
        config['footprint'] = bool(config.get('footprint') or a.footprint)
        a.pos_weight = source.get('pos_weight', a.pos_weight)
        profile = dict(source_epoch=source.get('epoch'), lr=5e-5, decay=0.01, dropout=0.10)
    if profile:
        a.keep_slope = True
    init = not source and not ck and a.mode == 'train' and config['backbone'] == 'dino'
    if init and world > 1 and rank:
        dist.barrier()
    net = QGMoFE(**config, pretrained=init, weights=a.weights if init else None)
    if init and world > 1 and not rank:
        dist.barrier()
    if ck:
        net.load_state_dict(ck.pop('model'))
    if source:
        # Strictly validate all old keys. Only a new, zero-initialized head can be absent.
        state = source.pop('model')
        if config['footprint'] and not source['config'].get('footprint'):
            if any(k.startswith('footprint.') for k in state):
                raise ValueError('Inconsistent footprint metadata')
            state.update({'footprint.' + k: v for k, v in net.footprint.state_dict().items()})
        net.load_state_dict(state, strict=True)
        del state, source
    if profile:
        net.opt.requires_grad_(False)
        net.decoder_dropout = profile['dropout']
    net.to(device)
    model = DistributedDataParallel(net, device_ids=[local] if cuda else None) if world > 1 else net
    bf16 = not a.fp32 and cuda and torch.cuda.is_bf16_supported()
    if rank == 0:
        print(config, device, 'BF16', bf16, 'global batch', world * a.batch, flush=True)

    def loader(split):
        train = split == 'train'
        ds = Yulin(a.data, split, augment=train, limit=a.limit)
        if train and (a.keep_slope or a.slope_contrast) and hasattr(ds, 'keep_slope'):
            ds.keep_slope = True
        if profile and train and hasattr(ds, 'color_jitter'):
            ds.color_jitter = True
        sampler = None
        if world > 1:
            sampler = DistributedSampler(ds, seed=a.seed) if train else range(rank, len(ds), world)
        return DataLoader(ds, batch_size=a.batch, shuffle=train and sampler is None,
                          sampler=sampler, num_workers=a.workers, pin_memory=cuda,
                          persistent_workers=a.workers > 0)

    def run(dl, train=False, warmup_epochs=0):
        model.train(train)
        if profile:
            net.opt.eval()
        if not train and world > 1:
            for buf in net.buffers():
                dist.broadcast(buf, 0)
        totals = torch.zeros(9 + 4 * len(STRATA), device=device, dtype=torch.float64)
        peak = torch.zeros((), device=device)
        retries = 0
        scan = a.scan or (not train and a.mode == 'train')
        cutoff = math.log(a.threshold / (1 - a.threshold))
        if scan:
            thresholds = [i / 100 for i in (range(5, 96) if profile else range(10, 91, 5))]
            edges = torch.tensor([math.log(t / (1 - t)) for t in thresholds], device=device)
            bins_n = len(thresholds) + 1
            hist = torch.zeros(2 * bins_n, device=device, dtype=torch.long)
        export = a.mode == 'eval' and a.export
        if export:
            folder = a.out / a.split
            folder.mkdir(parents=True, exist_ok=True)
        total_warmup_steps = warmup_epochs * len(dl) if (train and warmup_epochs > 0) else 0
        with torch.set_grad_enabled(train):
            for i, (x, s, y, names, degs) in enumerate(dl):
                if train and total_warmup_steps > 0 and epoch <= warmup_epochs:
                    apply_warmup(opt, (epoch - 1) * len(dl) + i + 1, total_warmup_steps)
                x, s, y = [v.to(device, non_blocking=True) for v in (x, s, y)]
                valid = y != 255

                def forward(amp):
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                        out = (model if train else net)(x, s, valid[:, None])
                    loss = objective(out, y, a.pos_weight, a.hard_negative)
                    if a.slope_contrast:
                        loss = loss + a.slope_contrast * slope_contrast(out['logits'], y, s)
                    return out, loss

                if train:
                    context = f'epoch={epoch} rank={rank} batch={i + 1} samples={names}'
                    out, loss, norm, retry = checked_step(model, opt, forward, bf16, context)
                    peak = torch.maximum(peak, norm)
                    retries += retry
                else:
                    out, loss = forward(bf16)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f'Invalid evaluation loss for {names}')
                logits = out['logits'].detach().float()
                pred = (logits > cutoff) & valid
                truth = y == 1
                if not train:
                    steep = s[:, 0] >= SLOPE_THRESHOLD
                    low_target = truth & ~steep
                    high_bg = (y == 0) & steep
                    totals[-4:] += torch.stack([(pred & low_target).sum(), low_target.sum(),
                                                (pred & high_bg).sum(), high_bg.sum()])
                if scan:
                    ids = torch.bucketize(logits[valid], edges) + truth[valid].long() * bins_n
                    hist += torch.bincount(ids, minlength=2 * bins_n)
                tp_i = (pred & truth).sum((1, 2))
                p_i = pred.sum((1, 2))
                t_i = truth.sum((1, 2))
                totals[0] += loss.detach().double() * len(names)
                totals[1] += len(names)
                totals[2] += tp_i.sum()
                totals[3] += p_i.sum()
                totals[4] += t_i.sum()
                bins = [stratum(float(d)) for d in degs.tolist()]
                for b, name in enumerate(STRATA):
                    sel = [j for j, value in enumerate(bins) if value == name]
                    if not sel:
                        continue
                    idx = torch.tensor(sel, device=device)
                    base = 5 + 4 * b
                    totals[base] += len(sel)
                    totals[base + 1] += tp_i[idx].sum()
                    totals[base + 2] += p_i[idx].sum()
                    totals[base + 3] += t_i[idx].sum()
                if rank == 0 and (i + 1) % 50 == 0:
                    print(f'{i + 1}/{len(dl)} loss={loss.item():.4f}', flush=True)
                if export:
                    for j, name in enumerate(names):
                        _, raster_profile = dl.dataset.read('mask', name)
                        raster_profile.update(dtype='uint8', count=1, nodata=255, compress='deflate')
                        mask = pred[j].byte().masked_fill(~valid[j], 255).cpu().numpy()
                        with rasterio.open(folder / f'{name}.tif', 'w', **raster_profile) as dst:
                            dst.write(mask, 1)
                        if 'routing' in out:
                            values = {k: out[k][j].float().tolist() for k in ('quality', 'routing')}
                            (folder / f'{name}.json').write_text(json.dumps(values))
        if world > 1:
            dist.all_reduce(totals)
        values = totals.tolist()
        loss, n, tp, p, t = values[:5]
        metrics = dict(loss=loss / max(1.0, n), tiles=int(n), IoU=tp / max(1, p + t - tp),
                       F1=2 * tp / max(1, p + t), precision=tp / max(1, p), recall=tp / max(1, t))
        strata = {}
        for b, name in enumerate(STRATA):
            tiles, stp, sp, st = values[5 + 4 * b:5 + 4 * b + 4]
            if tiles > 0:
                strata[name] = dict(tiles=int(tiles), IoU=stp / max(1, sp + st - stp),
                                    F1=2 * stp / max(1, sp + st), precision=stp / max(1, sp),
                                    recall=stp / max(1, st))
        metrics['strata'] = strata
        metrics['threshold'] = a.threshold
        if not train:
            hit, low, fp, bg = values[-4:]
            metrics['slope_pixels'] = dict(low_target=int(low), steep_background=int(bg),
                                           low_recall=hit / low if low else None,
                                           steep_fpr=fp / bg if bg else None)
        if train:
            if world > 1:
                dist.all_reduce(peak, op=dist.ReduceOp.MAX)
            metrics.update(peak_grad_norm=peak.item(), fp32_retries=retries)
        if scan:
            if world > 1:
                dist.all_reduce(hist)
            neg, pos = hist.view(2, -1).tolist()
            curve = []
            for i, th in enumerate(thresholds, 1):
                tp, fp = sum(pos[i:]), sum(neg[i:])
                curve.append(dict(threshold=th, IoU=tp / max(1, sum(pos) + fp),
                                  F1=2 * tp / max(1, sum(pos) + tp + fp),
                                  precision=tp / max(1, tp + fp), recall=tp / max(1, sum(pos))))
            metrics['curve'] = curve
            metrics['recommended'] = max(curve, key=lambda x: (x['IoU'], -abs(x['threshold'] - .5)))
        return metrics

    if a.mode == 'eval':
        metrics = run(loader(a.split))
        if rank == 0:
            print(metrics)
            (a.out / f'{a.split}.json').write_text(json.dumps(metrics, indent=2))
    else:
        if profile:
            opt, scheduler = optimizer_for(net, lr=profile['lr'], weight_decay=profile['decay'])
            scheduler.patience = 1
            scheduler.factor = 0.5
        else:
            opt, scheduler = optimizer_for(net)
        stale = ck.get('stale', 0)
        warmup_epochs = ck.get('warmup', min(a.warmup, max(0, a.epochs - 1)))
        if ck:
            if ck.get('version') != CHECKPOINT_VERSION:
                raise ValueError(f'Checkpoint version {ck.get("version")} != {CHECKPOINT_VERSION}: start a fresh v4 run')
            if 'optimizer' not in ck:
                raise ValueError('Resume from last.pt, not best.pt')
            opt.load_state_dict(ck.pop('optimizer'))
            scheduler.load_state_dict(ck['scheduler'])
        best = ck.get('best', -1)
        best_cal = ck.get('best_cal', -1.)
        train_dl = loader('train')
        val_dl = loader('val')
        if a.finetune:
            baseline = run(val_dl)
            profile.update(base_fixed=baseline['IoU'], base_cal=baseline['recommended']['IoU'])
            best = baseline['IoU']
            best_cal = baseline['recommended']['IoU']
            scheduler.step(best_cal)
            if rank == 0:
                print('Source validation', best, baseline['recommended'], flush=True)
                (a.out / 'baseline.json').write_text(json.dumps(baseline, indent=2))
                initial = dict(version=CHECKPOINT_VERSION, epoch=0, config=config, model=net.state_dict(),
                               best=best, best_cal=best_cal, val_threshold=baseline['recommended']['threshold'],
                               finetune=profile, pos_weight=a.pos_weight, keep_slope=True,
                               slope_contrast=a.slope_contrast, hard_negative=a.hard_negative)
                for filename in ('best.pt', 'best_calibrated.pt'):
                    save(initial, a.out / filename)
        for epoch in range(ck.get('epoch', 0) + 1, a.epochs + 1):
            if world > 1:
                train_dl.sampler.set_epoch(epoch)
            train = run(train_dl, True, warmup_epochs)
            rates = [opt.param_groups[0]['lr'], opt.param_groups[2]['lr']]
            val = run(val_dl)
            if epoch >= max(1, warmup_epochs):
                scheduler.step(val['recommended']['IoU'] if profile else val['IoU'])
            improved = val['IoU'] > best
            best = max(best, val['IoU'])
            calibrated = val.get('recommended', val)
            improved_cal = calibrated['IoU'] > best_cal
            stale = 0 if (improved_cal if profile else improved) else stale + 1
            best_cal = max(best_cal, calibrated['IoU'])
            if rank == 0:
                row = dict(epoch=epoch, train_lrs=rates, stale=stale, train=train, val=val,
                           lr=opt.param_groups[0]['lr'])
                print(json.dumps(row), flush=True)
                if a.mode != 'smoke':
                    with (a.out / 'history.jsonl').open('a') as f:
                        f.write(json.dumps(row) + '\n')
                    state = dict(version=CHECKPOINT_VERSION, finetune=profile, stale=stale, warmup=warmup_epochs,
                                 config=config, pos_weight=a.pos_weight, model=net.state_dict(),
                                 epoch=epoch, best=best, hard_negative=a.hard_negative,
                                 slope_contrast=a.slope_contrast, keep_slope=bool(a.keep_slope or a.slope_contrast),
                                 best_cal=best_cal, val_threshold=calibrated['threshold'])
                    if improved_cal:
                        save(state, a.out / 'best_calibrated.pt')
                    if improved:
                        save(state, a.out / 'best.pt')
                    save(dict(**state, optimizer=opt.state_dict(), scheduler=scheduler.state_dict()),
                         a.out / 'last.pt')
                    if profile:
                        summary = dict(source_epoch=profile['source_epoch'], epochs_run=epoch,
                                       source_fixed=profile['base_fixed'], source_calibrated=profile['base_cal'],
                                       best_fixed=best, best_calibrated=best_cal,
                                       fixed_gain_pp=100 * (best - profile['base_fixed']),
                                       calibrated_gain_pp=100 * (best_cal - profile['base_cal']))
                        (a.out / 'comparison.json').write_text(json.dumps(summary, indent=2))
                        print('Validation comparison', summary, flush=True)
            if a.patience and stale >= a.patience:
                if rank == 0:
                    print(f'Early stopping at epoch {epoch}, best fixed IoU {best:.6f}, best calibrated IoU {best_cal:.6f}')
                break
            if a.mode == 'smoke':
                break
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
