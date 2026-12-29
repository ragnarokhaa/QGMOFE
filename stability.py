"""Numerical safeguards and optimizer/warmup setup for the Yulin training loop."""
import torch
import torch.distributed as dist

NO_DECAY_KEYWORDS = ('gamma', 'logit_scale', 'pos_weight', 'pos_embed', 'cls_token', 'reg_token')


def _is_no_decay(name, param):
    if param.ndim <= 1 or name.endswith('.bias'):
        return True
    return any(k in name for k in NO_DECAY_KEYWORDS)


def optimizer_for(net, lr=3e-4, dino_lr=2e-5, weight_decay=5e-4):
    # 4 groups: [other_decay, other_nodecay, dino_decay, dino_nodecay]
    groups = [[], [], [], []]
    is_dino = getattr(net, 'dino', False)
    for name, param in net.named_parameters():
        if not param.requires_grad:
            continue
        dino_idx = 2 if (is_dino and name.startswith('opt.')) else 0
        nd_idx = 1 if _is_no_decay(name, param) else 0
        groups[dino_idx + nd_idx].append(param)

    has_cuda = any(p.is_cuda for p in net.parameters())
    param_groups = [
        dict(params=groups[0], lr=lr, base_lr=lr, weight_decay=weight_decay),
        dict(params=groups[1], lr=lr, base_lr=lr, weight_decay=0.0),
        dict(params=groups[2], lr=dino_lr, base_lr=dino_lr, weight_decay=weight_decay),
        dict(params=groups[3], lr=dino_lr, base_lr=dino_lr, weight_decay=0.0),
    ]
    opt = torch.optim.AdamW(param_groups, lr=lr, weight_decay=weight_decay, fused=has_cuda)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode='max', factor=.7, patience=4, threshold=0.0001,
        threshold_mode='abs', min_lr=[1e-5, 1e-5, 1e-6, 1e-6], eps=0.)
    return opt, schedule


def apply_warmup(opt, step, total_steps):
    if total_steps <= 0 or step > total_steps:
        return
    factor = max(1e-3, min(1.0, float(step) / float(total_steps)))
    for g in opt.param_groups:
        base = g.setdefault('base_lr', g['lr'])
        g['lr'] = base * factor


def safe_clip_grad_norm_(parameters, max_norm=1.0):
    """Computes L2 gradient norm in FP64 so large finite FP32 grads (>1.84e19) do not overflow g^2 to Inf."""
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return torch.zeros(())
    device = grads[0].device
    finite = torch.ones((), device=device, dtype=torch.bool)
    sq_sum = torch.zeros((), device=device, dtype=torch.float64)
    for g in grads:
        finite = finite & torch.isfinite(g).all()
        gd = g.detach().double()
        sq_sum = sq_sum + (gd * gd).sum()
    total_norm = sq_sum.sqrt()
    if bool((finite & torch.isfinite(total_norm)).item()):
        scale = min(1.0, float(max_norm) / (float(total_norm.item()) + 1e-12))
        if scale < 1.0:
            for g in grads:
                g.detach().mul_(scale)
        return total_norm.float()
    return torch.full((), float('nan'), device=device, dtype=torch.float32)


def checked_step(model, opt, forward, bf16, context):
    # Snapshot BatchNorm running buffers (if any exist) so failed BF16 attempts roll back cleanly.
    saved = [(b, b.clone()) for module in model.modules()
             if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)
             for b in module.buffers(recurse=False)]
    for attempt in range(2 if bf16 else 1):
        opt.zero_grad(set_to_none=True)
        out, loss = forward(bf16 and not attempt)
        # Complete DDP reduction even if only one rank saw a non-finite loss.
        loss.backward()
        norm = safe_clip_grad_norm_(model.parameters(), 1.0)
        bad = (~(torch.isfinite(loss.detach()) & torch.isfinite(norm))).int()
        if dist.is_initialized():
            dist.all_reduce(bad, op=dist.ReduceOp.MAX)
        if not bad.item():
            opt.step()
            return out, loss, norm.detach(), attempt
        with torch.no_grad():
            for buffer, previous in saved:
                buffer.copy_(previous)
        print('Non-finite loss or gradient', context, 'attempt', attempt + 1,
              'loss', loss.item(), 'grad_norm', norm.item(), flush=True)
        del out, loss
        opt.zero_grad(set_to_none=True)
    raise FloatingPointError(f'Update rejected, resume from last good checkpoint. {context}')
