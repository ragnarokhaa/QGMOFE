import math
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

SLOPE_THRESHOLD = 25.0 / 90.0
GEO_CHANNELS = 5


def resize(x, size):
    return F.interpolate(x, size=size, mode='bilinear', align_corners=False)


def gn(c):
    for groups in (16, 8, 4, 2, 1):
        if c % groups == 0:
            return nn.GroupNorm(groups, c)
    return nn.GroupNorm(1, c)


def conv(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), gn(o), nn.GELU())


def _replace_bn_with_gn(module):
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            setattr(module, name, gn(child.num_features))
        else:
            _replace_bn_with_gn(child)


def _masked_mean_pool(x, v, k):
    k = min(k, (min(x.shape[-2:]) // 2) * 2 + 1)
    if k <= 1:
        return x
    pad = k // 2
    num = F.avg_pool2d(x * v, k, stride=1, padding=pad)
    den = F.avg_pool2d(v, k, stride=1, padding=pad).clamp_min(1e-6)
    return num / den


def geo_features(s, valid):
    """Continuous physically-calibrated slope cues around 25 deg without hard pixel truncation."""
    v = valid.float()
    sf = s.float() * v
    margin = (sf - SLOPE_THRESHOLD) * 3.0
    mean9 = (_masked_mean_pool(sf, v, 9) - SLOPE_THRESHOLD) * 3.0
    mean25 = (_masked_mean_pool(sf, v, 25) - SLOPE_THRESHOLD) * 3.0
    edge = (sf - _masked_mean_pool(sf, v, 5)).abs() * 3.0
    return (torch.cat([sf, margin, mean9, mean25, edge], dim=1) * v).to(s.dtype)


def _pos2d(h, w, dim, device):
    quarter = max(1, dim // 4)
    freq = torch.pow(100.0, -torch.arange(quarter, device=device, dtype=torch.float32) / quarter) * math.pi
    yy = torch.linspace(-1.0, 1.0, steps=h, device=device, dtype=torch.float32)
    xx = torch.linspace(-1.0, 1.0, steps=w, device=device, dtype=torch.float32)
    gy, gx = torch.meshgrid(yy, xx, indexing='ij')
    ay = gy.reshape(-1, 1) * freq.reshape(1, -1)
    ax = gx.reshape(-1, 1) * freq.reshape(1, -1)
    pe = torch.cat([ay.sin(), ay.cos(), ax.sin(), ax.cos()], dim=-1)[:, :dim]
    if pe.shape[-1] < dim:
        pe = F.pad(pe, (0, dim - pe.shape[-1]))
    return F.normalize(pe, dim=-1, eps=1e-6)


class ResNet(nn.Module):
    def __init__(self, channels):
        super().__init__()
        from torchvision.models import resnet18
        m = resnet18(weights=None)
        if channels != 3:
            m.conv1 = nn.Conv2d(channels, 64, 7, 2, 3, bias=True)
        _replace_bn_with_gn(m)
        pool = m.maxpool if channels == 3 else nn.AvgPool2d(3, stride=2, padding=1)
        self.stem = nn.Sequential(m.conv1, m.bn1, m.relu, pool)
        self.layers = nn.ModuleList([m.layer1, m.layer2, m.layer3, m.layer4])

    def forward(self, x):
        x = self.stem(x)
        out = []
        for layer in self.layers:
            x = layer(x)
            out.append(x)
        return out


class Cross(nn.Module):
    def __init__(self, c, grid):
        super().__init__()
        self.grid = grid
        self.heads = max(1, c // 64)
        self.norm_q = nn.GroupNorm(1, c)
        self.norm_kv = nn.GroupNorm(1, c)
        self.q = nn.Conv2d(c, c, 1, bias=False)
        self.kv = nn.Conv2d(c, 2 * c, 1, bias=False)
        self.proj = nn.Conv2d(c, c, 1)
        nn.init.zeros_(self.proj.bias)
        # Smoothly bounded attention scale in (1, 30) prevents BF16/FP32 logit overflow at all scales.
        self.logit_scale = nn.Parameter(torch.full((1, self.heads, 1, 1), -0.5))
        self.pos_weight = nn.Parameter(torch.zeros(1, self.heads, 1, 1))
        self.gamma = nn.Parameter(torch.full((1, c, 1, 1), 0.1))

    def forward(self, x, y, valid=None):
        b, c, h, w = x.shape
        head_dim = c // self.heads
        if valid is not None:
            m_q = F.interpolate(valid.float(), size=(h, w), mode='area')
            mask_q = (m_q > 0).to(x.dtype)
            x_in, y_in = x * mask_q, y * mask_q
        else:
            m_q = None
            mask_q = 1.0
            x_in, y_in = x, y

        if self.grid and (h > self.grid or w > self.grid):
            if m_q is not None:
                m_kv = F.adaptive_avg_pool2d(m_q, self.grid)
                y_kv = (F.adaptive_avg_pool2d(y_in.float(), self.grid) / m_kv.clamp_min(1e-4)).to(y.dtype)
                y_kv = y_kv * (m_kv > 0).to(y.dtype)
            else:
                y_kv = F.adaptive_avg_pool2d(y_in, self.grid)
        else:
            y_kv = y_in
        kh, kw = y_kv.shape[-2:]

        def tokens(t):
            return t.reshape(b, self.heads, head_dim, -1).transpose(-2, -1).contiguous()

        q = tokens(self.q(self.norm_q(x_in)))
        k, v = self.kv(self.norm_kv(y_kv)).chunk(2, 1)
        k, v = tokens(k), tokens(v)

        pe_q = _pos2d(h, w, head_dim, x.device).view(1, 1, h * w, head_dim)
        pe_k = _pos2d(kh, kw, head_dim, x.device).view(1, 1, kh * kw, head_dim)
        pw = self.pos_weight.float().sigmoid()
        q = F.normalize(q.float(), dim=-1, eps=1e-6)
        k = F.normalize(k.float(), dim=-1, eps=1e-6)
        q = F.normalize(q + pw * pe_q, dim=-1, eps=1e-6)
        k = F.normalize(k + pw * pe_k, dim=-1, eps=1e-6)
        scale = 1.0 + 29.0 * self.logit_scale.float().sigmoid()
        q = q * scale

        if h * w <= 1024:
            with torch.autocast(x.device.type, enabled=False), sdpa_kernel(SDPBackend.MATH):
                att = F.scaled_dot_product_attention(q, k, v.float(), scale=1.0).to(x.dtype)
        else:
            att = F.scaled_dot_product_attention(q.to(v.dtype), k.to(v.dtype), v, scale=1.0).to(x.dtype)
        out = x + self.gamma.to(x.dtype) * self.proj(att.transpose(-2, -1).reshape(b, c, h, w))
        return out * mask_q


class Quality(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(3 * c),
            nn.Linear(3 * c, c // 2),
            nn.GELU(),
            nn.Linear(c // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, x, valid):
        # Detach encoder features so tile-IoU regression does not distort segmentation representations.
        xd = x.detach().float()
        m = F.interpolate(valid.float(), size=xd.shape[-2:], mode='area')
        n = m.sum((2, 3)).clamp_min(1.0)
        mean = (xd * m).sum((2, 3)) / n
        std = (((xd - mean[:, :, None, None]).square() * m).sum((2, 3)) / n + 1e-6).sqrt()
        if xd.shape[-1] > 1 and xd.shape[-2] > 1:
            mx = m[:, :, :, 1:] * m[:, :, :, :-1]
            my = m[:, :, 1:, :] * m[:, :, :-1, :]
            dx = ((xd[:, :, :, 1:] - xd[:, :, :, :-1]).abs() * mx).sum((2, 3)) / mx.sum((2, 3)).clamp_min(1.0)
            dy = ((xd[:, :, 1:, :] - xd[:, :, :-1, :]).abs() * my).sum((2, 3)) / my.sum((2, 3)).clamp_min(1.0)
            tv = 0.5 * (dx + dy)
        else:
            tv = torch.zeros_like(mean)
        q = self.net(torch.cat([mean, std, tv], dim=1))
        return q, torch.cat([mean, std], dim=1)


class MoFE(nn.Module):
    def __init__(self, c, grid, top_k=0):
        super().__init__()
        self.opt, self.geo = Quality(c), Quality(c)
        self.ctx = nn.Sequential(nn.LayerNorm(4 * c), nn.Linear(4 * c, 32), nn.GELU())
        self.router = nn.Sequential(nn.Linear(3 + 32, 64), nn.GELU(), nn.Linear(64, 4))
        self.top_k = top_k
        self.mix = conv(2 * c, c)
        self.og, self.go = Cross(c, grid), Cross(c, grid)
        self.gate = nn.Conv2d(2 * c, c, 1)

    def forward(self, x, y, valid):
        m = F.interpolate(valid.float(), size=x.shape[-2:], mode='area')
        mask = (m > 0).to(x.dtype)
        x, y = x * mask, y * mask
        (a, oa), (b, gb) = self.opt(x, valid), self.geo(y, valid)
        ctx = self.ctx(torch.cat([oa, gb], dim=1))
        logits = self.router(torch.cat([a, b, a - b, ctx], dim=1)).float()
        p_dense = logits.softmax(1)
        if 0 < self.top_k < logits.shape[1]:
            _, indices = p_dense.topk(self.top_k, dim=1)
            keep = torch.zeros_like(p_dense).scatter(1, indices, 1.0)
            p_masked = p_dense * keep
            denom = p_masked.sum(1, keepdim=True).clamp_min(1e-8)
            # Straight-through normalization when top_k == 1 keeps router gradients non-zero.
            p = p_masked / (denom.detach() if self.top_k == 1 else denom)
        else:
            p = p_dense
        z = torch.cat([x, y], 1)
        g = self.gate(z).sigmoid()
        experts = [
            self.mix(z) * mask,
            self.og(x, y, valid),
            self.go(y, x, valid),
            (g * x + (1.0 - g) * y) * mask,
        ]
        fused = sum(e * p[:, i, None, None, None].to(e.dtype) for i, e in enumerate(experts))
        return fused, torch.cat([a, b], 1), p, p_dense


class FootprintRefiner(nn.Module):
    """Local slope evidence weighted by predicted foreground, never ground truth."""
    def __init__(self, channels):
        super().__init__()
        self.detail = nn.Sequential(conv(channels + 4, channels),
                                    nn.Conv2d(channels, 4, 1), nn.PixelShuffle(2))
        # Begin with the original bilinear predictions.
        nn.init.zeros_(self.detail[1].weight)
        nn.init.zeros_(self.detail[1].bias)

    def forward(self, features, coarse, slope, valid):
        v = valid.float()
        confidence = coarse.detach().float().sigmoid()
        mass = F.avg_pool2d(v, 2)
        moment = F.avg_pool2d(v * slope.float(), 2)
        cues = [confidence]
        for k in (1, 7, 15):
            def pool(t):
                return F.avg_pool2d(t, k, 1, k // 2)
            den = pool(mass * confidence)
            mean = pool(moment * confidence) / den.clamp_min(1e-6)
            cues.append(torch.where(den > 1e-6, (mean - SLOPE_THRESHOLD) * 3, 0.))
        z = torch.cat([features, torch.cat(cues, 1).to(features.dtype)], 1)
        return resize(coarse, slope.shape[-2:]) + self.detail(z) * v


class QGMoFE(nn.Module):
    def __init__(self, backbone='dino', width=256, grid=0, rgb_only=False, pretrained=False, weights=None, top_k=0, footprint=False):
        super().__init__()
        if not 0 <= top_k <= 4:
            raise ValueError('top_k must be between 0 and 4 (0 or 4 means dense routing)')
        self.top_k = top_k
        self.dino = backbone == 'dino'
        self.rgb_only = rgb_only
        dims = [64, 128, 256, 512]
        d_half = max(16, width // 4)
        if self.dino:
            import timm
            self.opt = timm.create_model('vit_small_patch16_dinov3.lvd1689m',
                                         pretrained=pretrained, img_size=512, num_classes=0,
                                         pretrained_cfg_overlay={'file': weights} if weights else None)
            self.opt.requires_grad_(False)
            for block in self.opt.blocks[6:]:
                block.requires_grad_(True)
            optical_dims = [self.opt.num_features] * 4
        else:
            self.opt = ResNet(3)
            optical_dims = dims
        self.register_buffer('mean', torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))
        self.oproj = nn.ModuleList(
            nn.Sequential(nn.Conv2d(d, width, 1, bias=False), nn.GroupNorm(1, width))
            for d in optical_dims
        )
        # High-resolution detail branch recovers building edges lost by 16x16 ViT patching.
        self.opt_half = nn.Sequential(
            nn.Conv2d(3, d_half, 3, stride=2, padding=1, bias=False), gn(d_half), nn.GELU(),
            conv(d_half, d_half),
        )
        self.opt_quarter = nn.Sequential(
            nn.Conv2d(d_half, width, 3, stride=2, padding=1, bias=False), gn(width), nn.GELU(),
        )
        if not rgb_only:
            self.geo = ResNet(GEO_CHANNELS)
            self.geo_half = nn.Sequential(
                nn.Conv2d(GEO_CHANNELS, d_half, 3, stride=2, padding=1, bias=False), gn(d_half), nn.GELU(),
                conv(d_half, d_half),
            )
            self.gproj = nn.ModuleList(
                nn.Sequential(nn.Conv2d(d, width, 1, bias=False), nn.GroupNorm(1, width))
                for d in dims
            )
            self.fusion = nn.ModuleList(MoFE(width, grid, top_k) for _ in dims)
            self.proxy = nn.ModuleList(nn.Conv2d(4 * width, 1, 1) for _ in range(2))
            refine_in = width + 2 * d_half
        else:
            refine_in = width + d_half
        self.decoder_dropout = 0.0
        self.decode = nn.ModuleList(conv(width, width) for _ in dims)
        self.side = nn.ModuleList(nn.Conv2d(width, 1, 1) for _ in dims)
        self.neck = conv(4 * width, width)
        self.refine = conv(refine_in, d_half)
        self.head = nn.Conv2d(d_half, 1, 1)
        self.footprint = FootprintRefiner(d_half) if footprint and not rgb_only else None

    def forward(self, x, s, valid=None):
        size = x.shape[-2:]
        if valid is None:
            valid = torch.ones_like(s, dtype=torch.bool)
        v = valid.float()
        x = ((x - self.mean) / self.std) * v.to(x.dtype)
        if self.dino:
            feats = self.opt.forward_intermediates(x, indices=[2, 5, 8, 11], intermediates_only=True)
        else:
            feats = self.opt(x)
        sizes = [(size[0] // (4 << i), size[1] // (4 << i)) for i in range(4)]
        half_size = (size[0] // 2, size[1] // 2)
        v_half = (F.interpolate(v, size=half_size, mode='area') > 0).to(x.dtype)
        v_quarter = (F.interpolate(v, size=sizes[0], mode='area') > 0).to(x.dtype)

        opt_h = self.opt_half(x) * v_half
        opt_q = self.opt_quarter(opt_h) * v_quarter
        o = [resize(proj(t), sz) for proj, t, sz in zip(self.oproj, feats, sizes)]
        o[0] = o[0] + opt_q

        def combine(fs):
            return torch.cat([resize(f, sizes[0]) for f in fs], 1)

        out = {}
        if self.rgb_only:
            fused = o
        else:
            g_in = geo_features(s, valid)
            geo_h = self.geo_half(g_in) * v_half
            g = [p(t) for p, t in zip(self.gproj, self.geo(g_in))]
            fused, q, p, p_dense = zip(*(m(a, b, valid) for m, a, b in zip(self.fusion, o, g)))
            out['quality'] = torch.stack(q, 1)
            out['routing'] = torch.stack(p, 1)
            out['routing_dense'] = torch.stack(p_dense, 1)
            out['proxy'] = [resize(head(combine(fs)), size)[:, 0]
                            for head, fs in zip(self.proxy, [o, g])]
        pyramid = []
        for f, layer in zip(reversed(fused), reversed(self.decode)):
            if pyramid:
                f = f + resize(pyramid[0], f.shape[-2:])
            pyramid.insert(0, F.dropout2d(layer(f), self.decoder_dropout, self.training))
        out['aux'] = [head(f)[:, 0] for head, f in zip(self.side, pyramid)]
        neck = resize(self.neck(combine(pyramid)), half_size)
        skips = [neck, opt_h] if self.rgb_only else [neck, opt_h, geo_h]
        refined = self.refine(torch.cat(skips, dim=1)) * v_half
        coarse = self.head(refined)
        if self.footprint is not None:
            out['logits'] = self.footprint(refined, coarse, s, valid)[:, 0]
        else:
            out['logits'] = resize(coarse, size)[:, 0]
        return out


def objective(out, y, pos_weight=5., hard_negative=0.):
    valid = y != 255
    valid_f = valid.float()
    target = (y == 1).float()

    def ce(logits, t, m):
        loss = F.binary_cross_entropy_with_logits(logits.float(), t, reduction='none',
                                                  pos_weight=t.new_tensor(pos_weight))
        return (loss * m).sum() / m.sum().clamp_min(1.0)

    def seg(logits):
        p = logits.float().sigmoid() * valid_f
        tile_dice = (2.0 * (p * target).sum((1, 2)) + 1.0) / ((p + target).sum((1, 2)) + 1.0)
        inter = (p * target).sum()
        micro_iou = (inter + 1.0) / ((p + target).sum() - inter + 1.0)
        overlap_loss = 0.5 * (1.0 - tile_dice.mean()) + 0.5 * (1.0 - micro_iou)
        return ce(logits, target, valid_f) + overlap_loss

    total = seg(out['logits'])
    if hard_negative:
        # Focus on confident false positives. Bound their influence for noisy labels.
        logits = out['logits'].float()
        w = logits.detach().sigmoid().square() * (y == 0)
        penalty = (w * F.softplus(logits)).sum() / (w.sum() + target.sum()).clamp_min(1.)
        total = total + hard_negative * penalty
    if out.get('aux'):
        aux_weight = 0.5 / len(out['aux'])
        for a in out['aux']:
            def pool(t):
                return F.adaptive_avg_pool2d(t[:, None].float(), a.shape[-2:])[:, 0]
            coverage = pool(valid)
            soft_t = (pool(target) / coverage.clamp_min(1e-8)).clamp(0.0, 1.0)
            pa = a.float().sigmoid() * coverage
            ta = soft_t * coverage
            aux_dice = (2.0 * (pa * ta).sum((1, 2)) + 1.0) / ((pa + ta).sum((1, 2)) + 1.0)
            total = total + aux_weight * (ce(a, soft_t, coverage) + 0.5 * (1.0 - aux_dice.mean()))

    if 'proxy' in out:
        shift = math.log(max(pos_weight, 1e-6))
        labels = []
        for logits in out['proxy']:
            total = total + 0.1 * seg(logits)
            # De-bias pos_weight shift and compute smooth soft-IoU target for MQE.
            prob = (logits.detach().float() - shift).sigmoid() * valid_f
            inter = (prob * target).sum((1, 2))
            union = (prob + target - prob * target).sum((1, 2))
            labels.append((inter + 1e-4) / (union + 1e-4).clamp_min(1e-4))
        proxy = torch.stack(labels, 1)[:, None, :].expand_as(out['quality'])
        total = total + F.mse_loss(out['quality'].float(), proxy)

    if 'routing_dense' in out:
        # Gentle batch-level entropy / load-balance regularization prevents expert collapse.
        p_mean = out['routing_dense'].float().mean(dim=0)  # (4_scales, 4_experts)
        n_exp = p_mean.shape[-1]
        balance = (p_mean * (p_mean.clamp_min(1e-6) * n_exp).log()).sum(dim=-1).mean()
        total = total + 0.01 * balance

    return total


def slope_contrast(logits, y, slope):
    """Extra supervision for pixels contradicting a naive per-pixel slope cutoff.

    Preserve all labels in the base loss. Avoid mining background within two
    pixels of a footprint, where registration errors are especially plausible.
    """
    z = logits.float()
    steep = slope[:, 0] >= SLOPE_THRESHOLD
    pos = (y == 1) & ~steep
    near = F.max_pool2d((y == 1).float()[:, None], 5, 1, 2)[:, 0] > 0
    neg = (y == 0) & steep & ~near
    # Use a fixed budget per tile (~1% of area). Padding contributes zero.
    k = max(1, z.shape[-2] * z.shape[-1] // 100)
    hard = z.masked_fill(~neg, -torch.inf).flatten(1).topk(k, sorted=False).values
    # Smooth, bounded gradients even for sparse tiles.
    miss = (F.softplus(-z) * pos).sum() / pos.sum().clamp_min(1)
    return 0.5 * (miss + F.softplus(hard).mean())
