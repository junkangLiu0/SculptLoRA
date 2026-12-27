"""Paper-inspired principal-space controls, not full paper reproductions."""
import math
import torch

MODES = ('legacy', 'init', 'init_raw', 'init_columns', 'init_weighted', 'complement',
         'right', 'left', 'bilateral', 'weighted_right', 'weighted_bilateral', 'loss',
         'context', 'minor', 'null', 'gradient', 'gradient_right', 'gradient_left',
         'merge', 'merge_right', 'merge_left', 'merge_core')
LOSS_TYPES = ('union', 'right', 'left', 'core', 'relative', 'spectral', 'rotation',
              'weighted', 'factor_b')


def configure(layer, args):
    layer.protect_mode = args.get('main_protect_mode', 'legacy')
    layer.protect_rank = int(args.get('main_protect_rank', 32))
    layer.protect_loss_weight = float(args.get('main_protect_loss', 0.))
    layer.protect_schedule = args.get('main_protect_schedule', 'uniform')
    layer.protect_floor = float(args.get('main_protect_floor', .25))
    layer.protect_scope = args.get('main_protect_scope', 'all')
    layer.protect_loss_type = args.get('main_protect_loss_type', 'union')
    layer.protect_active = False
    if layer.protect_mode not in MODES or layer.protect_schedule not in ('uniform', 'shallow', 'deep'):
        raise ValueError('Unsupported main-space protection mode/schedule')
    no_protected_space = layer.protect_rank == 0 and not getattr(layer, "use_main_protect", True)
    if not no_protected_space and not 1 <= layer.protect_rank < layer.dim:
        if layer.protect_mode != 'legacy':
            raise ValueError('main_protect_rank must be in [1, input_dim)')
    if not math.isfinite(layer.protect_loss_weight) or layer.protect_loss_weight < 0:
        raise ValueError('main_protect_loss must be finite and nonnegative')
    if not 0 <= layer.protect_floor <= 1:
        raise ValueError('main_protect_floor must be in [0, 1]')
    if layer.protect_scope not in ('all', 'shallow', 'deep') or layer.protect_loss_type not in LOSS_TYPES:
        raise ValueError('Unsupported protection scope/loss type')
    layer.register_buffer('_protect_u', None)
    layer.register_buffer('_protect_v', None)
    layer.register_buffer('_protect_minor', None)
    layer.register_buffer('_protect_spectrum', None)
    layer.register_buffer('_protect_energy', None)
    layer.protect_strength = 0.


@torch.no_grad()
def initialize(layer, task, layer_idx):
    if not layer.use_main_protect or layer.protect_mode == 'legacy':
        return
    mode = layer.protect_mode
    from models.decomposed_sculptlora import parse_bool
    init_main_protect = parse_bool(layer.args.get('kplora_init_main_protect', True))
    count = int(layer.args.get('main_protect_layers', 12))
    layer.protect_active = (layer.protect_scope == 'all' or
                           (layer.protect_scope == 'shallow' and layer_idx < count//2) or
                           (layer.protect_scope == 'deep' and layer_idx >= count//2))
    if not layer.protect_active:
        return
    position = min(1., layer_idx / max(1, count - 1))
    scale = 1. if layer.protect_schedule == 'uniform' else (
        layer.protect_floor + (1-layer.protect_floor) *
        (1-position if layer.protect_schedule == 'shallow' else position))
    layer.protect_strength = layer.main_protect_strength * scale
    if layer._protect_v is None:
        # Captured on task zero, before any trained adapter is merged.
        w = layer.qkv.weight.detach().float()
        k = layer.protect_rank
        if mode == 'context':
            c = layer.cur_matrix.to(w).clone()
            c = c / c.trace().clamp_min(1e-12) * layer.dim
            c = (c+c.T)*.5 + .01*torch.eye(layer.dim, device=w.device)
            u, singular, vh = torch.linalg.svd(w @ c, full_matrices=False)
            mapped = torch.linalg.solve(c.T, vh[:k].T)
            v, _ = torch.linalg.qr(mapped, mode='reduced')
            u, _ = torch.linalg.qr(w @ v, mode='reduced')
        elif mode == 'minor' or layer.args.get('main_protect_exact', False):
            u, singular, vh = torch.linalg.svd(w, full_matrices=False)
            v = vh[:k].T
            if mode == 'minor':
                layer._protect_minor = vh[-layer.rank:].T.to(layer.qkv.weight)
            u = u[:, :k]
        else:
            u, singular, v = torch.svd_lowrank(w, q=min(k+8, layer.dim))
            u, v = u[:, :k], v[:, :k]
        layer._protect_u = u.to(layer.qkv.weight).contiguous()
        layer._protect_v = v.to(layer.qkv.weight).contiguous()
        layer._protect_spectrum = singular[:k].to(layer.qkv.weight).contiguous()
        layer._protect_energy = w.square().sum().to(layer.qkv.weight)
    unit = layer.S_lora[task]
    basis = unit.A.weight.T
    v = layer._protect_v.to(basis)
    original_norm = basis.norm(dim=0, keepdim=True)
    if mode == 'minor':
        basis = ((1-layer.protect_strength)*basis +
                 layer.protect_strength*layer._protect_minor.to(basis))
    elif mode == 'null':
        # Low-activation directions are a proxy, not a guaranteed exact null space.
        c = layer.cur_matrix.to(basis).float()
        _, vectors = torch.linalg.eigh((c+c.T)*.5)
        basis = vectors[:, :layer.rank].to(basis)
    elif mode == 'complement':
        if not parse_bool(layer.args.get('kplora_init_no_random', False)):
            random_basis = torch.randn_like(basis)
            if init_main_protect:
                random_basis -= v @ (v.T @ random_basis)
            allowed = getattr(layer, '_init_allowed_basis', None)
            if allowed is not None:
                allowed = allowed.to(basis)
                random_basis = allowed @ (allowed.T @ random_basis)
            random_basis, _ = torch.linalg.qr(random_basis, mode='reduced')
            # ``complement_qr_only`` selects only the random orthogonal
            # complement.  This is useful when the feature/PCA basis (A_cur)
            # should not be mixed into the LoRA input directions.
            if parse_bool(layer.args.get('complement_qr_only', False)):
                basis = random_basis
            else:
                # Apply the common scale only after the final QR.
                basis = 0.5 * (basis + random_basis)
        if parse_bool(layer.args.get('bounded_rational_mix_only', False)):
            # Keep feature selection and random-complement construction, with
            # no additional filtering/projection on their combined basis.
            basis, _ = torch.linalg.qr(basis, mode='reduced')
            unit.A.weight.copy_(basis.T / math.sqrt(3.))
            return
        history_filter = getattr(layer, '_init_history_filter', None)
        if history_filter is not None:
            # One bounded historical filter on both selected and random directions.
            basis = history_filter.to(basis) @ basis
    if mode in ('init', 'init_raw', 'init_columns', 'init_weighted',
                'context', 'minor', 'null', 'complement'):
        projection = v
        if mode == 'init_weighted':
            weights = layer._protect_spectrum / layer._protect_spectrum[0].clamp_min(1e-12)
            projection = v * weights.sqrt().unsqueeze(0)
        if mode != 'complement' or init_main_protect:
            basis = basis - layer.protect_strength * projection @ (projection.T @ basis)
        allowed = getattr(layer, '_init_allowed_basis', None)
        if allowed is not None:
            allowed = allowed.to(basis)
            basis = allowed @ (allowed.T @ basis)
        if mode == 'init_raw':
            unit.A.weight.copy_(basis.T)
        elif mode == 'init_columns':
            basis = basis / basis.norm(dim=0, keepdim=True).clamp_min(1e-12) * original_norm
            unit.A.weight.copy_(basis.T)
        else:
            basis, _ = torch.linalg.qr(basis, mode='reduced')
            unit.A.weight.copy_(basis.T / math.sqrt(3.))


def attach(layer, task):
    if not layer.use_main_protect or not layer.protect_active:
        return
    units = [layer.S_lora[task]] + ([layer.P_lora[task]] if layer.moe else [])
    for unit in units:
        mode = layer.protect_mode
        if mode in ('right', 'left', 'bilateral', 'weighted_right', 'weighted_bilateral'):
            unit.protect_strength = layer.protect_strength
            weights = torch.ones_like(layer._protect_spectrum)
            if mode.startswith('weighted_'):
                weights = (layer._protect_spectrum / layer._protect_spectrum[0].clamp_min(1e-12)).sqrt()
            if mode != 'left':
                unit.protect_v = layer._protect_v.detach().clone() * weights.unsqueeze(0)
            if mode in ('left', 'bilateral', 'weighted_bilateral'):
                unit.protect_u = layer._protect_u.detach().clone() * weights.unsqueeze(0)
        if mode in ('gradient', 'gradient_right', 'gradient_left') and not getattr(unit, '_protect_hooks', False):
            u, v, strength = layer._protect_u, layer._protect_v, layer.protect_strength
            if unit.A.weight.requires_grad and mode != 'gradient_left':
                unit.A.weight.register_hook(lambda g, v=v, s=strength: g - s*(g @ v) @ v.T)
            if unit.B.weight.requires_grad and mode != 'gradient_right':
                unit.B.weight.register_hook(lambda g, u=u, s=strength: g - s*u @ (u.T @ g))
            if unit.B.weight.requires_grad and mode in ('gradient', 'gradient_right'):
                # A is frozen on later tasks. Pull the input-space projector
                # through A's row Gram so this rule still acts on trainable B.
                a = unit.A.weight.detach()
                gram_inv = torch.linalg.pinv(a @ a.T)
                metric = (a @ v) @ (a @ v).T @ gram_inv
                unit.B.weight.register_hook(lambda g, m=metric, s=strength: g - s*g @ m)
            unit._protect_hooks = True


def penalty(layer):
    if not layer.use_main_protect or not layer.protect_active or not layer.protect_loss_weight:
        return layer.qkv.weight.new_zeros(())
    task = layer.cur_task
    scales = layer.expert_scales(task)
    units = [layer.S_lora[task]] + ([layer.P_lora[task]] if layer.moe and task > 0 else [])
    # Exact right/left overlaps of the combined deployed update, including cross terms.
    a = torch.cat([unit.A_weight for unit in units], dim=0)
    b = torch.cat([scales[i]*unit.B_weight for i, unit in enumerate(units)], dim=1)
    right = b @ (a @ layer._protect_v.to(a))
    left = (layer._protect_u.to(b).T @ b) @ a
    core = layer._protect_u.to(b).T @ right
    kind = layer.protect_loss_type
    if kind == 'right': value = right.square().sum()
    elif kind == 'left': value = left.square().sum()
    elif kind == 'core': value = core.square().sum()
    elif kind == 'relative':
        # Per-entry pretrained energy reference, fixed before the first merge.
        reference = (layer._protect_energy / (b.shape[0]*a.shape[1])).clamp_min(1e-8)
        value = (right.square().sum() + left.square().sum()) / reference
    elif kind == 'spectral': value = core.diagonal().square().sum()
    elif kind == 'rotation':
        value = ((right-layer._protect_u.to(b)@core).square().sum() +
                 (left-core@layer._protect_v.to(a).T).square().sum())
    elif kind == 'weighted':
        weights = layer._protect_spectrum / layer._protect_spectrum[0].clamp_min(1e-12)
        value = ((right.square()*weights.unsqueeze(0)).sum() +
                 (left.square()*weights.unsqueeze(1)).sum())
    elif kind == 'factor_b':
        # Per-expert output-factor constraint; cannot cancel across experts.
        value = sum((layer._protect_u.to(unit.B_weight).T @
                     (scales[i]*unit.B_weight)).square().sum() for i,unit in enumerate(units))
    else: value = right.square().sum() + left.square().sum()
    return layer.protect_loss_weight * layer.protect_strength * value / b.shape[0]


def filter_merge(layer, delta):
    if layer.args.get('kp_merge_policy'):
        from utils.sculptlora_merge_sweep import filter_update
        delta = filter_update(layer, delta)
    mode = layer.protect_mode
    if layer.use_main_protect and layer.protect_active and mode in ('merge', 'merge_right', 'merge_left', 'merge_core'):
        u, v, s = layer._protect_u.to(delta), layer._protect_v.to(delta), layer.protect_strength
        if mode == 'merge_core':
            return delta - s*u @ (u.T @ delta @ v) @ v.T
        if mode != 'merge_right': delta = delta - s*u @ (u.T @ delta)
        if mode != 'merge_left': delta = delta - s*(delta @ v) @ v.T
    return delta
