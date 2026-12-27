import torch
import torch.nn as nn
from typing import Tuple
import math
from copy import deepcopy
import logging

def parse_bool(value):
    """Parse booleans from JSON or command-line strings without bool('false')."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        value = value.strip().lower()
        if value in ("true", "1", "yes", "y", "on"):
            return True
        if value in ("false", "0", "no", "n", "off"):
            return False
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    raise ValueError(f"Expected a boolean value, got {value!r}")


class FrozenA_TrainableB(nn.Module):
    """Frozen input basis A; train raw B through a differentiable PC map.

    B.weight is the optimizer parameter. B_weight is the effective matrix for
    BOTH forward and merging. For low LoRA ranks we use a small Gram eigensolve
    instead of the paper's approximate streaming power iteration. Only the top
    singular direction is detached; s(B)=||B v|| retains its gradient. This
    avoids iterative estimator drift between evaluation and materialization.
    """
    PC_COEFFICIENTS = {
        1: (1.507, -0.507),
        2: (2.083, -1.643, 0.560),
        3: (2.909, -4.649, 4.023, -1.283),
        4: (3.625, -9.261, 14.097, -10.351, 2.890),
    }

    def __init__(self, dim_in: int, dim_out: int, r: int,
                 A_init: torch.Tensor, B_init: torch.Tensor,
                 device=None, dtype=None, pc_level=2, pc_eps=1e-6,
                 pc_learnable_scale=True, pc_gamma_init=1.0, use_pc=False):
        super().__init__()
        if pc_level not in self.PC_COEFFICIENTS:
            raise ValueError("pc_level must be one of 1, 2, 3, 4")
        if not math.isfinite(pc_eps) or pc_eps <= 0:
            raise ValueError("pc_eps must be finite and positive")
        if not math.isfinite(pc_gamma_init) or pc_gamma_init < 0:
            raise ValueError("pc_gamma_init must be finite and non-negative")
        assert A_init.shape == (r, dim_in)
        assert B_init.shape == (dim_out, r)
        self.dim_in, self.dim_out, self.r = dim_in, dim_out, r
        self.pc_level, self.pc_eps = int(pc_level), float(pc_eps)
        self.use_pc = parse_bool(use_pc)
        self.pc_learnable_scale = parse_bool(pc_learnable_scale)
        self.register_buffer('protect_v', None)
        self.register_buffer('protect_u', None)
        self.protect_strength = 0.
        factory = dict(device=device if device is not None else A_init.device,
                       dtype=dtype if dtype is not None else A_init.dtype)
        self.A = nn.Linear(dim_in, r, bias=False, **factory)
        self.B = nn.Linear(r, dim_out, bias=False, **factory)
        self.pc_gamma = nn.Parameter(torch.full((), float(pc_gamma_init), **factory),
                                     requires_grad=self.use_pc and self.pc_learnable_scale)
        with torch.no_grad():
            self.A.weight.copy_(A_init.to(**factory))
            self.B.weight.copy_(B_init.to(**factory))
        self.set_trainable(True)

    def set_trainable(self, enabled: bool, train_a: bool = False):
        self.A.weight.requires_grad_(enabled and train_a)
        self.B.weight.requires_grad_(enabled)
        self.pc_gamma.requires_grad_(enabled and self.use_pc and self.pc_learnable_scale)

    @property
    def A_weight(self):
        a = self.A.weight
        if self.protect_v is not None:
            v = self.protect_v.to(a)
            a = a - self.protect_strength * (a @ v) @ v.T
        return a

    @property
    def B_weight(self):
        b = self._pc_B_weight
        if self.protect_u is not None:
            u = self.protect_u.to(b)
            b = b - self.protect_strength * u @ (u.T @ b)
        return b

    @property
    def _pc_B_weight(self):
        """Effective B; do not use raw B.weight for a deployed/merged update."""
        B = self.B.weight
        if not self.use_pc:
            return B
        if B.numel() == 0:
            return B * self.pc_gamma
        # Keep Gram products/polynomial cancellation out of fp16/bfloat16 AMP.
        with torch.autocast(device_type=B.device.type, enabled=False):
            W = B if B.dtype == torch.float64 else B.float()
            tall = W.shape[0] >= W.shape[1]
            with torch.no_grad():
                # Scale the eigensolve for very small/large raw weights.
                Z = W.detach() / W.detach().norm().clamp_min(self.pc_eps)
                gram = Z.T @ Z if tall else Z @ Z.T
                _, vectors = torch.linalg.eigh(gram)
                direction = vectors[:, -1].detach()
            projected = W @ direction if tall else W.T @ direction
            s = projected.norm().clamp_min(self.pc_eps)
            X = W / s
            gram = X.T @ X if tall else X @ X.T
            eye = torch.eye(gram.shape[0], device=W.device, dtype=W.dtype)
            coefficients = self.PC_COEFFICIENTS[self.pc_level]
            P = coefficients[-1] * eye
            for coefficient in reversed(coefficients[:-1]):
                P = gram @ P + coefficient * eye
            shaped = X @ P if tall else P @ X
            # At B=0 this is exactly zero, with finite nonzero derivative a0.
            effective = self.pc_gamma.to(W.dtype) * s.detach() * shaped
        return effective.to(B.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(torch.nn.functional.linear(x, self.A_weight), self.B_weight)


def _split_qkv_weight(qkv: nn.Linear) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    W = qkv.weight
    C = W.shape[1]
    return W[:C, :], W[C:2*C, :], W[2*C:, :]


def _merge_qkv_weight(qkv: nn.Linear, W_q: torch.Tensor, W_k: torch.Tensor, W_v: torch.Tensor):
    C = qkv.weight.shape[1]
    with torch.no_grad():
        qkv.weight[:C, :].copy_(W_q)
        qkv.weight[C:2*C, :].copy_(W_k)
        qkv.weight[2*C:, :].copy_(W_v)


def _random_fixed_A_init(dim: int, r: int, device, dtype) -> torch.Tensor:
    M = torch.randn(dim, r, device=device, dtype=dtype)
    Q, _ = torch.linalg.qr(M, mode="reduced")
    return Q.T.contiguous()  # (r, dim)


def _zero_B_init(dim: int, r: int, device, dtype) -> torch.Tensor:
    return torch.zeros(dim, r, device=device, dtype=dtype)


def _energy_merge(W0: torch.Tensor,
                  B_new: torch.Tensor,
                  A_fixed: torch.Tensor,
                  prev_matrix: torch.Tensor,
                  cur_matrix: torch.Tensor,
                  gamma: float,
                  eps: float,
                  out_type='merge',
                  s_rank=None) -> torch.Tensor:
    """
    Energy-aware LoRA merge.

    前 s_rank 个方向被视为历史稳定方向：
        使用 eta = g_prev / (g_prev + gamma * g_cur + eps) 抑制当前更新，减少遗忘。
    后 rank - s_rank 个方向被视为当前任务可塑方向：
        直接保留当前 B_new 更新，提高新任务学习能力。

    注意：s_rank 由 _init_lora_weight 中的自适应策略决定，并从 after_task 传入，
    保证初始化阶段和 merge 阶段使用同一个 s_rank。
    """

    device = B_new.device
    dtype = B_new.dtype
    r = A_fixed.shape[0]

    if s_rank is None:
        s_rank = r
    s_rank = int(max(0, min(int(s_rank), r)))

    s_rank=0

    P_prev = prev_matrix.to(device=device, dtype=dtype)
    P_cur = cur_matrix.to(device=device, dtype=dtype)

    out_cols = []
    eta_list = []

    # 前 s_rank 个方向：历史稳定方向，做能量感知 merge
    for i in range(s_rank):
    #for i in range(r):
        if out_type == 'merge':
            a_i = A_fixed[i].unsqueeze(0)

            g_prev = (a_i @ P_prev @ a_i.T).clamp_min(0.0).squeeze()
            g_cur = (a_i @ P_cur @ a_i.T).clamp_min(0.0).squeeze()

            eta = g_prev / (g_prev + float(gamma) * g_cur + eps)
            #print(eta)
            col = (1.0 - eta) * B_new[:, i]
            eta_list.append(eta.detach())
        else:
            col = B_new[:, i]

        out_cols.append(col)

    # 后 rank - s_rank 个方向：当前任务可塑方向，直接保留
    for i in range(s_rank, r):
        col = B_new[:, i]
        out_cols.append(col)

    out_cols = torch.stack(out_cols, dim=1).contiguous()
    return out_cols @ A_fixed  # (dim_out, dim_in)


def drift_regularization(A_fixed: torch.Tensor, B_new: torch.Tensor, ## A:r, D
                         prev_matrix: torch.Tensor, cur_matrix: torch.Tensor, eps: float) -> torch.Tensor:

    device = B_new.device
    dtype = B_new.dtype
    r = A_fixed.shape[0]

    P_prev = prev_matrix.to(device=device, dtype=dtype)
    P_cur = cur_matrix.to(device=device, dtype=dtype)

    G_prev = A_fixed @ P_prev @ A_fixed.T
    G_cur = A_fixed @ P_cur @ A_fixed.T ## r, r

    with torch.cuda.amp.autocast(enabled=False):
        mat = (G_prev.float() + G_cur.float())
        I = torch.eye(mat.size(-1), device=mat.device, dtype=mat.dtype)
        mat = mat + (eps + 1e-5) * I
        inv_mat = torch.linalg.pinv(mat)
        loss = torch.trace(B_new @ (inv_mat @ G_prev.float()) @ B_new.T)

        return loss.to(G_prev.dtype)


class Attention_LoRA(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None,
                 attn_drop=0.0, proj_drop=0.0, r=64, n_tasks=10, eps=1e-12):
        super().__init__()
        self.num_heads = num_heads
        self.dim = dim
        self.qkv_bias = qkv_bias
        self.rank = r
        self.p_rank = r
        self.n_tasks = n_tasks
        self.eps = float(eps)

        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.S_lora = nn.ModuleList([None for _ in range(n_tasks)])
        self.P_lora = nn.ModuleList([None for _ in range(n_tasks)])
        self.moe = False
        self.lora_router = nn.ParameterList([None for _ in range(n_tasks)])
        self.slora_gamma_logits = nn.ParameterList()
        self.learnable_slora_gamma = False

        self.sigmoid = torch.nn.Sigmoid()

        self.n_cur_matrix = 0
        self.cur_matrix = torch.zeros(dim, dim)
        self.n_init_matrix = 0
        self.init_matrix = torch.zeros(dim, dim)
        self.cur_feats = []

        self.cur_output = torch.zeros(dim, dim)

        self.prev_matrix = torch.zeros(dim, dim)
        self.prev_output = torch.zeros(dim, dim)
        self.cur_task = 0

        self.merge_gamma = 5.0
        self.lora_eps = 1e-5

        self.feature_list = []

        # adaptive s_rank settings; overwritten by _init_params(args) when provided
        self.adaptive_srank = 1
        self.min_s_rank = 8
        self.max_s_rank = max(1, self.rank - 1)
        self.srank_energy_threshold = 0.85
        self.srank_overlap_threshold = 0.30
        self.current_s_rank = self.rank
        self.current_p_rank = 0
        self.tau_e=0.8
        self.use_pc = False
        # Keep the original energy-aware recalibration available for explicit
        # ablations, but allow standard LoRA materialization (W += B @ A).
        self.closed_form_merge = True
        self.use_main_protect = True
        self.main_protect_strength = 0.5
        self.RRS = True
        self.pc_level = 2
        self.pc_eps = 1e-6
        self.pc_learnable_scale = True
        self.train_ab = False

        self.pretrain_k = None
        self.U_w = None
        self.V_w = None

    def _init_params(self, args):

        self.args = args
        # Polynomial spectral compensation is enabled by default; individual
        # experiment configs can still explicitly disable it with use_pc=false.
        self.use_pc = parse_bool(args.get("use_pc", True))
        self.closed_form_merge = parse_bool(args.get("closed_form_merge", True))
        self.use_main_protect = parse_bool(args.get("use_main_protect", True))
        self.main_protect_strength = float(args.get("main_protect_strength", 0.5))
        from utils.sculptlora_initialization import INIT_MODES
        self.kplora_init_mode = args.get('kplora_init_mode', 'legacy')
        if self.kplora_init_mode not in INIT_MODES:
            raise ValueError('Unsupported kplora_init_mode')
        from utils.sculptlora_protection import configure
        configure(self, args)
        if not 0.0 <= self.main_protect_strength <= 1.0:
            raise ValueError("main_protect_strength must be in [0, 1]")
        self.RRS = parse_bool(args.get("RRS", True))
        # CLI options use ``None`` as a sentinel so JSON values are not
        # overwritten by parser defaults. Treat both a missing key and an
        # explicit None as the intended SculptLoRA defaults.
        pc_level = args.get("pc_level")
        pc_eps = args.get("pc_eps")
        pc_learnable_scale = args.get("pc_learnable_scale")
        pc_gamma_init = args.get("pc_gamma_init")
        self.pc_level = int(2 if pc_level is None else pc_level)
        self.pc_eps = float(1e-6 if pc_eps is None else pc_eps)
        self.pc_learnable_scale = parse_bool(
            True if pc_learnable_scale is None else pc_learnable_scale)
        self.pc_gamma_init = float(1.0 if pc_gamma_init is None else pc_gamma_init)
        self.train_ab = parse_bool(args.get("train_ab", False))
        energy_switch = args.get("update_energy_reg")
        balance_switch = args.get("update_spectrum_balance")
        self.update_energy_reg_weight = (float(args.get("paper_capacity", 0.)) if energy_switch is None
                                        else (0.0001 if parse_bool(energy_switch) else 0.))
        # Spectrum balance is opt-in. ``paper_balance`` only takes effect when
        # the switch is explicitly enabled.
        if balance_switch is None:
            self.update_spectrum_balance_weight = float(args.get("paper_balance", 0.0))
        else:
            self.update_spectrum_balance_weight = (
                float(args.get("paper_balance", 0.003))
                if parse_bool(balance_switch) else 0.0
            )
        self.update_energy_reg_decay = float(args.get("paper_capacity_decay", 0.)) if energy_switch is None else 0.
        for value in (self.update_energy_reg_weight, self.update_spectrum_balance_weight,
                      self.update_energy_reg_decay):
            if not math.isfinite(value) or value < 0:
                raise ValueError("Update spectral regularization weights/decay must be finite and nonnegative")
        self.lora_eps = args["lora_eps"]
        default_tau_e = 0.5 if parse_bool(args.get("sculptlora_init", False)) else 0.8
        self.tau_e = float(args.get("tau_e", default_tau_e))
        raw_s_rank = args.get("s_rank")
        self.s_rank = 0 if raw_s_rank is None else int(raw_s_rank)
        self.slora_gamma = args["slora_gamma"]
        self.plora_gamma = args["plora_gamma"]
        self.merge_gamma = args["merge_gamma"]
        self.use_slora=True
        self.moe = parse_bool(args.get('moe', False))
        self.use_plora = self.moe
        self.router_sum = float(args.get('router_sum', 2.0))
        if not math.isfinite(self.router_sum) or self.router_sum <= 0:
            raise ValueError('router_sum must be finite and positive')
        self.learnable_slora_gamma = parse_bool(args.get("learnable_slora_gamma", False))
        if self.moe:
            # Fixed expert scales; only the softmax router learns mixing.
            self.slora_gamma, self.plora_gamma = 0.5, 0.5
            self.learnable_slora_gamma = False
        if self.learnable_slora_gamma:
            initial_gamma = float(self.slora_gamma)
            if not 0.0 < initial_gamma < 1.0:
                raise ValueError("learnable slora_gamma requires an initial value in (0, 1)")
            logit = math.log(initial_gamma / (1.0 - initial_gamma))
            self.slora_gamma_logits = nn.ParameterList([
                nn.Parameter(torch.tensor(logit), requires_grad=False)
                for _ in range(self.n_tasks)
            ])

        # =========================================================
        # Adaptive s_rank config
        # =========================================================
        # adaptive_srank=False 时，仍然使用原始固定 self.s_rank。
        # adaptive_srank=True 时，每层每个 task 根据 M_prev/M_cur 自动决定 s_rank。

        self.adaptive_srank = args["adaptive_srank"]
        self.min_s_rank = 8
        self.max_s_rank = self.rank
        self.srank_energy_threshold = float(args.get("srank_energy_threshold", 0.90))
        self.srank_overlap_threshold = float(args.get("srank_overlap_threshold", 0.30))
        self.current_s_rank = int(max(1, min(self.s_rank, self.rank)))
        self.current_p_rank = int(max(0, self.rank - self.current_s_rank))

        if not self.moe and self.use_slora and self.use_plora and args.get("avg", False):
            self.slora_gamma = self.slora_gamma * 0.5
            self.plora_gamma = self.plora_gamma * 0.5

        return

    def slora_gamma_for_task(self, task):
        if self.learnable_slora_gamma:
            return torch.sigmoid(self.slora_gamma_logits[task])
        return float(self.slora_gamma)

    def update_spectral_regularization(self):
        """Regularize the deployed current-task update, including PC and gamma.

        Small factor Grams give tr(G) and tr(G^2) without a full weight SVD.
        Recomputed each call so train_ab and PC remain differentiable.
        """
        zero = self.qkv.weight.new_zeros(())
        if self.cur_task == 0 or not (self.update_energy_reg_weight or self.update_spectrum_balance_weight):
            return zero
        unit = self.S_lora[self.cur_task]
        a = unit.A_weight
        b = self.slora_gamma_for_task(self.cur_task) * unit.B_weight
        if self.moe:
            scales = self.expert_scales(self.cur_task)
            other = self.P_lora[self.cur_task]
            a = torch.cat((unit.A_weight, other.A_weight), dim=0)
            b = torch.cat((scales[0] * unit.B_weight, scales[1] * other.B_weight), dim=1)
        # Disable AMP for the small Gram products and concentration subtraction.
        with torch.autocast(device_type=a.device.type, enabled=False):
            dtype = torch.float64 if a.dtype == torch.float64 else torch.float32
            a, b = a.to(dtype), b.to(dtype)
            product = (b.T @ b) @ (a @ a.T)
            energy = product.trace().clamp_min(0.)
            loss = self.update_energy_reg_weight * (self.cur_task + 1) ** self.update_energy_reg_decay * energy / b.shape[0]
            if self.update_spectrum_balance_weight:
                rank = a.shape[0]
                spread = ((product * product.T).sum() - energy.square() / rank).clamp_min(0.)
                loss = loss + self.update_spectrum_balance_weight * rank * spread / (energy.square() + 1e-8)
        return loss

    def spectral_plasticity_loss(self):
        """
        Penalize LoRA updates in the pretrained principal right subspace.

        Assumptions:
            delta_W = B @ A
            V_w has orthonormal columns: V_w.T @ V_w = I

        Loss:
            lambda_s * ||B @ A @ V_w||_F^2

        Equivalent to:
            lambda_s * ||delta_W @ (V_w @ V_w.T)||_F^2
        """
        task = self.cur_task
        A = self.S_lora[task].A.weight  # [rank, in_features]
        B = self.S_lora[task].B.weight  # [out_features, rank]

        lambda_s = float(self.tau_e)

        if self.V_w is None or lambda_s == 0.0:
            return B.new_zeros((), dtype=torch.float32)

        if lambda_s < 0.0:
            raise ValueError("lambda_s must be non-negative.")

        # Compute the regularizer in FP32 even under autocast.
        # Casting A/B preserves their gradient paths.
        with torch.autocast(device_type=A.device.type, enabled=False):
            A_fp32 = A.float()
            B_fp32 = B.float()

            # The pretrained reference subspace is fixed.
            V = self.V_w.detach().to(
                device=A.device,
                dtype=torch.float32,
            )  # [in_features, k]

            # Avoid constructing BA and the full projection matrix.
            A_V = A_fp32 @ V  # [rank, k]
            stable_update = B_fp32 @ A_V  # [out_features, k]

            loss_stable = stable_update.square().sum()

        return lambda_s * loss_stable

    def b_orthogonality_loss(self):
        """Mean squared cosine similarity between current LoRA-B columns."""
        B = self.S_lora[self.cur_task].B_weight
        if B.shape[1] < 2:
            return B.new_zeros(())
        with torch.autocast(device_type=B.device.type, enabled=False):
            columns = torch.nn.functional.normalize(B.float(), dim=0, eps=1e-6)
            gram = columns.T @ columns
            off_diag = gram - torch.diag_embed(gram.diagonal())
            return off_diag.square().sum() / (B.shape[1] * (B.shape[1] - 1))

    def _build_pretrained_subspace(self, W0: torch.Tensor, k: int):

        """
        Extract top-k singular subspace of pretrained weight.
        Keep same device as W0.
        Also report ranks required for different energy preservation ratios.
        """

        device = W0.device

        W0 = W0.to(
            device=device,
            dtype=torch.float32
        )

        # SVD
        U, S, V = torch.svd_lowrank(
            W0,
            q=min(k + 200, min(W0.shape))
        )

        # ================================
        # Energy preservation rank analysis
        # ================================

        energy = S ** 2
        total_energy = energy.sum()

        cumulative_energy = torch.cumsum(energy, dim=0)

        ratios = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95]

        rank_dict = {}

        for ratio in ratios:
            threshold = ratio * total_energy

            rank = torch.searchsorted(
                cumulative_energy,
                threshold
            ).item() + 1

            rank_dict[ratio] = rank

        # print("\n========== Singular Energy Analysis ==========")
        # print(f"Weight shape: {W0.shape}")
        # print(f"Total singular values: {len(S)}")

        for ratio, rank in rank_dict.items():
            pass  # Diagnostic output disabled.
            # print(
                # f"{int(ratio * 100)}% energy preserved rank: {rank}"
            # )

        # print("============================================\n")

        # save statistics
        self.energy_rank = rank_dict

        # original top-k subspace
        self.U_w = U[:, :k].detach().to(device)
        self.V_w = V[:, :k].detach().to(device)

        self.pretrain_k = k

    def _acc_cov(self, x: torch.Tensor, which: str):
        xt = x.detach()
        B, N, C = xt.shape ## B, 197, 768
        # self.feature_list.append(xt.cpu())
        X = xt.reshape(B * N, C)
        cov = X.T @ X
        if which == "clean":
            total = self.n_init_matrix * self.init_matrix + cov.cpu()
            self.n_init_matrix += B * N
            self.init_matrix = total / max(self.n_init_matrix, 1)
        elif which == 'cur':
            total = self.n_cur_matrix * self.cur_matrix + cov.cpu()
            self.n_cur_matrix += B * N
            self.cur_matrix = total / max(self.n_cur_matrix, 1)
        return

    def _class_wise_cov(self, targets: torch.Tensor):

        # feature_mat = torch.cat(self.feature_list, dim=0)
        # targets = torch.cat(targets, dim=0).cpu() ## Nt, 197, 768

        # cov_list = []
        # for label in targets.unique():
        #     cls_features = feature_mat[targets == label] ## Nc, 197, 768
        #     Bc, N, C = cls_features.shape
        #     cls_features = cls_features.reshape(Bc * N, C)
        #     cls_cov = (cls_features.T @ cls_features) / Bc
        #     cov_list.append(cls_cov)

        # self.cur_matrix = torch.stack(cov_list).mean(dim=0)
        self.feature_list = []
        return


    def before_task(self, task: int):

        t = int(task)
        self.cur_task = t
        if self.moe:
            self.lora_router[t] = nn.Parameter(self.qkv.weight.new_zeros(2), requires_grad=False)
        device = next(self.parameters()).device
        dtype = self.qkv.weight.dtype
        rs = self.rank
        rp = self.p_rank

        # init P_q / P_v
        A_rand_pq = _random_fixed_A_init(self.dim, rs, device, dtype)
        B_zero_pq = _zero_B_init(self.dim*3, rs, device, dtype)
        self.S_lora[t] = FrozenA_TrainableB(self.dim, self.dim*3, rs, A_rand_pq, B_zero_pq, device=device, dtype=dtype,
                                              pc_level=self.pc_level, pc_eps=self.pc_eps,
                                              pc_learnable_scale=self.pc_learnable_scale,
                                              pc_gamma_init=self.pc_gamma_init, use_pc=self.use_pc)

        A_rand_pq = _random_fixed_A_init(self.dim, rp, device, dtype)
        B_zero_pq = _zero_B_init(self.dim*3, rp, device, dtype)
        self.P_lora[t] = FrozenA_TrainableB(self.dim, self.dim*3, rp, A_rand_pq, B_zero_pq, device=device, dtype=dtype,
                                              pc_level=self.pc_level, pc_eps=self.pc_eps,
                                              pc_learnable_scale=self.pc_learnable_scale,
                                              pc_gamma_init=self.pc_gamma_init, use_pc=self.use_pc)

        # freeze backbone
        for p in self.qkv.parameters(): p.requires_grad_(False)
        for p in self.proj.parameters(): p.requires_grad_(False)

    def set_task_and_stage(self, task: int, layer_idx: int, stage: int = 0):

        self.cur_task = int(task)
        if self.moe:
            # Copy the completed kpLoRA initialization, including random/RRS
            # paths, so the two experts start with exactly the same input basis.
            with torch.no_grad():
                self.P_lora[task].A.weight.copy_(self.S_lora[task].A.weight)
            for index, router in enumerate(self.lora_router):
                if router is not None:
                    router.requires_grad_(index == task and task > 0)
        for p in self.qkv.parameters(): p.requires_grad_(False)
        for p in self.proj.parameters(): p.requires_grad_(False)

        for index, gamma_logit in enumerate(self.slora_gamma_logits):
            gamma_logit.requires_grad_(index == task)

        # Freeze history; by default only the first task jointly trains its A
        # and B. ``train_ab`` enables joint A/B training for every task.
        for units in (self.S_lora, self.P_lora):
            for unit in units:
                if unit is not None:
                    unit.set_trainable(False)
        if task == 0 or (not self.use_slora and not self.use_plora):
            self.S_lora[task].set_trainable(True, train_a=(task == 0 or self.train_ab))
        else:
            self.S_lora[task].set_trainable(self.use_slora, train_a=self.train_ab)
            self.P_lora[task].set_trainable(self.use_plora, train_a=self.train_ab)

        from utils.sculptlora_protection import attach
        attach(self, task)

        return

    @torch.no_grad()
    def after_task(self, task: int):

        t = int(task)
        device = next(self.parameters()).device
        dtype = self.qkv.weight.dtype

        def merge(W0, A, B, out_type: str = 'merge'):
            if not self.closed_form_merge:
                # Standard LoRA merge.  Do not apply LoDA/SculptLoRA's
                # energy-based closed-form recalibration in this mode.
                return (W0 + B @ A).contiguous()
            # 使用 _init_lora_weight 中已经确定好的 s_rank，保证 init 和 merge 一致
            merge_s_rank = getattr(self, "current_s_rank", getattr(self, "s_rank", self.rank))
            W_merged = _energy_merge(W0, B, A,
                                     self.prev_matrix,
                                     self.cur_matrix,
                                     self.merge_gamma,
                                     self.eps,
                                     out_type=out_type,
                                     s_rank=merge_s_rank)
            return (W0 + W_merged.clone()).contiguous()

        if self.use_slora or self.use_plora:
            slora_gamma = self.slora_gamma_for_task(t); plora_gamma = float(self.plora_gamma)
            if self.moe:
                slora_gamma, plora_gamma = self.expert_scales(t)

            if task == 0:
                W = merge(self.qkv.weight,
                          self.S_lora[t].A_weight.detach(),
                          slora_gamma*self.S_lora[t].B_weight.detach(), out_type='add')
            elif task >= 1:
                W = merge(self.qkv.weight,
                          self.S_lora[t].A_weight.detach(),
                          slora_gamma*self.S_lora[t].B_weight.detach(), out_type='merge')
                if self.moe:
                    W = merge(W, self.P_lora[t].A_weight.detach(),
                              plora_gamma*self.P_lora[t].B_weight.detach(), out_type='add')

            from utils.sculptlora_protection import filter_merge
            W = self.qkv.weight + filter_merge(self, W - self.qkv.weight)
            self.qkv.weight.data.copy_(W.to(device, dtype))
            self.S_lora[t].B.weight.zero_()
            self.S_lora[t].set_trainable(False)
            self.P_lora[t].B.weight.zero_()
            self.P_lora[t].set_trainable(False)
            if self.learnable_slora_gamma:
                self.slora_gamma_logits[t].requires_grad_(False)
            if self.moe:
                self.lora_router[t].requires_grad_(False)

        return None

    def expert_scales(self, task):
        """Layer/task softmax routing, matching MoE2LoRA's single first task."""
        if not self.moe or task == 0:
            return self.slora_gamma_for_task(task), 0.0 if task == 0 else float(self.plora_gamma)
        weights = torch.softmax(self.lora_router[task], dim=0) * self.router_sum
        return weights[0] * self.slora_gamma_for_task(task), weights[1] * float(self.plora_gamma)

    def _contrib_from_units(self, x: torch.Tensor, t_idx: int) -> torch.Tensor:
        unit_S = self.S_lora[t_idx]; unit_P = self.P_lora[t_idx]
        if self.moe:
            scales = self.expert_scales(t_idx)
            return scales[0] * unit_S(x) + (scales[1] * unit_P(x) if t_idx > 0 else 0.)
        if not self.use_slora and not self.use_plora:
            x = unit_S(x)
        else:
            slora_gamma = self.slora_gamma_for_task(t_idx); plora_gamma = float(self.plora_gamma)

            if t_idx == 0:
                x = slora_gamma*unit_S(x)
            else:
                x = slora_gamma*unit_S(x) + plora_gamma*unit_P(x)
        return x

    def _get_reg_loss(self, task):

        t = int(task)

        loss =\
        drift_regularization(self.S_lora[t].A_weight.detach(),
                             self.S_lora[t].B_weight.detach(),
                             self.prev_matrix,
                             self.cur_matrix,
                             self.eps)

        return loss


    def forward(self, x: torch.Tensor, task: int, register_hook: bool = False,
                get_feat: bool = False, get_cur_feat: bool = False):

        if get_cur_feat:
            self._acc_cov(x, which="cur")

        Bsz, N, C = x.shape
        qkv:torch.Tensor = self.qkv(x) + self._contrib_from_units(x, task)
        qkv:torch.Tensor = qkv.reshape(Bsz, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)

        q, k, v = qkv.unbind(0)
        x = torch.nn.functional.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.attn_drop.p if self.training else 0.,
        )

        x = x.transpose(1, 2).reshape(Bsz, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)

        return x



######  主空间保护-LORA(随机版本)
    def _init_lora_weight2(self, task, layer_idx: int = 0):
        lora_init_scale = 3.0
        M_cur = self.cur_matrix
        M_prev = self.prev_matrix
        rank = self.rank
        device = self.qkv.weight.device
        total_matrix = (M_cur + M_prev).to(device=device)
        k = 32
        if self.U_w is None or self.V_w is None:
            W0 = self.qkv.weight.detach()
            self._build_pretrained_subspace(W0, k)
        if task == 0:
            #nn.init.kaiming_uniform_(self.S_lora[task].A.weight, a=math.sqrt(3))
            R = torch.randn(self.dim, rank, device=device, dtype=torch.float32)
            Q, _ = torch.linalg.qr(R, mode="reduced")  # Q: [dim, rank]
            A_init = Q[:, :rank].T  # [rank, dim]
            self.S_lora[task].A.weight.data.copy_(
                A_init.to(device=self.S_lora[task].A.weight.device,
                          dtype=self.S_lora[task].A.weight.dtype) / math.sqrt(lora_init_scale))
            return
        V_w = self.V_w.to(device=device, dtype=total_matrix.dtype)
        P_v = V_w @ V_w.T
        I = torch.eye(P_v.shape[0], device=device, dtype=total_matrix.dtype)
        R = torch.empty( P_v.shape[0], P_v.shape[0],device=device,dtype=total_matrix.dtype)
        nn.init.kaiming_uniform_(R)
        R = (I - self.tau_e*P_v) @ R
        Q, _ = torch.linalg.qr(R)
        #U_cur, S_cur, V_cur = torch.svd_lowrank(total_matrix.to(torch.float32),q=rank + 10)
        A_init = Q[:, :rank ]
        A_init = A_init.to(device=device,dtype=total_matrix.dtype)
        self.S_lora[task].A.weight.data.copy_(
            A_init.T.to(device=self.S_lora[task].A.weight.device, dtype=self.S_lora[task].A.weight.dtype)
            / math.sqrt(lora_init_scale))

######  主空间保护-LORA使用特征矩阵
    def _init_lora_weight2(self, task, layer_idx: int = 0):
        lora_init_scale = 3.0
        M_cur = self.cur_matrix
        M_prev = self.prev_matrix
        self.pretrain_k = 32
        rank = 32
        device = self.qkv.weight.device
        # Task 0: use total covariance top-rank directions.
        # =========================================================
        total_matrix = (M_cur + M_prev).to(device=device)
        if task == 0:
            s_rank = rank
            U, S, V = torch.svd_lowrank(total_matrix, q=rank + 10)
            self.S_lora[task].A.weight.data.copy_(
                U[:, :s_rank].T.to(
                    device=self.S_lora[task].A.weight.device,
                    dtype=self.S_lora[task].A.weight.dtype
                ) / math.sqrt(lora_init_scale)
            )
            return
        s_rank = 32

        # 3. Historical stable subspace
        # =========================================================
        k = 32
        if self.U_w is None or self.V_w is None:
            W0 = self.qkv.weight.detach()
            self._build_pretrained_subspace(W0, k)

        V_w = self.V_w.to(device=device, dtype=total_matrix.dtype)
        P_v = V_w @ V_w.T
        I = torch.eye(P_v.shape[0], device=device, dtype=total_matrix.dtype)
        total_matrix = (I - P_v) @ total_matrix
        U_cur, S_cur, V_cur = torch.svd_lowrank(total_matrix.to(torch.float32),q=rank + 10)
        A_init = U_cur[:, :s_rank ]
        A_init = A_init.to(device=device,dtype=total_matrix.dtype)
        self.S_lora[task].A.weight.data.copy_(
            A_init.T.to(device=self.S_lora[task].A.weight.device, dtype=self.S_lora[task].A.weight.dtype)
            / math.sqrt(lora_init_scale))

#####白化

    @torch.no_grad()
    def _init_lora_weight(self, task, layer_idx: int = 0):
        if parse_bool(self.args.get("sculptlora_init", False)):
            self._init_lora_weight_sculptlora(task, layer_idx)
            return
        if self.args.get('kplora_simple_init'):
            from utils.sculptlora_simple_init import initialize as simple_initialize
            simple_initialize(self, task, self.args['kplora_simple_init'])
            return
        from utils.sculptlora_protection import initialize
        enabled = self.use_main_protect
        outer_scale_only = enabled and self.protect_mode == 'complement'
        self._init_allowed_basis = None
        self._init_history_filter = None
        mode = getattr(self, 'kplora_init_mode', 'legacy')
        if self.protect_mode != 'legacy':
            self.use_main_protect = False
        try:
            if task > 0 and mode != 'legacy':
                from utils.sculptlora_initialization import initialization_basis
                if mode in ('weight_residual', 'union_null') and (
                        not enabled or self.protect_mode != 'complement'):
                    raise ValueError('Hard protected initializers require complement protection')
                if mode == 'history_preserving':
                    if not enabled or self.protect_mode != 'complement':
                        raise ValueError('History-preserving recipes require complement main protection')
                    from utils.sculptlora_history_initialization import history_initialization, DEFAULT_RECIPE
                    basis, allowed, self._init_history_filter = history_initialization(
                        self.cur_matrix.to(self.qkv.weight.device), self.prev_matrix,
                        self.rank, getattr(self, '_protect_v', None),
                        self.args.get('kplora_init_recipe', DEFAULT_RECIPE),
                        rational_beta=self.args.get('bounded_rational_beta'),
                        history_filter_enabled=parse_bool(
                            self.args.get('kplora_init_history_filter', True)))
                else:
                    basis, allowed = initialization_basis(
                        mode, self.cur_matrix.to(self.qkv.weight.device), self.prev_matrix,
                        self.rank, pretrained=getattr(self, '_protect_v', None))
                self._init_allowed_basis = allowed
                self.S_lora[task].A.weight.copy_(
                    basis.T.to(self.S_lora[task].A.weight) /
                    math.sqrt(1.0 if outer_scale_only else 3.0))
            else:
                self._init_lora_weight_base(task, layer_idx,
                                           lora_init_scale=1.0 if outer_scale_only else 3.0)
        finally:
            self.use_main_protect = enabled
        initialize(self, task, layer_idx)
        if outer_scale_only and not self.protect_active:
            # Layers outside the selected scope still need the final scale.
            self.S_lora[task].A.weight.div_(math.sqrt(3.0))

    @torch.no_grad()
    def _init_lora_weight_sculptlora(self, task, layer_idx: int = 0):
        """Initialize SculptLoRA with random orthogonal/complement bases."""
        del layer_idx
        lora_init_scale = 3.0
        rank = int(self.rank)
        device = self.qkv.weight.device
        if self.U_w is None or self.V_w is None:
            self._build_pretrained_subspace(self.qkv.weight.detach(), 32)

        if task == 0:
            random_matrix = torch.randn(
                self.dim, rank, device=device, dtype=torch.float32)
            basis, _ = torch.linalg.qr(random_matrix, mode="reduced")
        else:
            v = self.V_w.to(device=device, dtype=self.qkv.weight.dtype)
            projector = v @ v.T
            identity = torch.eye(self.dim, device=device, dtype=v.dtype)
            random_matrix = torch.empty(
                self.dim, self.dim, device=device, dtype=v.dtype)
            nn.init.kaiming_uniform_(random_matrix)
            random_matrix = (identity - self.tau_e * projector) @ random_matrix
            basis, _ = torch.linalg.qr(random_matrix, mode="reduced")

        self.S_lora[task].A.weight.copy_(
            basis[:, :rank].T.to(
                device=self.S_lora[task].A.weight.device,
                dtype=self.S_lora[task].A.weight.dtype,
            ) / math.sqrt(lora_init_scale))

    def _init_lora_weight_base(self, task, layer_idx: int = 0, lora_init_scale: float = 3.0):
        device = self.qkv.weight.device
        M_cur, M_prev = self.cur_matrix, self.prev_matrix
        rank = int(self.rank)
        total_matrix = M_cur + M_prev
        k = 32
        if self.use_main_protect and (self.U_w is None or self.V_w is None):
            W0 = self.qkv.weight.detach()
            self._build_pretrained_subspace(W0, k)

        if task == 0:
            s_rank = rank
            if not self.RRS:
                # Complement protection applies its scale after the final QR.
                A0 = _random_fixed_A_init(self.dim, rank, device, total_matrix.dtype)
                self.S_lora[task].A.weight.data.copy_(
                    A0.to(device=self.S_lora[task].A.weight.device,
                          dtype=self.S_lora[task].A.weight.dtype) / math.sqrt(lora_init_scale))
                return
            U, S, V = torch.svd_lowrank(total_matrix, q=rank + 10)
            self.S_lora[task].A.weight.data.copy_(
                U[:, :s_rank].T.to(device=self.S_lora[task].A.weight.device,dtype=self.S_lora[task].A.weight.dtype
                ) / math.sqrt(lora_init_scale) )
            return
        def _get_L(M, eps: float = 1e-12, max_tries=100):
            M = M.to(dtype=torch.float32)
            I = torch.eye(M.size(0), device=M.device, dtype=M.dtype)
            for _ in range(max_tries):
                try:
                    return eps, torch.linalg.cholesky(M + eps * I)
                except RuntimeError:
                    eps *= 10
            raise RuntimeError("Matrix not SPD even after regularization")

        if not self.RRS:
            A0 = _random_fixed_A_init(self.dim, rank, device, total_matrix.dtype)
            self.S_lora[task].A.weight.data.copy_(
                A0.to(device=self.S_lora[task].A.weight.device,
                      dtype=self.S_lora[task].A.weight.dtype) / math.sqrt(lora_init_scale))
            return

        chol_eps, L = _get_L(M_prev)
        # Historical covariance can remain on CPU while the current task
        # runs on CUDA; all whitening and back-mapping tensors must match.
        L = L.to(device=device, dtype=torch.float32)
        L_inv = torch.linalg.inv(L)
        A_white = L_inv @ M_cur.to(device=L.device, dtype=L.dtype) @ L_inv.T

        # Select the plastic directions in whitened coordinates first.  The
        # whitening changes the metric, so these vectors must be mapped back
        # through L^{-T} before they can be used as LoRA input directions.
        # QR removes the metric-dependent scale and makes the frozen A basis
        # orthonormal in the original coordinates, matching dLoRA's path.
        _, _, V_res = torch.svd_lowrank(A_white, q=rank + 10)
        V_top = V_res[:, :rank]
        A_original = torch.linalg.solve(L.T, V_top)
        # The pretrained input subspace is defined in original coordinates.
        # Suppress its component only after back-mapping, then restore an
        # orthonormal basis with QR.
        if self.use_main_protect and self.V_w is not None:
            V_w = self.V_w.to(device=device, dtype=A_original.dtype)
            A_original = A_original - self.main_protect_strength * (
                V_w @ (V_w.T @ A_original))
        A_original, _ = torch.linalg.qr(A_original, mode="reduced")
        A_init = A_original  # [dim, rank]

        self.S_lora[task].A.weight.data.copy_(
            A_init.T.to(device=self.S_lora[task].A.weight.device,dtype=self.S_lora[task].A.weight.dtype
            ) / math.sqrt(lora_init_scale))



    def _process_feature_mat(self):

        M_cur, M_prev = self.cur_matrix, self.prev_matrix
        self.prev_matrix = self.prev_matrix + deepcopy(M_cur)
        #self.cur_matrix.zero_()
        #self.n_cur_matrix = 0

   
