"""kPLoRA's task lifecycle and PC map applied to an FFN linear layer."""
import torch
from torch import nn

from models.decomposed_sculptlora import Attention_LoRA, FrozenA_TrainableB, _random_fixed_A_init


class FFNLinearLoRA(Attention_LoRA):
    def __init__(self, linear, rank, n_tasks):
        super().__init__(linear.in_features, num_heads=1, r=rank, n_tasks=n_tasks)
        # Keep the inherited lifecycle's weight interface without retaining any
        # unused attention parameters. The pretrained linear is reused exactly.
        self.qkv = linear
        self.proj = nn.Identity()
        self.collect_current = False

    def _init_params(self, args):
        super()._init_params(args)
        self.use_pc = args.get('ffn_use_pc', self.use_pc)

    def before_task(self, task):
        self.cur_task = int(task)
        weight = self.qkv.weight
        for units, rank in ((self.S_lora, self.rank), (self.P_lora, self.p_rank)):
            a = _random_fixed_A_init(self.dim, rank, weight.device, weight.dtype)
            b = weight.new_zeros((self.qkv.out_features, rank))
            units[task] = FrozenA_TrainableB(
                self.dim, self.qkv.out_features, rank, a, b,
                pc_level=self.pc_level, pc_eps=self.pc_eps,
                pc_learnable_scale=self.pc_learnable_scale, use_pc=self.use_pc)
        for parameter in self.qkv.parameters():
            parameter.requires_grad_(False)

    def forward(self, x):
        if self.collect_current:
            self._acc_cov(x, which='cur')
        return self.qkv(x) + self._contrib_from_units(x, self.cur_task)
