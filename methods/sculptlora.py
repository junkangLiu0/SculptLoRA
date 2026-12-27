import torch
from torch import optim
from torch.nn import functional as F
from torch.utils.data import DataLoader

import copy
import logging
import numpy as np
from tqdm import tqdm
import math
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from methods.base import BaseLearner

# Standalone SculptLoRA learner. This file owns the complete training lifecycle;
# it does not subclass or import another algorithm learner.
from utils.token_prototypes import TokenPrototypeMixin
from utils.toolkit import tensor2numpy
from utils.evaluation_schedule import should_evaluate_task
from models.network_sculptlora import MANet
from models.decomposed_sculptlora import Attention_LoRA, parse_bool
# from models.decomposed_lora_kv import Attention_LoRA

from models.functions import mixup, cutmix
from utils.schedulers import CosineSchedule
from torch.distributions.multivariate_normal import MultivariateNormal
from utils.toolkit import count_parameters
from models.losses import AngularPenaltySMLoss
import re
import time


class Learner(TokenPrototypeMixin, BaseLearner):
    """Self-contained SculptLoRA continual learner."""

    def __init__(self, args):
        args = dict(args)
        # Keep older experiment files usable: these options belong to the
        # optional random-projection/initialization paths and are not required
        # by the default SculptLoRA recipe.
        args.setdefault('M', 0)
        args.setdefault('use_RP', False)
        args.setdefault('kplora_simple_init', False)
        args.setdefault('adaptive_srank', False)
        # Keep SculptLoRA's programmatic construction consistent with main.py:
        # --use_muon true selects Muon, while --use_muon false disables a
        # Muon setting from the JSON configuration.
        requested_muon = args.get('use_muon')
        if requested_muon is not None:
            muon_enabled = parse_bool(requested_muon)
            if muon_enabled and args.get('optim') != 'muon':
                args['optim'] = 'muon'
            elif not muon_enabled and args.get('optim') == 'muon':
                args['optim'] = 'sgd'
        args['use_muon'] = args.get('optim') == 'muon'
        if parse_bool(args.get('bounded_rational_filter', False)) or parse_bool(args.get('bounded_rational_mix_only', False)):
            args.update(kplora_init_mode='history_preserving',
                        kplora_init_recipe='rational_05',
                        use_main_protect=True, main_protect_mode='complement')
        # One timestamp per run: all tasks update the same output archive.
        # Parallel runs must never share spectrum or checkpoint filenames.
        self.run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_" + uuid4().hex
        args["use_pc"] = parse_bool(args.get("use_pc", True))
        args["use_main_protect"] = parse_bool(args.get("use_main_protect", True))
        prototype_switch = args.get("use_visual_prototypes")
        args["use_visual_prototypes"] = True if prototype_switch is None else parse_bool(prototype_switch)
        args["ca_plus"] = parse_bool(args.get("ca_plus", False))
        self.use_pc = args["use_pc"]
        self.use_main_protect = args["use_main_protect"]
        args["train_ab"] = parse_bool(args.get("train_ab", False))
        super().__init__(args)
        self._network = MANet(args)
        for module in self._network.modules():
            if isinstance(module, Attention_LoRA):
                module._init_params(args)

        self.args = args
        self.optim = args["optim"]
        self.EPSILON = args["EPSILON"]
        self.init_epoch = args.get("init_epoch", args["epochs"])
        self.init_lr = args["init_lr"]
        self.init_lr_decay = args["init_lr_decay"]
        self.init_weight_decay = args["init_weight_decay"]
        self.epochs = args["epochs"]
        self.lrate = args["lrate"]
        self.lrate_decay = args["lrate_decay"]
        self.batch_size = args["batch_size"]
        self.weight_decay = args["weight_decay"]
        self.num_workers = args["num_workers"]
        self.scale = args["scale"]
        self.margin = args["margin"]
        self.total_sessions = args["total_sessions"]
        self.total_classnum = self.args["increment"] * self.total_sessions + self.args["init_cls"]

        self.dataset = args["dataset"]
        self.logit_norm = args["logit_norm"]
        if self.logit_norm == "none":
            self.logit_norm = None
        self.topk = 1  # origin is 5
        self.class_num = self._network.class_num
        self.task_sizes = []

        # class prototypes
        self._class_means = None
        self._class_covs = None
        self._old_class_covs = None
        self.ca_plus = args["ca_plus"]
        self.shared_within_class_cov = parse_bool(args.get('shared_within_class_cov', False))
        self._pooled_within_class = None
        self.use_input_proto_replay = parse_bool(args.get("use_input_proto_replay", False))
        self.input_proto_weight = float(args.get("input_proto_weight", 1.0))
        self.input_proto_classes_per_batch = int(args.get("input_proto_classes_per_batch", 32))
        if not math.isfinite(self.input_proto_weight) or self.input_proto_weight < 0:
            raise ValueError("input_proto_weight must be finite and non-negative")
        if self.input_proto_classes_per_batch < 1:
            raise ValueError("input_proto_classes_per_batch must be positive")
        self._input_proto_bank = {}
        self._input_proto_cache = None
        self._init_token_prototypes(args)
        self.use_feature_distill = parse_bool(args.get("use_feature_distill", False))
        self.feature_distill_weight = float(args.get("feature_distill_weight", 0.4))
        if self.feature_distill_weight < 0 or not math.isfinite(self.feature_distill_weight):
            raise ValueError("feature_distill_weight must be finite and non-negative")
        self.ca_plus_weight = float(args.get("ca_plus_weight", 1.0))
        self.ca_plus_samples_per_class = int(args.get("ca_plus_samples_per_class", 10))
        self.ca_plus_cov_eps = float(args.get("ca_plus_cov_eps", 1e-4))
        self.ca_plus_mode = str(args.get("ca_plus_mode", "two_loss")).lower()
        if self.ca_plus_mode not in ("two_loss", "seca", "balanced", "single_ce", "single_cosface"):
            raise ValueError("Invalid ca_plus_mode: expected two_loss, seca, balanced, single_ce or single_cosface")
        if self.ca_plus_weight < 0 or not math.isfinite(self.ca_plus_weight):
            raise ValueError("ca_plus_weight must be finite and non-negative")
        if self.ca_plus_samples_per_class < 1:
            raise ValueError("ca_plus_samples_per_class must be positive")
        if self.ca_plus_cov_eps <= 0 or not math.isfinite(self.ca_plus_cov_eps):
            raise ValueError("ca_plus_cov_eps must be finite and positive")
        self._ca_plus_distributions = None
        self._ca_plus_distribution_classes = 0
        self.acc_matrix = np.zeros((self.total_sessions, self.total_sessions))

    def after_task(self):
        self._old_network = self._network.copy().freeze()
        self._known_classes = self._total_classes
        # logging.info('Exemplar size: {}'.format(self.exemplar_size))
        self._old_class_covs = None

    @torch.no_grad()
    def _prepare_ca_plus_distributions(self):
        """Factor old-class Gaussian statistics once before a new task.

        The statistics are computed after each task by ``_compute_class_mean``.
        A Cholesky factor is cached so a batch does not repeatedly factor a
        768-by-768 covariance matrix.  Eigenvalue clipping handles the rare
        case where finite-sample covariance is numerically semidefinite.
        """
        n_old = int(self._known_classes)
        if not self.ca_plus or n_old == 0:
            self._ca_plus_distributions = None
            self._ca_plus_distribution_classes = 0
            return
        if self._ca_plus_distributions is not None and self._ca_plus_distribution_classes == n_old:
            return
        if self._class_means is None or self._class_covs is None:
            raise RuntimeError("CA+ requires class means/covariances from the preceding task")
        device = self._device
        distributions = []
        class_task_ids = [task_id for task_id, size in enumerate(self.task_sizes)
                          for _ in range(int(size))]
        if len(class_task_ids) < n_old:
            raise RuntimeError("CA+ task sizes do not cover all old classes")
        eye = torch.eye(self.feature_dim, device=device, dtype=torch.float32)
        for class_id in range(n_old):
            mean = self._class_means[class_id].detach().to(device=device, dtype=torch.float32)
            # Match CA's task-age mean scaling without modifying saved statistics.
            mean_scale = 0.9 + 0.1 * (class_task_ids[class_id] + 1) / (self._cur_task + 1)
            mean = mean * mean_scale
            cov = self._class_covs[class_id].detach().to(device=device, dtype=torch.float32)
            cov = torch.nan_to_num(cov, nan=0.0, posinf=0.0, neginf=0.0)
            cov = (cov + cov.transpose(0, 1)) * 0.5
            cov = cov + self.ca_plus_cov_eps * eye
            chol, info = torch.linalg.cholesky_ex(cov, check_errors=False)
            if int(info.item()) != 0:
                values, vectors = torch.linalg.eigh(cov)
                values = values.clamp_min(self.ca_plus_cov_eps)
                cov = (vectors * values.unsqueeze(0)) @ vectors.transpose(0, 1)
                chol = torch.linalg.cholesky(cov)
            distributions.append((mean, chol))
        self._ca_plus_distributions = distributions
        self._ca_plus_distribution_classes = n_old
        logging.info("CA+ cached Gaussian CLS distributions (CA task-age mean scaling): classes=%d, samples_per_class=%d, cov_eps=%g, mode=%s",
                     n_old, self.ca_plus_samples_per_class, self.ca_plus_cov_eps, self.ca_plus_mode)

    @torch.no_grad()
    def _sample_ca_plus_features(self, new_batch_size=None):
        """Optionally match the expected sample count per new-task class."""
        self._prepare_ca_plus_distributions()
        if not self._ca_plus_distributions:
            return None, None
        features, labels = [], []
        counts = [self.ca_plus_samples_per_class] * len(self._ca_plus_distributions)
        if new_batch_size is not None:
            n_new = int(self._total_classes - self._known_classes)
            if n_new <= 0:
                raise ValueError("CA+ requires at least one new class")
            n_old = len(counts)
            device = self._ca_plus_distributions[0][0].device
            # E[count per old class] = actual image batch size / new class count.
            numerator = int(new_batch_size) * n_old
            budget, remainder = divmod(numerator, n_new)
            if remainder and torch.rand((), device=device).item() < remainder / n_new:
                budget += 1
            base, extra = divmod(budget, n_old)
            counts = [base] * n_old
            if extra:
                for class_id in torch.randperm(n_old, device=device)[:extra].tolist():
                    counts[class_id] += 1
        for class_id, (mean, chol) in enumerate(self._ca_plus_distributions):
            count = counts[class_id]
            if count == 0:
                continue
            noise = torch.randn((count, mean.numel()), device=mean.device, dtype=mean.dtype)
            features.append(mean.unsqueeze(0) + noise @ chol.transpose(0, 1))
            labels.append(torch.full((count,), class_id, device=mean.device, dtype=torch.long))
        if not features:
            return None, None
        return torch.cat(features, dim=0), torch.cat(labels, dim=0)

    def _ca_plus_single_loss(self, new_features, local_targets):
        """One all-seen-class loss; real features retain their LoRA gradient."""
        features = new_features
        targets = local_targets.long() + int(self._known_classes)
        if self._known_classes > 0:
            if self.ca_plus_mode == "single_cosface":
                old_features, old_targets = self._sample_ca_plus_features(new_batch_size=new_features.shape[0])
            else:
                old_features, old_targets = self._sample_ca_plus_features()
            if old_features is not None:
                features = torch.cat((old_features.to(new_features), new_features), dim=0)
                targets = torch.cat((old_targets, targets), dim=0)
        logits = self._network(features, fc_only=True)
        if self.ca_plus_mode == "single_cosface":
            # Match dLoRA: pass unscaled cosine scores; the loss applies s/m.
            return AngularPenaltySMLoss(loss_type="cosface", s=self.scale, m=self.margin)(logits, targets)
        return F.cross_entropy(logits * self.scale, targets)

    def _feature_distillation_loss(self, features, teacher_features):
        """Preserve previous-task CLS directions on current training images."""
        return (1.0 - F.cosine_similarity(
            features.float(), teacher_features.detach().float(), dim=-1)).mean()




    def _input_proto_replay_loss(self):
        """Replay local input/output pairs; gradients flow through active LoRA."""
        if not self.use_input_proto_replay or self.input_proto_weight == 0 or self._known_classes == 0:
            return None
        if not self._input_proto_cache:
            raise RuntimeError("Input prototype replay requires a bank from the previous task")
        count = min(self._known_classes, self.input_proto_classes_per_batch)
        indices = torch.randperm(self._known_classes, device=self._device)[:count]
        network = self._network.module if isinstance(self._network, torch.nn.DataParallel) else self._network
        layers = dict(network.named_modules())
        losses = []
        for name, bank in self._input_proto_cache.items():
            module = layers[name]
            # [classes, 2, dim]: CLS mean and spatial-patch mean per class.
            inputs = bank['inputs'].index_select(0, indices)
            targets = bank['targets'].index_select(0, indices)
            inputs = inputs.to(module.qkv.weight)
            prediction = module.qkv(inputs) + module._contrib_from_units(inputs, self._cur_task)
            error = (prediction.float() - targets.float()).square().mean(dim=-1)
            energy = targets.float().square().mean(dim=-1).clamp_min(1e-6)
            losses.append((error / energy).mean())
        return torch.stack(losses).mean()

    @torch.no_grad()
    def _update_input_prototypes(self, data_manager):
        """Append post-merge input/output means for new classes, using train images only."""
        network = self._network.module if isinstance(self._network, torch.nn.DataParallel) else self._network
        was_training = network.training
        network.eval()
        layers = {name: module for name, module in network.named_modules()
                  if isinstance(module, Attention_LoRA)}
        n_new = self._total_classes - self._known_classes
        sums = {name: torch.zeros(n_new, 2, module.dim, device=self._device, dtype=torch.float64)
                for name, module in layers.items()}
        counts = torch.zeros(n_new, device=self._device, dtype=torch.float64)
        labels = None

        def make_hook(name):
            def collect(module, args):
                x = args[0].detach()
                patch_mean = x[:, 1:].mean(dim=1) if x.shape[1] > 1 else x[:, 0]
                vectors = torch.stack((x[:, 0], patch_mean), dim=1).double()
                sums[name].index_add_(0, labels, vectors)
            return collect

        handles = [module.register_forward_pre_hook(make_hook(name)) for name, module in layers.items()]
        try:
            dataset = data_manager.get_dataset(np.arange(self._known_classes, self._total_classes),
                                               source='train', mode='test')
            loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False,
                                num_workers=self.num_workers, pin_memory=True)
            for _, images, targets in loader:
                labels = targets.to(self._device) - self._known_classes
                counts.index_add_(0, labels, torch.ones_like(labels, dtype=counts.dtype))
                network.extract_vector(images.to(self._device))
            if not layers or (counts == 0).any():
                raise RuntimeError("Missing layers or training samples for QKV input prototypes")
            for name, module in layers.items():
                inputs = (sums[name] / counts[:, None, None]).to(module.qkv.weight)
                targets = module.qkv(inputs) + module._contrib_from_units(inputs, self._cur_task)
                previous = self._input_proto_bank.get(name)
                if previous is not None and previous['inputs'].shape[0] != self._known_classes:
                    raise RuntimeError("QKV prototype bank class count mismatch")
                self._input_proto_bank[name] = {
                    key: torch.cat((previous[key], value.detach().float().cpu()), dim=0)
                         if previous is not None else value.detach().float().cpu()
                    for key, value in [('inputs', inputs), ('targets', targets)]}
            self._input_proto_cache = None
            if not hasattr(self, '_input_proto_dir'):
                self._input_proto_dir = Path(self.args.get('logdir', 'logs')) / 'qkv_input_prototypes' / (
                    'seed%s_%s' % (self.args.get('seed'), datetime.now().strftime('%Y%m%d_%H%M%S_%f')))
                self._input_proto_dir.mkdir(parents=True, exist_ok=True)
            destination = self._input_proto_dir / ('task_%02d.pt' % self._cur_task)
            torch.save({'banks': self._input_proto_bank, 'task_sizes': list(self.task_sizes),
                        'task': self._cur_task, 'seed': self.args.get('seed'), 'dataset': self.dataset,
                        'prototype_types': ['class_mean_cls', 'class_mean_patch'],
                        'space': 'post_merge_layer_qkv_input_and_projection'}, destination)
            logging.info('Saved QKV input prototypes: %s (classes=%d layers=%d)',
                         destination, self._total_classes, len(layers))
        finally:
            for handle in handles:
                handle.remove()
            network.train(was_training)

    def _ca_plus_replay_loss(self, new_features, local_targets):
        """Balanced old/new all-head CE used by CA+.

        New image features are detached deliberately: CA+ protects the
        classifier decision boundary while the original CosFace term remains
        responsible for adapting LoRA features.
        """
        if not self.ca_plus or self._known_classes <= 0 or self.ca_plus_mode in ("single_ce", "single_cosface"):
            return None
        if self.ca_plus_mode == "two_loss":
            old_features, old_targets = self._sample_ca_plus_features(new_batch_size=new_features.shape[0])
        else:
            old_features, old_targets = self._sample_ca_plus_features()
        if old_features is None:
            return None
        new_features = new_features.detach()
        new_targets = local_targets.detach().long() + int(self._known_classes)
        replay_features = torch.cat((old_features.to(new_features), new_features), dim=0)
        replay_logits = self._network(replay_features, fc_only=True) * self.scale
        old_count = old_features.shape[0]
        old_logits = replay_logits[:old_count]
        new_logits = replay_logits[old_count:]
        if self.ca_plus_mode in ("seca", "two_loss"):
            # SECA concatenates current detached features and old Gaussian
            # features, then applies one all-class CE.  This matches its
            # sample-count weighting (old classes naturally contribute more
            # as the number of seen classes grows).
            replay_targets = torch.cat((old_targets, new_targets), dim=0)
            return F.cross_entropy(replay_logits, replay_targets)
        return 0.5 * (F.cross_entropy(old_logits, old_targets) +
                      F.cross_entropy(new_logits, new_targets))

    def incremental_train(self, data_manager):

        self._cur_task += 1
        self._total_classes = self._known_classes + data_manager.get_task_size(self._cur_task)
        self.task_sizes.append(data_manager.get_task_size(self._cur_task))
        self._network.update_fc(self._total_classes)

        # logging.info('Learning on {}-{}'.format(self._known_classes, self._total_classes))

        train_dataset = data_manager.get_dataset(np.arange(self._known_classes, self._total_classes), source='train',
                                                 mode='train')
        self.train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True,
                                       num_workers=self.num_workers, pin_memory=True)
        test_dataset = data_manager.get_dataset(np.arange(0, self._total_classes), source='test', mode='test')
        self.test_loader = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False,
                                      num_workers=self.num_workers, pin_memory=True)

        # Semantic Shift old embedding
        if self._cur_task > 0 and self._old_network is not None:
            self._old_network.to(self._device)

        # CA+ reuses the previous task's class statistics throughout this
        # task.  Factor them once here instead of inside every mini-batch.
        self._prepare_ca_plus_distributions()

        if self.use_token_proto_loss and self.token_proto_weight > 0 and self._known_classes > 0:
            dataset = data_manager.get_dataset(np.arange(self._known_classes, self._total_classes),
                                               source='train', mode='test')
            self._token_proto_loader = DataLoader(dataset, batch_size=self.batch_size,
                                                  shuffle=False, num_workers=self.num_workers)

        self._eval_num_tasks = int(self.args.get('max_tasks', data_manager.nb_tasks))
        self._train(self.train_loader, self.test_loader)

        # update mean and cov and classifier alignment
        self._compute_class_mean(data_manager, check_diff=False, oracle=False)
        if self.use_input_proto_replay:
            # Preserve the training RNG: this extra deterministic data pass must
            # not change the next task's sampler/initialization seeds.
            with torch.random.fork_rng(devices=[]):
                self._update_input_prototypes(data_manager)
        if self.use_token_proto_loss:
            with torch.random.fork_rng(devices=[]):
                self._update_token_prototypes(data_manager)
        if self._cur_task > 0 and self.args['ca'] is True:
            self._stage2_compact_classifier(self.task_sizes[-1])

        if self.args['use_visual_prototypes']:
            # DataLoader draws a base seed even without shuffling. Keep this
            # inference-only addition from changing subsequent training RNG.
            with torch.random.fork_rng(devices=[]):
                self._update_visual_prototypes(data_manager)

        # Data manager is authoritative when the initial task has a different size.
        num_tasks = int(getattr(data_manager, 'nb_tasks', self.total_sessions))
        if self._cur_task + 1 == num_tasks:
            self._save_final_model_weights(num_tasks)

        # if self.args["use_RP"]:
        #     print("DLORA with random projection and analytic classifier")
        #     for _, p in self._network.named_parameters():
        #         p.requires_grad = False
        #     if self._cur_task == 0:
        #         self.setup_RP()

        #     train_dataset_for_CPs = data_manager.get_dataset(np.arange(self._known_classes, self._total_classes),source="train", mode="test", )
        #     self.train_loader_for_CPs = DataLoader(train_dataset_for_CPs, batch_size=self.batch_size,
        #                                            shuffle=True, num_workers=self.num_workers)
        #     self.replace_fc(self.train_loader_for_CPs)


    @torch.no_grad()
    def _update_visual_prototypes(self, data_manager):
        """Append training-only class means in the post-merge feature space."""
        network = self._network
        network.eval()
        dataset = data_manager.get_dataset(
            np.arange(self._known_classes, self._total_classes), source='train', mode='test')
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False,
                            num_workers=self.num_workers, pin_memory=True)
        count = self._total_classes - self._known_classes
        sums = torch.zeros(count, network.dim, device=self._device)
        counts = torch.zeros(count, device=self._device)
        for _, inputs, targets in loader:
            features = F.normalize(network.extract_vector(inputs.to(self._device)).float(), dim=1)
            labels = targets.to(self._device) - self._known_classes
            sums.index_add_(0, labels, features)
            counts.index_add_(0, labels, torch.ones_like(labels, dtype=counts.dtype))
        if (counts == 0).any():
            raise ValueError('Cannot build visual prototypes for classes without training samples')
        if network.visual_prototypes.shape[0] != self._known_classes:
            raise RuntimeError('Visual prototype bank does not match previously learned classes')
        prototypes = sums / counts[:, None]
        network.visual_prototypes = torch.cat((network.visual_prototypes, prototypes), dim=0)
        if not hasattr(self, '_prototype_dir'):
            self._prototype_dir = (Path(self.args.get('logdir', 'logs')) / 'visual_prototypes' /
                                   ('seed%s_%s' % (self.args.get('seed', 0),
                                                 datetime.now().strftime('%Y%m%d_%H%M%S_%f'))))
            self._prototype_dir.mkdir(parents=True, exist_ok=True)
        destination = self._prototype_dir / ('task_%02d.pt' % self._cur_task)
        torch.save({
            'prototypes': network.visual_prototypes.detach().cpu(),
            'class_ids': torch.arange(self._total_classes),
            'task_sizes': list(self.task_sizes), 'task': self._cur_task,
            'seed': self.args.get('seed'), 'dataset': self.dataset,
            'prototype_alpha': network.prototype_alpha,
            'feature_space': 'mean_normalized_features_at_class_learning_task_post_merge',
        }, destination)
        logging.info('Saved visual prototypes: %s (classes=%d, alpha=%.3f)',
                     destination, self._total_classes, network.prototype_alpha)


    def _save_final_model_weights(self, num_tasks):
        """Save the final complete state_dict after LoRA merge and classifier alignment.

        Default: checkpoints/<dataset>_<N>tasks_<optim>_lr<lr>_use_pc<flag>_
                 seed<seed>_final_<YYYYMMDD_HHMM>.pth
        Optional args: checkpoint_dir, final_model_path (timestamp added to stem).
        Load with torch.load(path, map_location='cpu', weights_only=True),
        then model.load_state_dict(state, strict=True) after reconstructing the
        same final-task architecture, LoRA modules and classifier heads.
        This is a weights export, not an optimizer/training-resume checkpoint.
        """
        from pathlib import Path
        import tempfile
        import os

        def token(value):
            return re.sub(r'[^A-Za-z0-9_.-]+', '_', str(value)).strip('._') or 'unknown'

        filename = '{}_{}tasks_{}_lr{}_use_pc{}_seed{}_final.pth'.format(
            token(self.dataset), num_tasks, token(self.optim), token(self.lrate),
            str(bool(self.use_pc)).lower(), token(self.args.get('seed', 'unknown')))
        explicit_path = self.args.get('final_model_path')
        path = (Path(explicit_path) if explicit_path else
                Path(self.args.get('checkpoint_dir') or 'checkpoints') / filename)
        path = path.with_name(f'{path.stem}_{self.run_timestamp}{path.suffix}')
        path.parent.mkdir(parents=True, exist_ok=True)
        network = self._network
        if isinstance(network, (torch.nn.DataParallel, torch.nn.parallel.DistributedDataParallel)):
            network = network.module
        # Keep OrderedDict metadata; copy tensors to CPU without moving the model.
        state = network.state_dict()
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.detach().cpu().clone()
        fd, temporary_name = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp',
                                               dir=str(path.parent))
        os.close(fd)
        temporary_path = Path(temporary_name)
        try:
            torch.save(state, temporary_path)
            os.replace(temporary_path, path)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()
        self.final_model_path = str(path.resolve())
        # logging.info('[Final model] tasks=%d classes=%d weights=%s',
                     # num_tasks, self._total_classes, self.final_model_path)
        return self.final_model_path

    def _train(self, train_loader, test_loader):
        init_start = time.perf_counter()
        self._network.to(self._device)

        if not hasattr(self, "_spectral_W0"):
            self._spectral_W0 = {
                name: module.qkv.weight.detach().to(device="cpu", dtype=torch.float64).clone()
                for name, module in self._network.named_modules()
                if isinstance(module, Attention_LoRA)
            }


        for name, param in self._network.named_parameters():
            param.requires_grad_(False)
            try:
                if "classifier_pool" + "." + str(self._network.module.numtask - 1) in name:
                    param.requires_grad_(True)
            except:
                if "classifier_pool" + "." + str(self._network.numtask - 1) in name:
                    param.requires_grad_(True)

        # CA+ trains the complete seen-class classifier bank.  The replay CE
        # then updates old heads as well as the current head; without CA+ we
        # retain kpLoRA's original current-head-only behavior.
        if self.ca_plus:
            for name, param in self._network.named_parameters():
                if "classifier_pool." in name:
                    param.requires_grad_(True)





        for module in self._network.modules():
            if isinstance(module, Attention_LoRA):
                module.before_task(task=self._cur_task)
                module.cur_matrix.zero_();
                module.n_cur_matrix = 0

        with torch.no_grad():
            for i, (_, inputs, targets) in enumerate(train_loader):
                inputs, targets = inputs.to(self._device), targets.to(self._device)
                self._network(inputs, get_cur_feat=True)

        if len(self._multiple_gpus) > 1:
            self._network = torch.nn.DataParallel(self._network, self._multiple_gpus)

        kk = 0
        for module in self._network.modules():
            if isinstance(module, Attention_LoRA):
                # print(f'********** LoRA weights initialization for layer {kk} **********')
                module._init_lora_weight(task=self._cur_task, layer_idx=kk)
                module.set_task_and_stage(task=self._cur_task, layer_idx=kk)
                module.cur_matrix.zero_();
                module.n_cur_matrix = 0
                kk += 1
        logging.info('Task %d LoRA initialization time: %.3f s', self._cur_task,
                     time.perf_counter() - init_start)

        ############################## set learning rates ##################################
        ############################## set learning rates ##################################
        ############################## set learning rates ##################################
        # Defensive guard before every optimizer construction; PC gamma follows B.
        for module in self._network.modules():
            if isinstance(module, Attention_LoRA):
                for units in (module.S_lora, module.P_lora):
                    for unit in units:
                        if unit is not None:
                            unit.set_trainable(unit.B.weight.requires_grad,
                                               train_a=unit.A.weight.requires_grad)
        # logging.info("Frozen LoRA A; use_pc=%s; use_main_protect=%s; optimizer=%s",
                     # self.use_pc, self.use_main_protect, self.optim)
        flora_params, other_params = [], []
        for name, p in self._network.named_parameters():
            if p.requires_grad:
                if 'lora' in name.lower():
                    flora_params.append(p)
                else:
                    other_params.append(p)
        # print(f"[Param Group] LoRA params: {len(flora_params)}, Other params: {len(other_params)}")

        enabled = {name for name, p in self._network.named_parameters() if p.requires_grad}
        # print(f"[LoRA-Stage] Parameters to be updated: {enabled}")

        # Keep the configured learning rate and decay.  The previous hard-coded
        # overrides silently discarded init_lr/weight_decay from every config.
        lr = self.init_lr if self._cur_task == 0 else self.lrate
        weight_decay = self.init_weight_decay if self._cur_task == 0 else self.weight_decay
        param_groups = [
            {'params': flora_params, 'lr': lr, 'momentum': 0.9, 'weight_decay': weight_decay},
            {'params': other_params, 'lr': lr, 'momentum': 0.9, 'weight_decay': weight_decay}
        ]
        ############################## set learning rates ##################################
        ############################## set learning rates ##################################
        ############################## set learning rates ##################################

        if self._cur_task == 0:
            if self.optim == 'sgd':
                optimizer = optim.SGD(params=param_groups, momentum=0.9,
                                      nesterov=self.args.get('nesterov', False))
                scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=self.init_epoch, eta_min=0)
            elif self.optim == 'adamw':
                optimizer = optim.AdamW(params=param_groups, betas=(0.9, 0.999))
                scheduler = CosineSchedule(optimizer=optimizer, K=self.init_epoch if self._cur_task == 0 else self.epochs)
            elif self.optim == 'adam':
                optimizer = optim.Adam(params=param_groups, weight_decay=self.init_weight_decay, betas=(0.9, 0.999))
                scheduler = CosineSchedule(optimizer=optimizer, K=self.init_epoch)
            elif self.optim == 'muon':
                from muon import SingleDeviceMuonWithAuxAdam

                muon_params, adam_params = [], []
                for name, p in self._network.named_parameters():
                    if not p.requires_grad:
                        continue
                    is_head = any(k in name for k in ("classifier", "head", "fc"))
                    (muon_params if p.ndim >= 2 and not is_head else adam_params).append(p)

                param_groups = [
                    dict(params=muon_params, use_muon=True,
                         # Match mLoRA: Muon uses the configured continual
                         # learning rate (lrate), not init_lr.
                         lr=self.lrate, momentum=0.95, weight_decay=weight_decay),
                    dict(params=adam_params, use_muon=False,
                         # Match mLoRA's Adam auxiliary learning rate.
                         lr=float(self.args.get('muon_aux_lr', 1e-3)),
                         betas=(0.9, 0.95), weight_decay=weight_decay),
                ]
                optimizer = SingleDeviceMuonWithAuxAdam(
                    [group for group in param_groups if group["params"]]
                )
                scheduler = CosineSchedule(optimizer=optimizer, K=self.epochs)
            else:
                raise Exception
            self.run_epoch = self.init_epoch
            train_start = time.perf_counter()
            self.train_function(train_loader, test_loader, optimizer, scheduler)
            logging.info('Task %d training time: %.3f s', self._cur_task,
                         time.perf_counter() - train_start)
        else:
            if self.optim == 'sgd':
                optimizer = optim.SGD(params=param_groups, momentum=0.9,
                                      nesterov=self.args.get('nesterov', False))
                scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=self.epochs, eta_min=0)
            elif self.optim == 'adamw':
                optimizer = optim.AdamW(params=param_groups, betas=(0.9, 0.999))
                scheduler = CosineSchedule(optimizer=optimizer, K=self.init_epoch if self._cur_task == 0 else self.epochs)
            elif self.optim == 'adam':
                optimizer = optim.Adam(params=param_groups, weight_decay=self.weight_decay, betas=(0.9, 0.999))
                scheduler = CosineSchedule(optimizer=optimizer, K=self.epochs)
            elif self.optim == 'muon':
                from muon import SingleDeviceMuonWithAuxAdam

                muon_params, adam_params = [], []
                for name, p in self._network.named_parameters():
                    if not p.requires_grad:
                        continue
                    is_head = any(k in name for k in ("classifier", "head", "fc"))
                    (muon_params if p.ndim >= 2 and not is_head else adam_params).append(p)

                param_groups = [
                    dict(params=muon_params, use_muon=True,
                         # Match mLoRA: Muon uses the configured continual
                         # learning rate (lrate), not init_lr.
                         lr=self.lrate, momentum=0.95, weight_decay=weight_decay),
                    dict(params=adam_params, use_muon=False,
                         # Match mLoRA's Adam auxiliary learning rate.
                         lr=float(self.args.get('muon_aux_lr', 1e-3)),
                         betas=(0.9, 0.95), weight_decay=weight_decay),
                ]
                optimizer = SingleDeviceMuonWithAuxAdam(
                    [group for group in param_groups if group["params"]]
                )
                scheduler = CosineSchedule(optimizer=optimizer, K=self.epochs)
            else:
                raise Exception
            self.run_epoch = self.epochs
            train_start = time.perf_counter()
            self.train_function(train_loader, test_loader, optimizer, scheduler)
            logging.info('Task %d training time: %.3f s', self._cur_task,
                         time.perf_counter() - train_start)
        if len(self._multiple_gpus) > 1:
            self._network = self._network.module

        for module in self._network.modules():
            if isinstance(module, Attention_LoRA):
                module.cur_matrix.zero_();
                module.n_cur_matrix = 0

        with torch.no_grad():

            # print('*' * 10 + 'Extrace features for merging shared component!' + '*' * 10)
            for i, (_, inputs, targets) in enumerate(train_loader):
                inputs, targets = inputs.to(self._device), targets.to(self._device)
                self._network(inputs, get_cur_feat=True)

            # Capture all layers before after_task() merges and zeros B.
            self._record_task_lora_spectrum()

            for layer_name, module in self._network.named_modules():
                if isinstance(module, Attention_LoRA):
                    # Inspect PC-effective factors before after_task merges/zeros them.
                    #self._log_lora_singular_values(module, layer_name, top_k=32)
                    module.after_task(task=self._cur_task)
                    cosine, angle = self._weight_similarity_angle(
                        self._spectral_W0[layer_name], module.qkv.weight)
                    message = (
                        f"[LoRA cumulative] task={self._cur_task} (0-based) "
                        f"layer={layer_name} W0_vs_actual_merged_weight "
                        f"cosine={cosine:.12f} angle_deg={angle:.8f}"
                    )
                    #print(message, flush=True)
                    module._process_feature_mat()
                    module.cur_matrix.zero_();
                    module.n_cur_matrix = 0

        with torch.no_grad():
            # print('*' * 10 + 'Extrace features for saving stastistics!' + '*' * 10)
            for i, (_, inputs, targets) in enumerate(train_loader):
                inputs, targets = inputs.to(self._device), targets.to(self._device)
                self._network(inputs, get_cur_feat=True)

            for module in self._network.modules():
                if isinstance(module, Attention_LoRA):
                    module._process_feature_mat()
                    module.cur_matrix.zero_();
                    module.n_cur_matrix = 0



    @staticmethod
    def _factor_singular_values(A, B, include_structural_zeros=False):
        """Exact spectrum of B @ A via a small QR core (CPU float64).

        Keep min(total factor rank, output dim, input dim) modes by default,
        including zeros inside that budget; omit only structural zero padding.
        """
        A, B = np.asarray(A, dtype=np.float64), np.asarray(B, dtype=np.float64)
        if not (np.isfinite(A).all() and np.isfinite(B).all()):
            raise ValueError('Non-finite LoRA factors in spectrum collection')
        ra = np.linalg.qr(A.T, mode='reduced')[1]
        rb = np.linalg.qr(B, mode='reduced')[1]
        values = np.linalg.svd(rb @ ra.T, compute_uv=False)
        if include_structural_zeros:
            values = np.pad(values, (0, min(B.shape[0], A.shape[1]) - len(values)))
        return values

    @staticmethod
    def _spectral_metrics(values, rtol=1e-10):
        """Full-spectrum entropy rank, positive-spectrum condition, stable rank.

        Numerical positive rank q uses sigma_i > rtol * sigma_max.
        Entropy/stable rank use ALL supplied modes, without this truncation.
        Zero matrix convention: erank=srank=0, kappa_plus=NaN, q=0.
        """
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 1 or not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError('Expected a finite nonnegative singular-value vector')
        if not np.isfinite(rtol) or not 0 <= rtol < 1:
            raise ValueError('spectral_rank_rtol must be in [0, 1)')
        if values.size == 0 or values.max() == 0:
            return np.asarray([0., np.nan, 0., 0.])
        scaled = values / values.max()
        positive = scaled[scaled > 0]
        probabilities = positive / positive.sum()
        erank = np.exp(-np.sum(probabilities * np.log(probabilities)))
        active = scaled[scaled > rtol]
        kappa = 1. / active.min()
        srank = np.sum(scaled ** 2)
        return np.asarray([erank, kappa, srank, float(active.size)])

    @torch.no_grad()
    def _record_task_lora_spectrum(self):
        """No plotting. Atomically save all completed tasks in one NPZ.

        Called BEFORE merge/zeroing. Record both effective concatenated B
        (branch scales included) and actual current-task update BA.
        Metrics use the full spectrum; sigma retains the legacy top-32 BA
        field. Full B/BA spectra are also stored with NaN padding and lengths.
        plot_lora_spectrum has no effect on recording.
        Cache covers this Learner run, not checkpoint resume across processes.
        """
        from pathlib import Path
        task = int(self._cur_task)
        rtol = float(self.args.get('spectral_rank_rtol', 1e-10))
        names, spectra_b, spectra_ba, metrics_b, metrics_ba = [], [], [], [], []
        for name, module in self._network.named_modules():
            if not isinstance(module, Attention_LoRA):
                continue
            uses_branches = module.use_slora or module.use_plora
            branches = [(module.S_lora[task],
                         float(module.slora_gamma_for_task(task)) if uses_branches else 1.)]
            if task > 0 and uses_branches:
                branches.append((module.P_lora[task], float(module.plora_gamma)))
            if module.moe:
                scales = module.expert_scales(task)
                branches = [(unit, float(scale.detach()) if torch.is_tensor(scale) else float(scale))
                            for (unit, _), scale in zip(branches, scales)]
            aa, bb = [], []
            for index, (unit, scale) in enumerate(branches):
                if unit is None:
                    continue
                a = unit.A_weight.detach().to(device='cpu', dtype=torch.float64).numpy()
                b = unit.B_weight.detach().to(device='cpu', dtype=torch.float64).numpy() * scale
                if index > 0 and not np.any(b):
                    continue
                aa.append(a)
                bb.append(b)
            if not aa:
                continue
            a = np.concatenate(aa, axis=0)
            b = np.concatenate(bb, axis=1)
            values_ba = self._factor_singular_values(a, b)
            values_b = np.linalg.svd(b, compute_uv=False)
            names.append(name)
            spectra_b.append(values_b)
            spectra_ba.append(values_ba)
            metrics_b.append(self._spectral_metrics(values_b, rtol))
            metrics_ba.append(self._spectral_metrics(values_ba, rtol))
        if not names:
            logging.warning('[LoRA metrics] No layers at task %d', task + 1)
            return
        record = dict(layer_names=names, B=spectra_b, BA=spectra_ba,
                      B_metrics=np.asarray(metrics_b), BA_metrics=np.asarray(metrics_ba))
        if not hasattr(self, '_task_spectrum_cache'):
            self._task_spectrum_cache = {}
        for previous in self._task_spectrum_cache.values():
            if previous['layer_names'] != names:
                raise ValueError('Layer order must match across tasks')
        self._task_spectrum_cache[task + 1] = record
        task_ids = sorted(self._task_spectrum_cache)
        records = [self._task_spectrum_cache[t] for t in task_ids]
        payload = {}
        metric_names = ('effective_rank', 'kappa_plus', 'stable_rank', 'positive_rank')
        for target in ('B', 'BA'):
            width = max(len(v) for rec in records for v in rec[target])
            full = np.full((len(records), len(names), width), np.nan)
            lengths = np.zeros((len(records), len(names)), dtype=np.int64)
            for ti, rec in enumerate(records):
                for li, values in enumerate(rec[target]):
                    full[ti, li, :len(values)] = values
                    lengths[ti, li] = len(values)
            payload[target + '_sigma_full'] = full
            payload[target + '_valid_lengths'] = lengths
            metric_array = np.stack([rec[target + '_metrics'] for rec in records])
            for mi, metric in enumerate(metric_names):
                data = metric_array[:, :, mi]
                payload[target + '_' + metric] = data
                # Undefined zero-layer conditions are omitted from the mean.
                valid = ~np.isnan(data)
                count = valid.sum(axis=1)
                mean = np.divide(np.nansum(data, axis=1), count,
                                 out=np.full(len(records), np.nan), where=count > 0)
                payload[target + '_' + metric + '_mean'] = mean
                payload[target + '_' + metric + '_valid_layers'] = count
                # logging.info('[LoRA metrics] task=%d target=%s %s_mean=%.8g',
                             # task + 1, target, metric, mean[task_ids.index(task + 1)])
        # Retain top-32 BA data for downstream scripts; metrics never use it.
        sigma = np.full((len(records), len(names), 32), np.nan)
        valid_lengths = np.minimum(payload['BA_valid_lengths'], 32)
        for ti, rec in enumerate(records):
            for li, values in enumerate(rec['BA']):
                count = int(valid_lengths[ti, li])
                sigma[ti, li, :count] = values[:count]
        def filename_token(value):
            return re.sub(r'[^A-Za-z0-9_.-]+', '_', str(value)).strip('._') or 'unknown'
        prefix = '{}_{}tasks_{}_lr{}_use_pc{}'.format(
            filename_token(self.dataset), int(self.total_sessions),
            filename_token(self.optim), filename_token(str(self.lrate)),
            str(bool(self.use_pc)).lower())
        output_dir = Path('plots')
        output_dir.mkdir(parents=True, exist_ok=True)
        data_path = output_dir / (prefix + '_' + self.run_timestamp + '.npz')
        temporary_path = data_path.with_suffix('.npz.tmp')
        try:
            with temporary_path.open('wb') as handle:
                np.savez_compressed(
                    handle, **payload, sigma=sigma, valid_lengths=valid_lengths,
                    layer_names=np.asarray(names, dtype=str),
                    task_ids=np.asarray(task_ids, dtype=np.int64),
                    run_timestamp=self.run_timestamp,
                    dataset=str(self.dataset), total_tasks=int(self.total_sessions),
                    optimizer=str(self.optim), learning_rate=float(self.lrate),
                    use_pc=bool(self.use_pc), top_k=32, normalized=False,
                    spectral_rank_rtol=rtol, schema_version=2,
                    definition='current_task_pre_merge_forward_effective_BA',
                    B_definition='concatenated_effective_B_including_branch_scales',
                    effective_rank_definition='exp(-sum(p*ln(p))), p=sigma/sum(sigma)',
                    kappa_plus_definition='sigma_max/min(sigma[sigma>rtol*sigma_max])',
                    stable_rank_definition='sum((sigma/sigma_max)**2)',
                    zero_matrix_convention='effective_rank=stable_rank=0;kappa_plus=NaN',
                )
            temporary_path.replace(data_path)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()
        # logging.info('[LoRA metrics] task=%d layers=%d all-task data=%s',
                     # task + 1, len(names), data_path)

    @staticmethod
    def _weight_similarity_angle(reference, updated):
        """Frobenius cosine and angle in degrees; zero matrices are undefined."""
        x = reference.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
        y = updated.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
        nx, ny = torch.linalg.vector_norm(x), torch.linalg.vector_norm(y)
        if nx == 0 or ny == 0:
            return float("nan"), float("nan")
        cosine = torch.dot(x / nx, y / ny).clamp(-1.0, 1.0).item()
        return cosine, math.degrees(math.acos(cosine))

    @torch.no_grad()
    def _log_lora_singular_values(self, module, layer_name, top_k=32):
        """Print pre-merge effective LoRA spectra, before parameters are zeroed.

        Uses QR factors to compute singular values of scale * B_effective @ A
        without forming the full update. No orthogonality assumption on A.
        These are singular values, not eigenvalues; QKV updates are rectangular.
        """
        task = self._cur_task
        use_s = bool(getattr(module, "use_slora", False))
        use_p = bool(getattr(module, "use_plora", False))
        branches = []
        if task == 0 or use_s or not (use_s or use_p):
            scale = float(module.slora_gamma_for_task(task)) if (use_s or use_p) else 1.0
            branches.append(("S", module.S_lora[task], scale))
        if task > 0 and use_p:
            branches.append(("P", module.P_lora[task], float(module.plora_gamma)))
        if module.moe:
            scales = module.expert_scales(task)
            branches = [(name, unit, float(scale.detach()) if torch.is_tensor(scale) else float(scale))
                        for (name, unit, _), scale in zip(branches, scales)]

        for branch, unit, scale in branches:
            if unit is None:
                continue
            A = unit.A_weight.detach()
            B = unit.B_weight.detach()  # PC effective B, including pc_gamma
            with torch.autocast(device_type=B.device.type, enabled=False):
                dtype = torch.float64 if B.dtype == torch.float64 else torch.float32
                A = A.to(dtype=dtype)
                B = B.to(dtype=dtype) * scale
                _, R_b = torch.linalg.qr(B, mode="reduced")
                _, R_a = torch.linalg.qr(A.T, mode="reduced")
                values = torch.linalg.svdvals(R_b @ R_a.T)
                count = min(top_k, B.shape[0], A.shape[1])
                # Missing singular values beyond the factor rank are exactly zero.
                spectrum = values.new_zeros(count)
                available = min(count, values.numel())
                spectrum[:available] = values[:available]
            W0 = self._spectral_W0[layer_name]
            delta = (B.double() @ A.double()).cpu()
            cosine, angle = self._weight_similarity_angle(W0, W0 + delta)
            formatted = ", ".join(f"{v:.8e}" for v in spectrum.cpu().tolist())
            message = (
                f"[LoRA spectrum] task={task} (0-based) layer={layer_name} "
                f"branch={branch} stage=pre_merge effective_delta=scale*B_pc@A "
                f"top_{count}_singular_values=[{formatted}] "
                f"W0_vs_W0_plus_current_delta_cosine={cosine:.12f} "
                f"angle_deg={angle:.8f}"
            )
            #print(message, flush=True)
            #logging.info(message)

    def train_function(self, train_loader, test_loader, optimizer, scheduler):
        prog_bar = tqdm(range(self.run_epoch))
        if self.use_token_proto_loss and self.token_proto_weight > 0 and self._known_classes > 0:
            with torch.random.fork_rng(devices=[]):
                self._prepare_token_proto_targets()
            logging.info('Token prototype CE: old_classes=%d all_classes=%d batch=%d weight=%g temperature=%g',
                         self._known_classes, self._total_classes, self.token_proto_batch_size,
                         self.token_proto_weight, self.token_proto_temperature)
        if self.use_input_proto_replay and self._known_classes > 0 and self.input_proto_weight > 0:
            self._input_proto_cache = {
                name: {key: value.to(self._device) for key, value in bank.items()}
                for name, bank in self._input_proto_bank.items()}
            logging.info('QKV input prototype replay: old_classes=%d classes_per_batch=%d weight=%g',
                         self._known_classes, self.input_proto_classes_per_batch, self.input_proto_weight)
        distill_enabled = (self._cur_task > 0 and self.use_feature_distill
                           and self.feature_distill_weight > 0)
        if distill_enabled:
            if self._old_network is None:
                raise RuntimeError("Feature distillation requires the previous-task teacher")
            self._old_network.to(self._device).eval()
            self._old_network.requires_grad_(False)
            logging.info("CLS cosine feature distillation: task=%d weight=%g",
                         self._cur_task, self.feature_distill_weight)
        loss_cos = AngularPenaltySMLoss(loss_type="cosface", s=self.scale, m=self.margin)
        use_b_orth = parse_bool(self.args.get("use_b_orth", False))
        b_orth_weight = float(self.args.get("b_orth_weight", 0.01))
        if b_orth_weight < 0 or not math.isfinite(b_orth_weight):
            raise ValueError("b_orth_weight must be finite and non-negative")
        b_orth_layers = ([m for m in self._network.modules()
                          if isinstance(m, Attention_LoRA)] if use_b_orth else [])
        use_gao_enabled = parse_bool(self.args.get("use_gao", False))
        accum_steps = int(self.args.get("kplora_grad_accum_steps", 1))
        if accum_steps < 1:
            raise ValueError("kplora_grad_accum_steps must be positive")
        if accum_steps > 1:
            if use_gao_enabled:
                raise ValueError("KPLoRA gradient accumulation requires GAO to be disabled")
            logging.info("KPLoRA gradient accumulation: batch_size=%d, microbatches=%d",
                         train_loader.batch_size, accum_steps)
        params = [p for n, p in self._network.named_parameters() if p.requires_grad and "lora" in n.lower()]
        spectral_layers = [m for m in self._network.modules()
                           if isinstance(m, Attention_LoRA)
                           and (m.update_energy_reg_weight or m.update_spectrum_balance_weight)]
        protection_layers = [m for m in self._network.modules()
                             if isinstance(m, Attention_LoRA) and m.use_main_protect
                             and m.protect_mode != 'legacy' and m.protect_loss_weight > 0]
        if use_gao_enabled and not params:
            raise RuntimeError("GAO 未找到可训练的 LoRA 参数。")

        def compute_loss(logits, labels, features, teacher_features=None):
            if self.ca_plus and self.ca_plus_mode in ("single_ce", "single_cosface"):
                loss = self._ca_plus_single_loss(features, labels)
            else:
                loss = loss_cos(logits, labels)
            if teacher_features is not None:
                loss = loss + self.feature_distill_weight * self._feature_distillation_loss(
                    features, teacher_features)
            input_replay_loss = self._input_proto_replay_loss()
            if input_replay_loss is not None:
                loss = loss + self.input_proto_weight * input_replay_loss
            token_loss = self._token_prototype_loss()
            if token_loss is not None:
                loss = loss + self.token_proto_weight * token_loss
            if b_orth_weight:
                for module in b_orth_layers:
                    loss = loss + b_orth_weight * module.b_orthogonality_loss()
            if self._cur_task > 0 and spectral_layers:
                loss = loss + torch.stack([module.update_spectral_regularization()
                                           for module in spectral_layers]).mean()
            if protection_layers:
                from utils.sculptlora_protection import penalty
                loss = loss + torch.stack([penalty(module) for module in protection_layers]).mean()
            return loss

        for epoch in prog_bar:
            self._network.train()
            losses, correct, total, num_batches = 0.0, 0, 0, 0
            for _, inputs, targets in train_loader:
                inputs, targets = inputs.to(self._device), targets.to(self._device)
                mask = ((targets >= self._known_classes) & (targets < self._total_classes)).nonzero(as_tuple=True)[0]
                if mask.numel() == 0:
                    continue
                inputs = inputs.index_select(0, mask)
                targets = targets.index_select(0, mask) - self._known_classes
                if accum_steps > 1:
                    optimizer.zero_grad()
                    batch_samples = targets.numel()
                    for images, labels in zip(inputs.chunk(accum_steps), targets.chunk(accum_steps)):
                        teacher = None
                        if distill_enabled:
                            with torch.no_grad():
                                teacher = self._old_network(images)["features"].detach()
                        output = self._network(images)
                        logits = output["logits"]
                        loss = compute_loss(logits, labels, output["features"], teacher)
                        replay_loss = self._ca_plus_replay_loss(output["features"], labels)
                        if replay_loss is not None:
                            loss = loss + self.ca_plus_weight * replay_loss
                        weighted_loss = loss * (labels.numel() / batch_samples)
                        weighted_loss.backward()
                        losses += weighted_loss.detach().item()
                        correct += logits.detach().argmax(dim=1).eq(labels).sum().item()
                        del output, logits, loss, replay_loss, weighted_loss, teacher
                    optimizer.step()
                    num_batches += 1
                    total += batch_samples
                    continue
                teacher_features = None
                if distill_enabled:
                    # Same augmented images; one frozen teacher forward per batch,
                    # reused for both GAO target subsets.
                    with torch.no_grad():
                        teacher_features = self._old_network(inputs)["features"].detach()
                use_gao = False
                if use_gao_enabled:
                    classes = torch.unique(targets)
                    if classes.numel() > 1:
                        perm = classes[torch.randperm(classes.numel(), device=classes.device)]
                        m = classes.numel() // 2
                        g1 = torch.isin(targets, perm[:m]).nonzero(as_tuple=True)[0]
                        g2 = torch.isin(targets, perm[m:]).nonzero(as_tuple=True)[0]
                        use_gao = g1.numel() > 0 and g2.numel() > 0

                if not use_gao:
                    optimizer.zero_grad()
                    output = self._network(inputs)
                    logits = output["logits"]
                    loss = compute_loss(logits, targets, output["features"], teacher_features)
                    replay_loss = self._ca_plus_replay_loss(output["features"], targets)
                    if replay_loss is not None:
                        loss = loss + self.ca_plus_weight * replay_loss
                    loss.backward()
                    optimizer.step()
                else:
                    x1, y1, x2, y2 = inputs[g1], targets[g1], inputs[g2], targets[g2]
                    rho = -float(self.args["rho"]) * torch.rand((), device=self._device)

                    def perturb_and_train(x_src, y_src, x_tgt, y_tgt, teacher_tgt):
                        optimizer.zero_grad()
                        source_output = self._network(x_src)
                        meta_loss = (self._ca_plus_single_loss(source_output["features"], y_src)
                                     if self.ca_plus and self.ca_plus_mode in ("single_ce", "single_cosface")
                                     else loss_cos(source_output["logits"], y_src))
                        grads = torch.autograd.grad(meta_loss, params, create_graph=False)
                        with torch.no_grad():
                            eps = [rho.to(g) * g / (g.norm() + 1e-12) for g in grads]
                            for p, e in zip(params, eps):
                                p.add_(e)
                        try:
                            optimizer.zero_grad()
                            out_dict = self._network(x_tgt)
                            out = out_dict["logits"]
                            loss_t = compute_loss(out, y_tgt, out_dict["features"], teacher_tgt)
                            replay_loss = self._ca_plus_replay_loss(out_dict["features"], y_tgt)
                            if replay_loss is not None:
                                loss_t = loss_t + self.ca_plus_weight * replay_loss
                            loss_t.backward()
                            optimizer.step()
                        finally:
                            with torch.no_grad():
                                for p, e in zip(params, eps):
                                    p.sub_(e)
                        return loss_t.detach(), out.detach()

                    loss2, out2 = perturb_and_train(x1, y1, x2, y2,
                                                  teacher_features[g2] if teacher_features is not None else None)
                    loss1, out1 = perturb_and_train(x2, y2, x1, y1,
                                                  teacher_features[g1] if teacher_features is not None else None)
                    logits, targets = torch.cat([out1, out2]), torch.cat([y1, y2])
                    loss = loss1 + loss2

                # 两个分支共用统计
                losses += loss.detach().item()
                num_batches += 1
                correct += logits.detach().argmax(dim=1).eq(targets).sum().item()
                total += targets.numel()

            if num_batches == 0:
                raise RuntimeError(f"无有效训练样本，期望标签范围=[{self._known_classes}, {self._total_classes})。")
            scheduler.step()
            info = (f"Task {self._cur_task}, Epoch {epoch + 1}/{self.run_epoch} => "
                    f"Loss {losses / num_batches:.3f}, Train_accy {100.0 * correct / total:.2f}")
            prog_bar.set_description(info)

        eval_interval = int(self.args.get('eval_interval', 1))
        num_tasks = getattr(self, '_eval_num_tasks', self.total_sessions)
        if should_evaluate_task(self._cur_task + 1, num_tasks, eval_interval):
            test_acc = self._compute_accuracy(self._network, test_loader)
            logging.info(f"Task {self._cur_task}, Training finished, Test_accy {test_acc:.2f}")


    def accuracy(self, y_pred, y_true, accuracy_matrix=False):
        assert len(y_pred) == len(y_true), 'Data length error.'
        all_acc = {}
        all_acc['total'] = np.around((y_pred == y_true).sum() * 100 / len(y_true), decimals=2)

        boundaries = np.cumsum([0, *self.task_sizes])
        for i, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
            idxes = np.where((y_true >= start) & (y_true < end))[0]
            label = f'{start:02d}-{end - 1:02d}'
            all_acc[label] = np.around((y_pred[idxes] == y_true[idxes]).sum() * 100 / len(idxes), decimals=2)
            if accuracy_matrix:
                self.acc_matrix[i, self._cur_task] = all_acc[label]

        # Old accuracy
        idxes = np.where(y_true < self._known_classes)[0]
        all_acc['old'] = 0 if len(idxes) == 0 else np.around((y_pred[idxes] == y_true[idxes]).sum() * 100 / len(idxes),
                                                             decimals=2)

        # New accuracy
        idxes = np.where(y_true >= self._known_classes)[0]
        all_acc['new'] = np.around((y_pred[idxes] == y_true[idxes]).sum() * 100 / len(idxes), decimals=2)

        return all_acc

    def _evaluate(self, y_pred, y_true, accuracy_matrix=False):
        ret = {}
        # print(len(y_pred), len(y_true))
        grouped = self.accuracy(y_pred, y_true, accuracy_matrix=accuracy_matrix)
        ret['grouped'] = grouped
        ret['top1'] = grouped['total']
        return ret

    def _eval_cnn(self, loader):
        self._network.eval()
        y_pred, y_true = [], []
        y_pred_with_task = []
        y_pred_task, y_true_task = [], []

        boundaries = torch.tensor(np.cumsum([0, *self.task_sizes]), device=self._device)
        for _, (_, inputs, targets) in enumerate(loader):
            inputs = inputs.to(self._device)
            targets = targets.to(self._device)

            with torch.no_grad():
                outputs = self._network.interface(inputs)

            predicts = torch.topk(outputs, k=self.topk, dim=1, largest=True, sorted=True)[1].view(-1)  # [bs, topk]
            task_ids = torch.bucketize(targets, boundaries[1:], right=True)
            y_true_task.append(task_ids.cpu())
            y_pred_task.append(torch.bucketize(predicts, boundaries[1:], right=True).cpu())
            classes = torch.arange(outputs.shape[1], device=outputs.device)
            mask = ((classes[None, :] >= boundaries[task_ids, None])
                    & (classes[None, :] < boundaries[task_ids + 1, None]))
            predicts_with_task = outputs.masked_fill(~mask, -torch.inf).argmax(dim=1)

            y_pred.append(predicts.cpu().numpy())
            y_pred_with_task.append(predicts_with_task.cpu().numpy())
            y_true.append(targets.cpu().numpy())

        return np.concatenate(y_pred), np.concatenate(y_pred_with_task), np.concatenate(y_true), torch.cat(
            y_pred_task), torch.cat(y_true_task)  # [N, topk]

    def _compute_accuracy(self, model, loader):
        model.eval()
        correct, total = 0, 0
        for i, (_, inputs, targets) in enumerate(loader):
            inputs = inputs.to(self._device)
            with torch.no_grad():
                outputs = model.interface(inputs)
            predicts = torch.max(outputs, dim=1)[1]
            correct += (predicts.cpu() == targets).sum()
            total += len(targets)

        return np.around(tensor2numpy(correct) * 100 / total, decimals=2)

    def _stage2_compact_classifier(self, task_size, ca_epochs=5):
        for p in self._network.classifier_pool[:self._cur_task + 1].parameters():
            p.requires_grad = True

        run_epochs = ca_epochs
        crct_num = self._total_classes
        param_list = [p for p in self._network.classifier_pool.parameters() if p.requires_grad]
        classifier_lr = self.args["ca_lrate"]
        network_params = [{'params': param_list, 'lr': classifier_lr,
                           'weight_decay': 0.0005}]
        optimizer = optim.SGD(network_params, lr=classifier_lr, momentum=0.9, weight_decay=0.0005)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=run_epochs)

        # loss_cos:AngularPenaltySMLoss = AngularPenaltySMLoss(loss_type='cosface',s=1.0, m=self.margin)

        self._network.to(self._device)

        self._network.eval()
        for epoch in range(run_epochs):
            losses = 0.

            sampled_data = []
            sampled_label = []
            num_sampled_pcls = 256

            for c_id in range(crct_num):
                t_id = c_id // task_size
                decay = (t_id + 1) / (self._cur_task + 1) * 0.1
                cls_mean = self._class_means[c_id].to(self._device) * (0.9 + decay)
                cls_cov = self._class_covs[c_id].to(self._device)

                m = MultivariateNormal(cls_mean.float(), cls_cov.float())

                sampled_data_single = m.sample(sample_shape=(num_sampled_pcls,))
                sampled_data.append(sampled_data_single)
                sampled_label.extend([c_id] * num_sampled_pcls)

            sampled_data = torch.cat(sampled_data, dim=0).float().to(self._device)
            sampled_label = torch.tensor(sampled_label).long().to(self._device)

            inputs = sampled_data
            targets = sampled_label

            sf_indexes = torch.randperm(inputs.size(0))
            inputs = inputs[sf_indexes]
            targets = targets[sf_indexes]

            for _iter in range(crct_num):
                inp = inputs[_iter * num_sampled_pcls:(_iter + 1) * num_sampled_pcls]
                tgt = targets[_iter * num_sampled_pcls:(_iter + 1) * num_sampled_pcls]
                # -stage two only use classifiers
                outputs = self._network(inp, fc_only=True)
                logits = outputs

                if self.logit_norm is not None:
                    per_task_norm = []
                    prev_t_size = 0
                    cur_t_size = 0
                    for _ti in range(self._cur_task + 1):
                        cur_t_size += self.task_sizes[_ti]
                        temp_norm = torch.norm(logits[:, prev_t_size:cur_t_size], p=2, dim=-1, keepdim=True) + 1e-7
                        per_task_norm.append(temp_norm)
                        prev_t_size += self.task_sizes[_ti]
                    per_task_norm = torch.cat(per_task_norm, dim=-1)
                    norms = per_task_norm.mean(dim=-1, keepdim=True)

                    norms_all = torch.norm(logits[:, :crct_num], p=2, dim=-1, keepdim=True) + 1e-7
                    decoupled_logits = torch.div(logits[:, :crct_num], norms) / self.logit_norm
                    loss = F.cross_entropy(decoupled_logits, tgt)
                else:
                    loss = F.cross_entropy(logits[:, :crct_num] * self.args["scale"], tgt)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses += loss.item()

            scheduler.step()
            # test_acc = self._compute_accuracy(self._network, self.test_loader)
            test_acc = 0.0
            info = 'CA Task {} => Loss {:.3f}, Test_accy {:.3f}'.format(
                self._cur_task, losses / self._total_classes, test_acc)
            if epoch == run_epochs - 1:
                logging.info(info)

    def _compute_class_mean(self, data_manager, check_diff=False, oracle=False):
        if self.shared_within_class_cov:
            if check_diff or oracle:
                raise ValueError('Shared covariance supports incremental training statistics only')
            return self._compute_shared_class_statistics(data_manager)
        if hasattr(self, '_class_means') and self._class_means is not None and not check_diff:
            ori_classes = self._class_means.shape[0]
            assert ori_classes == self._known_classes
            new_class_means = torch.zeros((self._total_classes, self.feature_dim))
            new_class_means[:self._known_classes] = self._class_means
            self._class_means = new_class_means
            new_class_cov = torch.zeros((self._total_classes, self.feature_dim, self.feature_dim))
            new_class_cov[:self._known_classes] = self._class_covs
            self._class_covs = new_class_cov
        elif not check_diff:
            self._class_means = torch.zeros((self._total_classes, self.feature_dim))
            self._class_covs = torch.zeros((self._total_classes, self.feature_dim, self.feature_dim))

        for class_idx in range(self._known_classes, self._total_classes):
            data, targets, idx_dataset = data_manager.get_dataset(np.arange(class_idx, class_idx + 1), source='train',
                                                                  mode='test', ret_data=True)
            idx_loader = DataLoader(idx_dataset, batch_size=64, shuffle=False, num_workers=4)
            if self.args.get('statistics_encoder', 'adapted') == 'frozen_pretrained':
                vectors = self._extract_statistics_vectors(idx_loader)
            else:
                vectors, _ = self._extract_vectors(idx_loader)

            class_mean = torch.mean(torch.tensor(vectors), dim=0)
            class_cov = torch.cov(torch.tensor(vectors, dtype=torch.float64).T) + torch.eye(class_mean.shape[-1]) * 1e-3

            self._class_means[class_idx, :] = class_mean.detach()
            self._class_covs[class_idx, ...] = class_cov.detach()

    @torch.no_grad()
    def _extract_statistics_vectors(self, loader):
        self._network.eval()
        return torch.cat([
            self._network.extract_statistics_vector(inputs.to(self._device)).float().cpu()
            for _, inputs, _ in loader
        ], dim=0)

    @torch.no_grad()
    def _compute_shared_class_statistics(self, data_manager):
        from utils.sculptlora_statistics import PooledWithinClassCovariance

        if self._pooled_within_class is None:
            self._pooled_within_class = PooledWithinClassCovariance(self.feature_dim)
        pool = self._pooled_within_class
        if pool.classes != self._known_classes:
            raise RuntimeError('Pooled covariance must include each seen class exactly once')
        means = torch.zeros(self._total_classes, self.feature_dim)
        if self._known_classes:
            means[:self._known_classes] = self._class_means
        for class_idx in range(self._known_classes, self._total_classes):
            dataset = data_manager.get_dataset(np.arange(class_idx, class_idx + 1),
                                               source='train', mode='test')
            loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False,
                                num_workers=self.num_workers)
            means[class_idx] = pool.add_class(self._extract_statistics_vectors(loader))
        self._class_means = means
        # All class Gaussians share one matrix; expand avoids C copies of D x D.
        covariance = pool.covariance(ridge=1e-3)
        self._class_covs = covariance.unsqueeze(0).expand(self._total_classes, -1, -1)
        self._ca_plus_distributions = None
        self._ca_plus_distribution_classes = 0
        logging.info('Shared within-class covariance: classes=%d df=%d encoder=%s ridge=0.001',
                     pool.classes, pool.degrees_of_freedom,
                     self.args.get('statistics_encoder', 'adapted'))

    def displacement(self, Y1, Y2, embedding_old, sigma):
        DY = Y2 - Y1
        distance = np.sum((np.tile(Y1[None, :, :], [embedding_old.shape[0], 1, 1]) - np.tile(
            embedding_old[:, None, :], [1, Y1.shape[0], 1])) ** 2, axis=2)
        W = np.exp(-distance / (2 * sigma ** 2)) + 1e-5
        W_norm = W / np.tile(np.sum(W, axis=1)[:, None], [1, W.shape[1]])
        displacement = np.sum(np.tile(W_norm[:, :, None], [
            1, 1, DY.shape[1]]) * np.tile(DY[None, :, :], [W.shape[0], 1, 1]), axis=1)
        return displacement

    def extract_features(self, trainloader, model, task_id=None):
        model = model.eval()
        embedding_list = []
        label_list = []
        with torch.no_grad():
            for i, batch in enumerate(trainloader):
                (_, data, label) = batch
                data = data.to(self._device)
                label = label.to(self._device)
                embedding = model.extract_vector(data, task_id)
                embedding_list.append(embedding.cpu())
                label_list.append(label.cpu())

        embedding_list = torch.cat(embedding_list, dim=0)
        label_list = torch.cat(label_list, dim=0)
        return embedding_list, label_list

    def _extract_vectors_adv(self, loader, old=False):
        if old:
            network = self._old_network
        else:
            network = self._network
        network.eval()
        vectors, targets = [], []
        with torch.no_grad():
            for i, batch in enumerate(loader):
                (_, _inputs, _targets) = batch
                _inputs = _inputs.to(self._device)
                _vectors = network.extract_vector(_inputs)
                vectors.append(_vectors)
                targets.append(_targets)

        return torch.cat(vectors, dim=0), torch.cat(targets, dim=0)

    def shrink_cov(self, cov):
        alpha1 = 10
        alpha2 = 10
        # Compute the mean of the diagonal elements
        diag_mean = torch.mean(torch.diagonal(cov))

        # Create a copy of the covariance matrix with zeroed out diagonals
        off_diag = cov.clone()
        off_diag.fill_diagonal_(0.0)

        # Compute the mean of the off-diagonal elements (non-zero entries)
        mask = off_diag != 0.0
        off_diag_mean = (off_diag * mask).sum() / mask.sum()

        # Identity matrix
        iden = torch.eye(cov.size(0), device=cov.device)

        # Shrink the covariance matrix
        cov_ = cov + (alpha1 * diag_mean * iden) + (alpha2 * off_diag_mean * (1 - iden))

        return cov_

    def _compute_class_invcov(self, data_manager):
        _class_invcovs = torch.zeros((self.class_num, self.feature_dim, self.feature_dim), device=self._device)

        for class_idx in range(self._known_classes, self._total_classes):
            data, targets, idx_dataset = data_manager.get_dataset(np.arange(class_idx, class_idx + 1), source='train',
                                                                  mode='test', ret_data=True)
            idx_loader = DataLoader(idx_dataset, batch_size=64, shuffle=False, num_workers=4)
            vectors, _ = self._extract_vectors_adv(idx_loader, True)

            class_cov = self.shrink_cov(torch.cov(torch.tensor(vectors, dtype=torch.float64).T)) + torch.eye(
                self.feature_dim).to(self._device) * 1e-3
            _class_invcovs[class_idx - self._known_classes, ...] = torch.linalg.pinv(class_cov).detach()

        return _class_invcovs

    ###################################################################################################
    ###################################################################################################
    ###################################################################################################
    ###################################################################################################

    def setup_RP(self):
        self.initiated_G = False
        self._network.use_RP = True
        if self.args['M'] > 0:
            # RP with M > 0
            M = self.args['M']
            self._network.weight = torch.nn.Parameter(
                torch.Tensor(self._total_classes, M).to(device=self._device))  # num classes in task x M
            self._network.W_rand = torch.randn(self._network.dim, M).to(device=self._device)
            self.W_rand = copy.deepcopy(
                self._network.W_rand)  # make a copy that gets passed each time the head is replaced
        else:
            # no RP, only decorrelation
            M = self._network.dim  # this M is L in the paper
        self.Q = torch.zeros(M, self.total_classnum)
        self.G = torch.zeros(M, M)

    def replace_fc(self, trainloader):
        self._network = self._network.eval()

        if self.args['use_RP']:
            # these lines are needed because the CosineLinear head gets deleted between streams and replaced by one with more classes (for CIL)
            self._network.use_RP = True
            if self.args['M'] > 0:
                self._network.W_rand = self.W_rand
            else:
                self._network.W_rand = None

        Features_f = []
        label_list = []
        with torch.no_grad():
            for i, batch in enumerate(trainloader):
                (_, data, label) = batch
                data = data.to(self._device)
                label = label.to(self._device)
                embedding = self._network(data)["features"]
                Features_f.append(embedding.cpu())
                label_list.append(label.cpu())
        # Features_f = F.normalize(torch.cat(Features_f, dim=0), dim=1)
        Features_f = torch.cat(Features_f, dim=0)
        label_list = torch.cat(label_list, dim=0)

        def target2onehot(targets, n_classes):
            onehot = torch.zeros(targets.shape[0], n_classes).to(targets.device)
            onehot.scatter_(dim=1, index=targets.long().view(-1, 1), value=1.0)
            return onehot

        Y = target2onehot(label_list, self.total_classnum)
        if self.args['M'] > 0:
            Features_h = torch.nn.functional.relu(Features_f @ self._network.W_rand.cpu())
        else:
            Features_h = Features_f
        self.Q = self.Q + Features_h.T @ Y
        self.G = self.G + Features_h.T @ Features_h
        ridge = self.optimise_ridge_parameter(Features_h, Y)
        Wo = torch.linalg.solve(self.G + ridge * torch.eye(self.G.size(dim=0)),
                                self.Q).T  # better nmerical stability than .inv
        self._network.weight.data = Wo[0:self._total_classes, :].to(device=self._device)

    def optimise_ridge_parameter(self, Features, Y):
        ridges = 10.0 ** np.arange(3, 9)
        num_val_samples = int(Features.shape[0] * 0.8)
        losses = []
        Q_val = Features[0:num_val_samples, :].T @ Y[0:num_val_samples, :]
        G_val = Features[0:num_val_samples, :].T @ Features[0:num_val_samples, :]
        for ridge in ridges:
            Wo = torch.linalg.solve(G_val + ridge * torch.eye(G_val.size(dim=0)),
                                    Q_val).T  # better nmerical stability than .inv
            Y_train_pred = Features[num_val_samples::, :] @ Wo.T
            losses.append(F.mse_loss(Y_train_pred, Y[num_val_samples::, :]))
        ridge = ridges[np.argmin(np.array(losses))]
        # logging.info("Optimal lambda: " + str(ridge))
        return ridge

    ###################################################################################################
    ###################################################################################################
    ###################################################################################################
    ###################################################################################################
