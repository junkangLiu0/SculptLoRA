"""Shared full-encoder token prototype replay for kpLoRA and MoE2LoRA."""
from datetime import datetime
from pathlib import Path
import logging
import math
import os
import shutil
import tempfile

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from models.decomposed_sculptlora import parse_bool


class TokenPrototypeMixin:
    def _init_token_prototypes(self, args):
        self.use_token_proto_loss = parse_bool(args.get('use_token_proto_loss', False))
        self.token_proto_weight = float(args.get('token_proto_weight', 0.1))
        self.token_proto_temperature = float(args.get('token_proto_temperature', 0.1))
        self.token_proto_batch_size = int(args.get('token_proto_batch_size', 8))
        self.token_proto_noise = float(args.get('token_proto_noise', 1.0))
        for name in ('token_proto_weight', 'token_proto_noise'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(name + ' must be finite and non-negative')
        if not math.isfinite(self.token_proto_temperature) or self.token_proto_temperature <= 0:
            raise ValueError('token_proto_temperature must be finite and positive')
        if self.token_proto_batch_size < 1:
            raise ValueError('token_proto_batch_size must be positive')
        self._token_proto_bank = None
        self._token_proto_targets = None


    @torch.no_grad()
    def _prepare_token_proto_targets(self):
        """Frozen old post-merge anchors plus current-class pre-training anchors."""
        network = self._network.module if isinstance(self._network, torch.nn.DataParallel) else self._network
        bank = self._token_proto_bank
        if bank is None or bank['cls'].shape[0] != self._known_classes:
            raise RuntimeError('Token prototype bank does not match old classes')
        was_training = network.training
        network.eval()
        try:
            count = self._total_classes - self._known_classes
            sums = torch.zeros(count, bank['cls'].shape[-1], device=self._device)
            counts = torch.zeros(count, device=self._device)
            for _, images, targets in self._token_proto_loader:
                labels = targets.to(self._device) - self._known_classes
                features = F.normalize(network.extract_vector(images.to(self._device)).float(), dim=-1)
                sums.index_add_(0, labels, features)
                counts.index_add_(0, labels, torch.ones_like(labels, dtype=counts.dtype))
            if (counts == 0).any():
                raise RuntimeError('Missing current-class training samples for token prototype anchors')
            current = F.normalize(sums / counts[:, None], dim=-1)
            self._token_proto_targets = torch.cat((bank['cls'].to(self._device), current)).detach()
        finally:
            network.train(was_training)


    def _token_prototype_loss(self):
        """Old pseudo tokens -> full student encoder -> all-seen-class prototype CE."""
        if not self.use_token_proto_loss or self.token_proto_weight == 0 or self._known_classes == 0:
            return None
        bank = self._token_proto_bank
        if bank is None or self._token_proto_targets is None:
            raise RuntimeError('Token replay requires saved tokens and prepared CLS anchors')
        # Sample classes uniformly with replacement. Keep the large token bank
        # on CPU and transfer only this batch, rather than all old classes.
        labels_cpu = torch.randint(self._known_classes, (self.token_proto_batch_size,))
        mean = bank['mean'][labels_cpu].to(self._device)
        std = bank['std'][labels_cpu].to(self._device)
        tokens = (mean + self.token_proto_noise * std * torch.randn_like(mean)).detach()
        network = self._network.module if isinstance(self._network, torch.nn.DataParallel) else self._network
        tokens = tokens.to(network.image_encoder.cls_token)
        cls = network.image_encoder.forward_tokens(tokens, self._cur_task)[:, 0]
        logits = F.normalize(cls.float(), dim=-1) @ self._token_proto_targets.detach().T
        return F.cross_entropy(logits / self.token_proto_temperature, labels_cpu.to(self._device))


    @torch.no_grad()
    def _update_token_prototypes(self, data_manager):
        """Store per-position diagonal Gaussian tokens and normalized final CLS.

        Uses current-class training images only, after LoRA merging. Tokens
        include position embeddings and are BEFORE block0/norm1, preserving
        the encoder residual path. No raw images or test samples are stored.
        """
        network = self._network.module if isinstance(self._network, torch.nn.DataParallel) else self._network
        was_training = network.training
        network.eval()
        try:
            dataset = data_manager.get_dataset(
                np.arange(self._known_classes, self._total_classes), source='train', mode='test')
            loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False,
                                num_workers=self.num_workers, pin_memory=True)
            count = self._total_classes - self._known_classes
            counts = torch.zeros(count, device=self._device)
            sums = squares = cls_sums = None
            for _, images, targets in loader:
                labels = targets.to(self._device) - self._known_classes
                tokens = network.image_encoder.embed_tokens(images.to(self._device))
                features = F.normalize(network.image_encoder.forward_tokens(
                    tokens, self._cur_task)[:, 0].float(), dim=-1)
                tokens = tokens.float()
                if sums is None:
                    sums = torch.zeros((count,) + tokens.shape[1:], device=self._device)
                    squares = torch.zeros_like(sums)
                    cls_sums = torch.zeros(count, features.shape[-1], device=self._device)
                sums.index_add_(0, labels, tokens)
                squares.index_add_(0, labels, tokens.square())
                cls_sums.index_add_(0, labels, features)
                counts.index_add_(0, labels, torch.ones_like(labels, dtype=counts.dtype))
            if sums is None or (counts == 0).any():
                raise RuntimeError('Missing training samples for token prototypes')
            mean = sums / counts[:, None, None]
            std = (squares / counts[:, None, None] - mean.square()).clamp_min(0).sqrt()
            current = {'mean': mean.cpu(), 'std': std.cpu(),
                       'cls': F.normalize(cls_sums / counts[:, None], dim=-1).cpu()}
            previous = self._token_proto_bank
            if (previous is None and self._known_classes != 0) or (
                    previous is not None and previous['cls'].shape[0] != self._known_classes):
                raise RuntimeError('Token prototype bank class count mismatch')
            self._token_proto_bank = {
                key: torch.cat((previous[key], value), dim=0) if previous is not None else value
                for key, value in current.items()}
            self._token_proto_targets = None
            self._save_token_prototypes(current)
        finally:
            network.train(was_training)

    def _save_token_prototypes(self, current):
        """Archive only this task's classes; training uses the cumulative RAM bank.

        Concatenate task files in task order to reconstruct the complete bank.
        A failed optional archive must not discard the in-memory training state.
        """
        temporary = None
        try:
            if not hasattr(self, '_token_proto_dir'):
                self._token_proto_dir = Path(self.args.get('logdir', 'logs')) / 'token_prototypes' / (
                    'seed%s_%s' % (self.args.get('seed'), datetime.now().strftime('%Y%m%d_%H%M%S_%f')))
            self._token_proto_dir.mkdir(parents=True, exist_ok=True)
            destination = self._token_proto_dir / ('task_%02d.pt' % self._cur_task)
            # Leave room for logs and serialization overhead. This preflight is
            # advisory: writes can still fail when another process fills disk.
            required = sum(v.numel() * v.element_size() for v in current.values()) + 64 * 1024**2
            if shutil.disk_usage(self._token_proto_dir).free < required:
                logging.warning('Skipping token prototype archive: insufficient disk space (need %.1f MiB). '
                                'Cumulative prototypes remain in RAM; training continues.', required / 1024**2)
                return False
            fd, filename = tempfile.mkstemp(prefix=destination.name + '.', suffix='.tmp',
                                            dir=self._token_proto_dir)
            os.close(fd)
            temporary = Path(filename)
            torch.save({'bank': current, 'task_sizes': list(self.task_sizes),
                        'task': self._cur_task, 'seed': self.args.get('seed'), 'dataset': self.dataset,
                        'storage': 'task_delta_v1',
                        'class_ids': torch.arange(self._known_classes, self._total_classes),
                        'space': 'post_position_embedding_pre_block0_residual_tokens',
                        'distribution': 'positionwise_diagonal_gaussian'}, temporary)
            os.replace(temporary, destination)
            logging.info('Saved token prototypes: %s (new_classes=%d total_classes=%d)', destination,
                         self._total_classes - self._known_classes, self._total_classes)
            return True
        except (OSError, RuntimeError) as exc:
            logging.warning('Token prototype archive failed: %s. Prototypes remain in RAM; training continues.', exc)
            return False
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError as exc:
                    logging.warning('Could not remove incomplete token archive %s: %s', temporary, exc)

