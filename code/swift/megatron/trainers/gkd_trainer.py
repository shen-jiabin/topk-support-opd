# Copyright (c) ModelScope Contributors. All rights reserved.
import io
import math
import os
import random
import re
import time
import torch
import torch.nn.functional as F
from contextlib import contextmanager
from enum import Enum
from functools import partial
from mcore_bridge import set_random_seed
from megatron.core import mpu, tensor_parallel
from megatron.core.pipeline_parallel import get_forward_backward_func
from megatron.core.rerun_state_machine import RerunDataIterator
from transformers import AutoConfig
from transformers.utils import ContextManagers
from typing import Dict, List, Optional, Tuple, Union

from swift.megatron.arguments import MegatronArguments
from swift.megatron.model import get_mcore_model
from swift.rlhf_trainers.gkd_trainer import TeacherOutput
from swift.template import Template
from swift.utils import get_logger, is_last_rank, to_device
from ..utils import forward_step_helper, get_padding_to
from .rlhf_mixin import MegatronRLHFTrainer
from .rollout_mixin import MegatronRolloutMixin
from .utils import load_megatron_model_to_gpu, offload_megatron_model_to_cpu
from .vocab_parallel_utils import vocab_parallel_kl_div, vocab_parallel_log_softmax

logger = get_logger()


class DataSource(str, Enum):
    """Data source for GKD training."""
    DATASET = 'dataset'  # Offline: use responses from dataset
    STUDENT = 'student'  # On-policy: use student-generated responses
    TEACHER = 'teacher'  # Sequential KD: use teacher-generated responses


class MegatronGKDTrainer(MegatronRolloutMixin, MegatronRLHFTrainer):

    def __init__(self, args: MegatronArguments, template, **kwargs):
        self.vllm_client = kwargs.pop('vllm_client', None)

        # GKD-specific parameters
        self.beta = args.beta  # JSD interpolation coefficient
        self.temperature = args.temperature
        self.lmbda = args.lmbda  # On-policy probability
        self.seq_kd = args.seq_kd  # Sequential KD: use teacher-generated responses
        self.offload_teacher_model = args.offload_teacher_model  # Offload teacher to CPU
        self.teacher_model_server = getattr(args, 'teacher_model_server', None)
        self.teacher_model_servers = getattr(args, '_teacher_model_servers_dict', None)
        self.use_teacher_api = (self.teacher_model_server is not None or self.teacher_model_servers is not None)
        self._is_self_distillation = (
            args.teacher_model is None and self.teacher_model_server is None and self.teacher_model_servers is None)
        self._teacher_use_disable_adapter = getattr(args, '_teacher_use_disable_adapter', False)
        if self._teacher_use_disable_adapter:
            logger.info('Self-distillation mode: using disable_adapter() for fixed teacher (no extra model)')
        self.sft_alpha = getattr(args, 'sft_alpha', 0.0)  # Weight for SFT loss

        # GKD top-k logits configuration
        self.gkd_logits_topk = getattr(args, 'gkd_logits_topk', None)
        self.gkd_tool_entry_prefix = getattr(args, 'gkd_tool_entry_prefix', None)
        self.gkd_support_mode = getattr(args, 'gkd_support_mode', 'teacher_topk')
        self.gkd_student_logits_topk = getattr(args, 'gkd_student_logits_topk', None)
        if self.gkd_support_mode == 'teacher_student_union' and self.gkd_student_logits_topk is None:
            self.gkd_student_logits_topk = self.gkd_logits_topk
        self.gkd_response_entry_tool_support_injection = getattr(
            args, 'gkd_response_entry_tool_support_injection', False)
        self.gkd_response_all_position_tool_support_injection = getattr(
            args, 'gkd_response_all_position_tool_support_injection', False)
        self.gkd_response_all_position_probability_matched_placebo = getattr(
            args, 'gkd_response_all_position_probability_matched_placebo', False)
        self.gkd_response_all_position_identity_rerouted_gradient = getattr(
            args, 'gkd_response_all_position_identity_rerouted_gradient', False)
        self.gkd_response_all_position_tool_logit_penalty = getattr(
            args, 'gkd_response_all_position_tool_logit_penalty', None)

        # Multi-teacher API configuration
        self.teacher_api_type = getattr(args, 'teacher_api_type', 'vllm')
        self.teacher_api_max_workers = getattr(args, 'teacher_api_max_workers', 1)
        self.teacher_api_nginx_conf = getattr(args, 'teacher_api_nginx_conf', None)
        self.teacher_api_min_success_ratio = getattr(args, 'teacher_api_min_success_ratio', 0.8)
        self.teacher_api_max_step_retries = getattr(args, 'teacher_api_max_step_retries', 1)
        self._teacher_model_name_cache = {}  # per-URL model name cache
        self._auto_workers_check_interval = 10
        self._auto_workers_last_check_step = -1
        self._auto_workers_current = 1

        if self.use_teacher_api:
            if self.teacher_model_servers:
                logger.info(f'Using multi-teacher API routing: {list(self.teacher_model_servers.keys())}, '
                            f'top_logprobs={self.gkd_logits_topk}')
            else:
                logger.info(f'Using teacher model API for logprobs, top_logprobs={self.gkd_logits_topk}')
        if self.gkd_response_entry_tool_support_injection:
            logger.info('Response-entry tool-entry support injection is enabled.')
        if self.gkd_response_all_position_tool_support_injection:
            logger.info('Response all-position tool-entry support injection is enabled.')
        if self.gkd_response_all_position_probability_matched_placebo:
            logger.info('Response all-position probability-matched non-tool placebo is enabled.')
        if self.gkd_response_all_position_identity_rerouted_gradient:
            logger.info(
                'Response all-position identity-rerouted logit-gradient control is enabled.')
        if self.gkd_response_all_position_tool_logit_penalty is not None:
            logger.info(
                'Response all-position tool-entry probability penalty is enabled '
                f'(weight={self.gkd_response_all_position_tool_logit_penalty}).')
        if self.gkd_support_mode == 'teacher_student_union':
            logger.info(
                'Exact teacher/student top-k union support is enabled '
                f'(teacher_k={self.gkd_logits_topk}, student_k={self.gkd_student_logits_topk}).')

        self.use_vllm = getattr(args, 'use_vllm', False)
        super().__init__(args, template)

        # Get device for data processing
        self.device = torch.cuda.current_device()

        # Initialize vLLM rollout engine if on-policy generation is enabled
        self._init_rollout_engine()

        # Truncation strategy for handling sequences that exceed max_length
        self.truncation_strategy = args.truncation_strategy
        self.max_completion_length = args.max_completion_length

        # Loss optimization methods
        self.teacher_loss_weights = getattr(args, '_teacher_loss_weights_dict', None)
        self.gkd_entropy_normalization = getattr(args, 'gkd_entropy_normalization', False)
        self.gkd_uncertainty_weighting = getattr(args, 'gkd_uncertainty_weighting', False)
        self.gkd_jsd_global_reweight = getattr(args, 'gkd_jsd_global_reweight', False)
        self.gkd_jsd_global_reweight_alpha = getattr(args, 'gkd_jsd_global_reweight_alpha', 0.3)
        self.gkd_jsd_global_reweight_zmax = getattr(args, 'gkd_jsd_global_reweight_zmax', 3.0)
        self.gkd_jsd_global_reweight_min = getattr(args, 'gkd_jsd_global_reweight_min', 0.25)
        self.gkd_jsd_global_reweight_max = getattr(args, 'gkd_jsd_global_reweight_max', 2.0)
        self.gkd_jsd_clamp_factor = getattr(args, 'gkd_jsd_clamp_factor', None)
        self.gkd_jsd_clamp_scope = getattr(args, 'gkd_jsd_clamp_scope', 'all')
        self.gkd_jsd_clamp_k = getattr(args, 'gkd_jsd_clamp_k', 4)
        self.gkd_jsd_hard_clip = getattr(args, 'gkd_jsd_hard_clip', None)
        self.gkd_per_sample_norm = getattr(args, 'gkd_per_sample_norm', False)

        # Diagnostics & monitoring
        self.gkd_monitoring = getattr(args, 'gkd_monitoring', False)
        self.gkd_diag_steps = getattr(args, 'gkd_diag_steps', 0)
        self.gkd_diag_samples = getattr(args, 'gkd_diag_samples', 2)
        self.gkd_diag_topk = getattr(args, 'gkd_diag_topk', None) or self.gkd_logits_topk or 20
        self._diag_sample_count = 0  # tracks samples collected across micro-batches in one diag step
        self._diag_tag_counts = {}
        self._diag_target_tags = None
        self._last_diag_per_token_jsd = None
        self._last_diag_per_token_clamped = None
        self._last_diag_sample_stats = None
        self._monitoring_accumulator = {}
        self._decision_token_id_cache = None
        self._mode_switch_token_id_cache = None
        self._cum_exposure_stats = {}
        self._union_protocol_checked = False
        self._identity_rerouted_protocol_checked = False

        tool_id, _ = self._get_decision_token_ids()
        if tool_id is None:
            raise RuntimeError('Could not resolve the configured GKD tool-entry token.')
        tokenizer = getattr(self.template, 'tokenizer', None)
        token_text = tokenizer.decode([tool_id]) if tokenizer is not None else None
        configured_prefix = self.gkd_tool_entry_prefix or '<tool_call>'
        logger.info(
            f'GKD tool-entry probe: prefix={configured_prefix!r}, '
            f'token_id={tool_id}, token={token_text!r}')

        # Uncertainty weighting: learnable log_sigma per tag
        self._uncertainty_log_sigmas = None
        self._uncertainty_optimizer = None
        if self.gkd_uncertainty_weighting:
            tags = list(getattr(args, '_teacher_model_servers_dict', {}).keys())
            self._uncertainty_tags = tags
            self._uncertainty_log_sigmas = torch.nn.ParameterDict({
                tag: torch.nn.Parameter(torch.zeros(1, device='cuda')) for tag in tags
            })
            self._uncertainty_optimizer = torch.optim.Adam(self._uncertainty_log_sigmas.parameters(), lr=1e-3)

        self.resample_data_iterator = None

    def train(self, train_dataset, val_dataset):
        if self.truncation_strategy == 'delete':
            self.resample_data_iterator = self._init_resample_data_iterator(train_dataset)
        super().train(train_dataset, val_dataset)

    def prepare_model(self):
        super().prepare_model()
        if self.use_teacher_api or self._is_self_distillation:
            if self._is_self_distillation:
                logger.info('Self-distillation mode: using student model as teacher (no separate teacher loaded)')
            elif self.teacher_model_servers:
                logger.info(f'Skipping local teacher model loading - using multi-teacher API: '
                            f'{list(self.teacher_model_servers.keys())}')
            else:
                logger.info('Skipping local teacher model loading - using external API for teacher logprobs')
            return
        args = self.args
        vp_size = getattr(args, 'virtual_pipeline_model_parallel_size')
        assert vp_size is None or vp_size == 1, 'GKD currently does not support VPP.'
        self.teacher_hf_config = AutoConfig.from_pretrained(args.teacher_model_dir, trust_remote_code=True)
        self.teacher_models = get_mcore_model(args, self.teacher_hf_config)
        self.teacher_config = self.teacher_models[0].config
        if not args.use_cpu_initialization:
            # same as wrap_model in megatron_lm_utils.py
            for teacher_model in self.teacher_models:
                teacher_model.cuda(torch.cuda.current_device())
        for teacher_model in self.teacher_models:
            teacher_model.requires_grad_(False)
            teacher_model.eval()
        self.teacher_config.bridge.load_weights(self.teacher_models, args.teacher_model_dir)

        # Offload teacher models to CPU if enabled
        if self.offload_teacher_model:
            self._offload_teacher_models()
            logger.info('Teacher models offloaded to CPU to save GPU memory')

    def _offload_teacher_models(self):
        """Offload teacher models to CPU to save GPU memory."""
        if self.teacher_models and not self.use_teacher_api:
            offload_megatron_model_to_cpu(self.teacher_models)

    def _load_teacher_models_to_gpu(self):
        """Load teacher models back to GPU."""
        if self.teacher_models and not self.use_teacher_api:
            load_megatron_model_to_gpu(self.teacher_models, load_grad=False)

    @contextmanager
    def load_teacher_model_context(self):
        """Context manager to load teacher models for forward pass and optionally offload after.

        When offload_teacher_model is enabled:
        - Load teacher models to GPU before forward pass
        - Offload teacher models to CPU after forward pass

        This saves GPU memory during the training step.
        """
        if not self.offload_teacher_model:
            yield
            return

        self._load_teacher_models_to_gpu()
        try:
            yield
        finally:
            self._offload_teacher_models()

    @contextmanager
    def _template_context(self, template: Template, max_length: Optional[int] = None):
        """Context manager to temporarily modify max_length constraint from template."""
        original_max_length = template.max_length
        template.max_length = max_length
        try:
            yield
        finally:
            template.max_length = original_max_length

    def _build_opsd_teacher_data(self, inputs: List[Dict]) -> Optional[List[Dict]]:
        """Build teacher data for OPSD by replacing the last user message with teacher_prompt."""
        if not all('teacher_prompt' in data and data['teacher_prompt'] for data in inputs):
            return None
        teacher_data = []
        for data in inputs:
            teacher_item = {k: v for k, v in data.items() if k != 'teacher_prompt'}
            messages = [dict(m) for m in data.get('messages', [])]
            for msg in reversed(messages):
                if msg['role'] == 'user':
                    msg['content'] = data['teacher_prompt']
                    break
            teacher_item['messages'] = messages
            teacher_data.append(teacher_item)
        return teacher_data

    def _encode_batch(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        """Encode a batch of raw data into model inputs."""
        template = self.template
        args = self.args
        max_length = template.max_length + self.max_completion_length
        with self._template_context(template, max_length=max_length):
            encoded_list = [template.encode(data, return_length=True) for data in batch]
            gkd_input_ids_list = [encoded['input_ids'] for encoded in encoded_list if encoded.get('input_ids') is not None]
            gkd_labels_list = [encoded.get('labels') for encoded in encoded_list if encoded.get('input_ids') is not None]
            gkd_sample_lengths = [len(input_ids) for input_ids in gkd_input_ids_list]
            padding_to = get_padding_to(args)
            encoded_batch = to_device(template.data_collator(encoded_list, padding_to=padding_to), self.device)

        encoded_batch['num_samples'] = len(batch)
        encoded_batch['_gkd_input_ids_list'] = gkd_input_ids_list
        encoded_batch['_gkd_labels_list'] = gkd_labels_list
        encoded_batch['_gkd_sample_lengths'] = gkd_sample_lengths
        return encoded_batch

    @staticmethod
    def _truncate_batch_meta(meta: Optional[List], batch_size: int, name: str) -> Optional[List]:
        """Keep per-sample metadata aligned with the encoded tensor batch."""
        if meta is None:
            return None
        if len(meta) < batch_size:
            raise RuntimeError(f'{name} has {len(meta)} entries but encoded batch has {batch_size} samples.')
        if len(meta) > batch_size:
            logger.warning_once(
                f'{name} has {len(meta)} entries but encoded batch has {batch_size} samples; '
                'truncating metadata to match encoded samples. This usually means some samples were '
                'dropped during encoding/truncation.')
        return meta[:batch_size]

    def _get_random_num(self) -> float:
        """Generate a deterministic random number consistent across all processes.

        Uses an isolated Random instance with seed based on args.seed + step counter

        Returns:
            float: A random number in the range [0.0, 1.0).
        """
        seed = int(getattr(self.args, 'seed', 0))
        seed += int(self._step)
        rng = random.Random(seed)
        return rng.random()

    def _determine_data_source(self) -> DataSource:
        """Determine data source for current step based on GKD algorithm.

        GKD training mode selection logic:
        1. With probability lmbda: On-Policy (student generates)
        2. If seq_kd=True and not on-policy: Sequential KD (teacher generates)
        3. Otherwise: Off-Policy (use dataset responses)

        Returns:
            DataSource enum indicating which source to use.
        """
        random_num = self._get_random_num()

        if random_num < self.lmbda:
            # Mode 1: On-Policy learning, student model generates responses
            if self.use_vllm:
                return DataSource.STUDENT
            else:
                # If vLLM not enabled, fall back to dataset
                logger.warning_once('On-policy mode triggered but use_vllm=False. '
                                    'Falling back to dataset responses. Enable vLLM for on-policy generation.')
                return DataSource.DATASET
        elif self.seq_kd:
            # Mode 2: Sequential KD, teacher model generates responses
            # Note: Teacher generation is not implemented yet, use dataset
            logger.warning_once('seq_kd=True but teacher generation is not implemented in Megatron GKD yet. '
                                'Falling back to dataset responses.')
            return DataSource.DATASET
        else:
            # Mode 3: Off-Policy learning, use dataset responses
            return DataSource.DATASET

    def _init_resample_data_iterator(self, train_dataset):
        """Initialize an independent data iterator for resampling.

        Uses a different seed (args.seed + 1) to avoid overlapping with training samples.

        Args:
            train_dataset: The training dataset to create the resample iterator from.

        Returns:
            The resample data iterator (first element of the iterator tuple).
        """
        args = self.args
        resample_seed = getattr(args, 'seed', 42) + 1
        try:
            set_random_seed(
                resample_seed,
                args.data_parallel_random_init,
                args.te_rng_tracker,
            )
            resample_data_iterator = self._prepare_data_iterator(train_dataset, use_origin_cyclic=True)[0]
        finally:
            set_random_seed(
                args.seed,
                args.data_parallel_random_init,
                args.te_rng_tracker,
            )
        return resample_data_iterator

    def resample_encode_failed_inputs(self, inputs: List[Dict], max_resample_rounds: int = 10) -> List[Dict]:
        """Attempt to encode each input. If encoding fails, resample until we have enough valid samples.

        Args:
            inputs: List of input data samples
            max_resample_rounds: Maximum number of resample rounds

        Returns:
            List of successfully encoded input samples with the same length as inputs
        """
        template = self.template
        required_count = len(inputs)
        valid_samples = []
        pending_samples = list(inputs)

        for _ in range(max_resample_rounds + 1):
            still_needed = required_count - len(valid_samples)
            if still_needed <= 0:
                break

            while len(pending_samples) < still_needed:
                pending_samples.extend(next(self.resample_data_iterator))

            while pending_samples and len(valid_samples) < required_count:
                data = pending_samples.pop(0)
                try:
                    template.encode(data)
                    valid_samples.append(data)
                except Exception as e:
                    logger.info(f'Encoding failed for one sample; will resample. {e}')

        if len(valid_samples) < required_count:
            raise RuntimeError(
                f'Failed to collect {required_count} valid samples after {max_resample_rounds} resample rounds. '
                f'Only collected {len(valid_samples)} valid samples. '
                'Consider increasing `max_length` or adjusting the `truncation_strategy`.')

        return valid_samples[:required_count]

    def _compute_teacher_logits(self, encoded_batches: List[Dict], vp_stage: Optional[int] = None) -> None:
        if self.use_teacher_api:
            self._compute_teacher_logits_from_api(encoded_batches)
        else:
            self._compute_teacher_logits_local(encoded_batches, vp_stage)

    def _validate_teacher_student_union_protocol(self) -> None:
        """Fail collectively before rollout when an HF teacher lacks union support."""
        if self.gkd_support_mode != 'teacher_student_union' or self._union_protocol_checked:
            return
        import requests

        rollout_group = self._get_rollout_group()
        rollout_rank = torch.distributed.get_rank(group=rollout_group)
        rollout_src = torch.distributed.get_global_rank(rollout_group, 0)
        protocol_ok = torch.ones(1, dtype=torch.int32, device=self.device)
        if rollout_rank == 0:
            urls = (
                sorted(set(self.teacher_model_servers.values()))
                if self.teacher_model_servers else [self.teacher_model_server]
            )
            student_config = getattr(self.template, 'config', None)
            student_text_config = getattr(student_config, 'text_config', None)
            expected_vocab_size = (
                getattr(student_config, 'vocab_size', None)
                or getattr(student_text_config, 'vocab_size', None)
            )
            expected_model_types = {
                model_type
                for model_type in (
                    getattr(student_config, 'model_type', None),
                    getattr(student_text_config, 'model_type', None),
                )
                if model_type is not None
            }
            try:
                for base_url in urls:
                    response = requests.get(f'{base_url.rstrip("/")}/health', timeout=15.0)
                    response.raise_for_status()
                    health = response.json()
                    features = set(health.get('protocol_features', []))
                    if 'position_probe_token_ids_v1' not in features:
                        raise RuntimeError(
                            f'{base_url} does not advertise position_probe_token_ids_v1. '
                            'Restart the teacher with the updated hf_teacher_server.py.')
                    teacher_vocab_size = health.get('vocab_size')
                    if (expected_vocab_size is not None and teacher_vocab_size is not None
                            and int(expected_vocab_size) != int(teacher_vocab_size)):
                        raise RuntimeError(
                            f'Vocabulary mismatch for {base_url}: student={expected_vocab_size}, '
                            f'teacher={teacher_vocab_size}. Exact union requires a shared vocabulary.')
                    teacher_model_type = health.get('model_type')
                    if (expected_model_types and teacher_model_type is not None
                            and teacher_model_type not in expected_model_types):
                        raise RuntimeError(
                            f'Model-family mismatch for {base_url}: student={sorted(expected_model_types)}, '
                            f'teacher={teacher_model_type}. Exact union requires shared token semantics.')
            except Exception as error:
                protocol_ok.zero_()
                logger.error(f'Teacher/student union protocol preflight failed: {error}')
        torch.distributed.broadcast(protocol_ok, src=rollout_src, group=rollout_group)
        if not bool(protocol_ok.item()):
            raise RuntimeError(
                'Teacher/student union protocol preflight failed. See the rank-0 error above; '
                'no training step was started.')
        self._union_protocol_checked = True

    def _validate_identity_rerouted_protocol(self) -> None:
        """Fail collectively before rollout when the response teacher lacks placebo IDs."""
        enabled = getattr(
            self, 'gkd_response_all_position_identity_rerouted_gradient', False)
        if not enabled or getattr(self, '_identity_rerouted_protocol_checked', False):
            return
        import requests

        rollout_group = self._get_rollout_group()
        rollout_rank = torch.distributed.get_rank(group=rollout_group)
        rollout_src = torch.distributed.get_global_rank(rollout_group, 0)
        protocol_ok = torch.ones(1, dtype=torch.int32, device=self.device)
        if rollout_rank == 0:
            try:
                response_url = self.teacher_model_servers.get('response')
                if response_url is None:
                    raise RuntimeError(
                        'teacher_model_servers has no response route for identity rerouting.')
                response = requests.get(
                    f'{response_url.rstrip("/")}/health', timeout=15.0)
                response.raise_for_status()
                features = set(response.json().get('protocol_features', []))
                required = {'probe_token_ids', 'probability_matched_placebo_v1'}
                missing = sorted(required - features)
                if missing:
                    raise RuntimeError(
                        f'{response_url} does not advertise {missing}. Restart the response '
                        'teacher with the updated hf_teacher_server.py.')
            except Exception as error:
                protocol_ok.zero_()
                logger.error(f'Identity-rerouted protocol preflight failed: {error}')
        torch.distributed.broadcast(protocol_ok, src=rollout_src, group=rollout_group)
        if not bool(protocol_ok.item()):
            raise RuntimeError(
                'Identity-rerouted protocol preflight failed. See the rank-0 error above; '
                'no training step was started.')
        self._identity_rerouted_protocol_checked = True

    @contextmanager
    def _preserve_union_prepass_rng_state(self):
        """Make the no-grad selection prepass invisible to the training RNG stream."""
        cpu_rng_state = torch.get_rng_state()
        cuda_rng_state = torch.cuda.get_rng_state(self.device)
        rng_tracker = tensor_parallel.get_cuda_rng_tracker()
        tracker_states = {
            name: state.clone() for name, state in rng_tracker.get_states().items()
        }
        try:
            yield
        finally:
            torch.set_rng_state(cpu_rng_state)
            torch.cuda.set_rng_state(cuda_rng_state, self.device)
            rng_tracker.set_states(tracker_states)

    def _compute_student_topk_for_teacher_union(self, encoded_batches: List[Dict]) -> None:
        """Run a detached student prepass and retain global-vocabulary top-k ids."""
        if self.gkd_support_mode != 'teacher_student_union':
            return
        if any(batch.get('opsd_teacher_batch') is not None for batch in encoded_batches):
            raise RuntimeError(
                'teacher_student_union does not currently support OPSD teacher_prompt replacement; '
                'the student and teacher response positions differ in that mode.')

        student_model = self.unwrapped_models[0]
        metadata_keys = {
            'data_source',
            'opsd_teacher_batch',
            'teacher_output',
            '_teacher_tags',
            '_gkd_input_ids_list',
            '_gkd_labels_list',
            '_gkd_sample_lengths',
            '_gkd_student_topk_indices',
        }
        with torch.no_grad(), self._preserve_union_prepass_rng_state():
            for encoded_batch in encoded_batches:
                student_batch = {
                    key: value.clone() if isinstance(value, torch.Tensor) else value
                    for key, value in encoded_batch.items()
                    if key not in metadata_keys
                }
                student_data = self._prepare_batch(student_batch)
                student_data.pop('loss_scale', None)
                student_data.pop('labels', None)
                student_logits = forward_step_helper(student_model, student_data)
                if student_logits is None:
                    raise RuntimeError(
                        'teacher_student_union requires student logits on every rank; '
                        'pipeline_model_parallel_size must be 1.')
                _, student_topk_indices = self._vocab_parallel_topk(
                    student_logits.detach(), k=self.gkd_student_logits_topk)
                encoded_batch['_gkd_student_topk_indices'] = student_topk_indices.detach()
                del student_logits

    @staticmethod
    def _build_position_probe_token_ids_batch(
        student_topk_indices: torch.Tensor,
        input_ids_list: List[List[int]],
        labels,
        sample_lengths: Optional[List[int]] = None,
    ) -> List[List[List[int]]]:
        """Align packed or padded student support ids with HF teacher output positions."""
        if student_topk_indices.dim() != 3:
            raise RuntimeError(
                'Student top-k indices must have shape [batch, seq_len, k], got '
                f'{tuple(student_topk_indices.shape)}.')
        if labels is None:
            raise RuntimeError('Teacher/student union position alignment requires labels.')
        indices = student_topk_indices.detach().cpu()
        labels_list = labels if isinstance(labels, list) else [labels[i] for i in range(labels.shape[0])]
        if len(labels_list) != len(input_ids_list):
            raise RuntimeError(
                f'Label/input sample count mismatch: labels={len(labels_list)}, '
                f'input_ids={len(input_ids_list)}.')

        def _response_count(sample_labels) -> int:
            if sample_labels is None:
                raise RuntimeError('Teacher/student union requires labels for every sample.')
            if isinstance(sample_labels, torch.Tensor):
                return int((sample_labels != -100).sum().item())
            return sum(1 for token_id in sample_labels if token_id != -100)

        packed = (
            sample_lengths is not None
            and indices.shape[0] == 1
            and len(input_ids_list) > 1
        )
        position_probe_batch = []
        offset = 0
        for sample_idx, input_ids in enumerate(input_ids_list):
            seq_len = len(input_ids)
            n_response = _response_count(labels_list[sample_idx])
            out_len = n_response if n_response > 0 else seq_len - 1
            start = max(seq_len - 1 - out_len, 0) if n_response > 0 else 0
            if packed:
                sample_len = int(sample_lengths[sample_idx])
                if sample_len != seq_len:
                    raise RuntimeError(
                        f'Packed sample length mismatch at sample {sample_idx}: '
                        f'metadata={sample_len}, input_ids={seq_len}.')
                selected = indices[0, offset + start:offset + start + out_len]
                offset += sample_len
            else:
                selected = indices[sample_idx, start:start + out_len]
            if selected.shape[0] != out_len:
                raise RuntimeError(
                    f'Could not align student top-k positions for sample {sample_idx}: '
                    f'expected {out_len}, got {selected.shape[0]}.')
            position_probe_batch.append(selected.tolist())
        return position_probe_batch

    def _compute_teacher_logits_local(self, encoded_batches: List[Dict], vp_stage: Optional[int] = None) -> None:
        topk = self.gkd_logits_topk

        if self._is_self_distillation:
            teacher_model = self.unwrapped_models[0]
            adapter_contexts = []
            if self._teacher_use_disable_adapter:
                adapter_contexts = [m.disable_adapter() for m in self.peft_models]
            outer_context = ContextManagers(adapter_contexts)
        else:
            teacher_model = self.teacher_models[vp_stage or 0]
            outer_context = self.load_teacher_model_context()

        with torch.no_grad(), outer_context:
            for encoded_batch in encoded_batches:
                opsd_batch = encoded_batch.get('opsd_teacher_batch')
                source = opsd_batch if opsd_batch is not None else encoded_batch
                teacher_batch = {
                    k: v.clone() if isinstance(v, torch.Tensor) else v
                    for k, v in source.items() if k not in ('data_source', 'opsd_teacher_batch', 'teacher_output')
                }
                teacher_data = self._prepare_batch(teacher_batch)
                teacher_data.pop('loss_scale', None)
                opsd_teacher_labels = teacher_data.pop('labels', None)
                if opsd_batch is None:
                    opsd_teacher_labels = None
                teacher_logits = forward_step_helper(teacher_model, teacher_data)
                if teacher_logits is not None:
                    teacher_logits = teacher_logits.detach()

                if topk is not None and teacher_logits is not None:
                    topk_logits, topk_indices = self._vocab_parallel_topk(teacher_logits, k=topk)
                    teacher_out = TeacherOutput(topk_logprobs=topk_logits, topk_indices=topk_indices)
                else:
                    teacher_out = TeacherOutput(full_logits=teacher_logits)

                teacher_out.opsd_teacher_labels = opsd_teacher_labels
                encoded_batch['teacher_output'] = teacher_out

    def _get_effective_max_workers(self) -> int:
        """Get the effective max_workers value, handling 'auto' mode."""
        if self.teacher_api_max_workers != 'auto':
            return int(self.teacher_api_max_workers)

        # Auto mode: periodically re-read nginx config
        if (self._step - self._auto_workers_last_check_step) >= self._auto_workers_check_interval:
            self._auto_workers_last_check_step = self._step
            try:
                count = self._count_nginx_upstream_servers(self.teacher_api_nginx_conf)
                if count != self._auto_workers_current:
                    logger.info(f'Auto-detected {count} teacher upstream servers from {self.teacher_api_nginx_conf}')
                    self._auto_workers_current = count
            except Exception as e:
                logger.warning(f'Failed to read nginx config for auto workers: {e}')

        return self._auto_workers_current

    @staticmethod
    def _count_nginx_upstream_servers(conf_path: str) -> int:
        """Count total number of 'server' lines in all upstream blocks of an nginx config."""
        with open(conf_path, 'r') as f:
            content = f.read()
        upstream_blocks = re.findall(r'upstream\s+\w+\s*\{([^}]+)\}', content)
        count = 0
        for block in upstream_blocks:
            count += len(re.findall(r'^\s*server\s+', block, re.MULTILINE))
        return max(count, 1)

    def _get_teacher_model_name(self, base_url: str) -> str:
        """Get the model name from a teacher server, with per-URL caching."""
        if base_url in self._teacher_model_name_cache:
            return self._teacher_model_name_cache[base_url]

        from swift.rlhf_trainers.gkd_trainer import _build_teacher_session, _teacher_session
        import swift.rlhf_trainers.gkd_trainer as gkd_module
        if gkd_module._teacher_session is None:
            gkd_module._teacher_session = _build_teacher_session()
        session = gkd_module._teacher_session

        try:
            resp = session.get(f'{base_url.rstrip("/")}/v1/models', timeout=10)
            model_name = resp.json()['data'][0]['id'] if resp.ok else 'default'
        except Exception:
            model_name = 'default'

        self._teacher_model_name_cache[base_url] = model_name
        return model_name

    def _fetch_teacher_logprobs_with_routing(
        self,
        input_ids_list: List[List[int]],
        teacher_tags: Optional[List[str]],
        topk: int,
        max_workers: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fetch teacher logprobs with multi-teacher routing and fault tolerance.

        Args:
            input_ids_list: List of token ID sequences (one per sample).
            teacher_tags: Per-sample teacher_tag for routing. None if single-teacher mode.
            topk: Number of top logprobs to fetch.
            max_workers: Max concurrent HTTP workers.

        Returns:
            (logprobs, indices, success_mask) tensors.
            logprobs/indices: [batch, max_seq_len-1, topk]
            success_mask: [batch] bool tensor
        """
        from concurrent.futures import ThreadPoolExecutor
        import swift.rlhf_trainers.gkd_trainer as gkd_module
        if gkd_module._teacher_session is None:
            from swift.rlhf_trainers.gkd_trainer import _build_teacher_session
            gkd_module._teacher_session = _build_teacher_session()
        session = gkd_module._teacher_session

        batch_size = len(input_ids_list)
        teacher_tags = self._truncate_batch_meta(teacher_tags, batch_size, 'teacher_tags')
        max_seq_len = max(len(ids) for ids in input_ids_list)
        out_len = max_seq_len - 1
        logprobs_out = torch.full((batch_size, out_len, topk), float('-inf'), dtype=torch.float32)
        indices_out = torch.zeros((batch_size, out_len, topk), dtype=torch.long)
        success_mask = torch.ones(batch_size, dtype=torch.bool)

        # Determine URL for each sample
        if self.teacher_model_servers and teacher_tags:
            urls = []
            for i, tag in enumerate(teacher_tags):
                if tag in self.teacher_model_servers:
                    urls.append(self.teacher_model_servers[tag])
                elif len(self.teacher_model_servers) == 1:
                    urls.append(next(iter(self.teacher_model_servers.values())))
                else:
                    raise RuntimeError(
                        f'Sample {i} has teacher_tag="{tag}" which is not in teacher_model_servers keys: '
                        f'{list(self.teacher_model_servers.keys())}')
        else:
            url = self.teacher_model_server
            urls = [url] * batch_size

        def _fetch_one(batch_idx):
            base_url = urls[batch_idx].rstrip('/')
            model_name = self._get_teacher_model_name(base_url)
            api_url = f'{base_url}/v1/completions'
            payload = {
                'model': model_name,
                'prompt': input_ids_list[batch_idx],
                'max_tokens': 1,
                'temperature': 0,
                'prompt_logprobs': topk,
            }
            try:
                resp = session.post(api_url, json=payload, timeout=300.0)
                resp.raise_for_status()
                prompt_logprobs_list = resp.json()['choices'][0].get('prompt_logprobs', [])
                for raw_pos in range(1, len(prompt_logprobs_list)):
                    pos_lp = prompt_logprobs_list[raw_pos]
                    if pos_lp is None:
                        continue
                    out_pos = raw_pos - 1
                    if out_pos >= out_len:
                        break
                    sorted_items = sorted(pos_lp.items(), key=lambda x: -x[1]['logprob'])[:topk]
                    for k, (tid_str, info) in enumerate(sorted_items):
                        indices_out[batch_idx, out_pos, k] = int(tid_str)
                        logprobs_out[batch_idx, out_pos, k] = info['logprob']
            except Exception as e:
                logger.warning(f'Teacher API failed for sequence {batch_idx} (tag={teacher_tags[batch_idx] if teacher_tags else None}): {e}')
                success_mask[batch_idx] = False

        effective_workers = min(max_workers, batch_size)
        if effective_workers <= 1:
            for i in range(batch_size):
                _fetch_one(i)
        else:
            with ThreadPoolExecutor(max_workers=effective_workers) as pool:
                list(pool.map(_fetch_one, range(batch_size)))

        return logprobs_out, indices_out, success_mask

    def _fetch_teacher_logprobs_hf(
        self,
        input_ids_list: List[List[int]],
        teacher_tags: Optional[List[str]],
        topk: int,
        max_workers: int,
        labels: Optional[torch.Tensor] = None,
        probe_token_ids: Optional[List[int]] = None,
        position_probe_token_ids_batch: Optional[List[List[List[int]]]] = None,
        placebo_anchor_token_id: Optional[int] = None,
        placebo_banned_token_ids: Optional[List[int]] = None,
    ) -> tuple:
        """Fetch teacher logprobs from HF teacher server (binary numpy protocol).

        Supports multi-teacher routing: sequences with different teacher_tags are
        grouped and sent to their respective HF servers.

        Args:
            input_ids_list: List of token ID sequences.
            teacher_tags: Per-sample teacher_tag for routing.
            topk: Number of top logprobs.
            max_workers: Max concurrent workers (for splitting batch across servers).
            labels: Optional labels tensor for computing logits_to_keep.

        Returns:
            The legacy seven-item tuple when position probes are absent:
            ``(logprobs, indices, success_mask, probe_logprobs,
            probe_token_ids, placebo_logprobs, placebo_token_ids)``.
            When position probes are requested, inserts
            ``position_probe_logprobs`` before the two placebo tensors.
            probe_logprobs is [batch, max_seq_len-1, n_probe] when probes are requested.
            Placebo tensors are [batch, max_seq_len-1] when requested.
        """
        import requests
        import numpy as np
        from concurrent.futures import ThreadPoolExecutor

        batch_size = len(input_ids_list)
        teacher_tags = self._truncate_batch_meta(teacher_tags, batch_size, 'teacher_tags')
        max_seq_len = max(len(ids) for ids in input_ids_list)
        out_len = max_seq_len - 1
        logprobs_out = torch.full((batch_size, out_len, topk), float('-inf'), dtype=torch.float32)
        indices_out = torch.zeros((batch_size, out_len, topk), dtype=torch.long)
        success_mask = torch.ones(batch_size, dtype=torch.bool)
        probe_token_ids = [int(tid) for tid in probe_token_ids] if probe_token_ids else None
        probe_logprobs_out = (
            torch.full((batch_size, out_len, len(probe_token_ids)), float('-inf'), dtype=torch.float32)
            if probe_token_ids else None
        )
        probe_token_ids_tensor = torch.tensor(probe_token_ids, dtype=torch.long) if probe_token_ids else None
        position_probe_width = None
        if position_probe_token_ids_batch is not None:
            if len(position_probe_token_ids_batch) != batch_size:
                raise RuntimeError(
                    'position_probe_token_ids_batch must contain one matrix per input sequence.')
            widths = {
                len(row)
                for sample in position_probe_token_ids_batch
                for row in sample
            }
            if not widths or len(widths) != 1 or 0 in widths:
                raise RuntimeError(
                    'position_probe_token_ids_batch must contain non-empty rectangular rows '
                    'with one common width.')
            position_probe_width = next(iter(widths))
        position_probe_logprobs_out = (
            torch.full(
                (batch_size, out_len, position_probe_width),
                float('-inf'),
                dtype=torch.float32,
            )
            if position_probe_width is not None else None
        )
        placebo_logprobs_out = (
            torch.full((batch_size, out_len), float('-inf'), dtype=torch.float32)
            if placebo_anchor_token_id is not None else None
        )
        placebo_token_ids_out = (
            torch.full((batch_size, out_len), -1, dtype=torch.long)
            if placebo_anchor_token_id is not None else None
        )

        # Compute logits_to_keep_list from labels (only need response region)
        logits_to_keep_list = [0] * batch_size
        if labels is not None:
            if isinstance(labels, list):
                label_iter = labels[:batch_size]
            else:
                label_iter = [labels[i] for i in range(min(batch_size, labels.shape[0]))]
            for i, sample_labels in enumerate(label_iter):
                if isinstance(sample_labels, torch.Tensor):
                    n_response = (sample_labels != -100).sum().item()
                elif sample_labels is not None:
                    n_response = sum(1 for label in sample_labels if label != -100)
                else:
                    n_response = 0
                if n_response > 0:
                    logits_to_keep_list[i] = n_response + 1  # +1 for off-by-one in megatron

        # Group by URL
        if self.teacher_model_servers and teacher_tags:
            url_groups = {}  # url -> list of (batch_idx)
            for i, tag in enumerate(teacher_tags):
                if tag in self.teacher_model_servers:
                    url = self.teacher_model_servers[tag]
                elif len(self.teacher_model_servers) == 1:
                    url = next(iter(self.teacher_model_servers.values()))
                else:
                    raise RuntimeError(
                        f'Sample {i} has teacher_tag="{tag}" not in teacher_model_servers: '
                        f'{list(self.teacher_model_servers.keys())}')
                url_groups.setdefault(url, []).append(i)
        else:
            url_groups = {self.teacher_model_server: list(range(batch_size))}

        def _copy_hf_logprobs(data, local_idx: int, global_idx: int) -> None:
            lp = data[f'logprobs_{local_idx}']  # [out_len_i, topk]
            ids = data[f'indices_{local_idx}']  # [out_len_i, topk]
            probe_key = f'probe_logprobs_{local_idx}'
            probe_lp = data[probe_key] if probe_key in data.files else None
            position_probe_key = f'position_probe_logprobs_{local_idx}'
            position_probe_lp = (
                data[position_probe_key] if position_probe_key in data.files else None
            )
            placebo_lp_key = f'placebo_logprobs_{local_idx}'
            placebo_ids_key = f'placebo_token_ids_{local_idx}'
            placebo_lp = data[placebo_lp_key] if placebo_lp_key in data.files else None
            placebo_ids = data[placebo_ids_key] if placebo_ids_key in data.files else None
            actual_out_len = lp.shape[0]

            sample_requires_placebo = (
                placebo_logprobs_out is not None
                and (teacher_tags is None or teacher_tags[global_idx] == 'response')
            )
            if sample_requires_placebo and (placebo_lp is None or placebo_ids is None):
                raise RuntimeError(
                    'HF teacher server did not return probability-matched placebo arrays. '
                    'Restart the response teacher with the updated hf_teacher_server.py.')
            if position_probe_logprobs_out is not None:
                if position_probe_lp is None:
                    raise RuntimeError(
                        'HF teacher server did not return position_probe_logprobs. '
                        'Restart it with a server advertising position_probe_token_ids_v1.')
                if position_probe_lp.shape != (actual_out_len, position_probe_width):
                    raise RuntimeError(
                        'HF teacher server returned malformed position probes: '
                        f'expected {(actual_out_len, position_probe_width)}, '
                        f'got {position_probe_lp.shape}.')

            keep = logits_to_keep_list[global_idx]
            if keep > 0 and actual_out_len < out_len:
                seq_len = len(input_ids_list[global_idx])
                start = max(seq_len - 1 - actual_out_len, 0)
                copy_len = min(actual_out_len, out_len - start)
                logprobs_out[global_idx, start:start + copy_len, :] = torch.from_numpy(lp[:copy_len])
                indices_out[global_idx, start:start + copy_len, :] = torch.from_numpy(ids[:copy_len])
                if probe_logprobs_out is not None and probe_lp is not None and probe_lp.shape[-1] == len(probe_token_ids):
                    probe_logprobs_out[global_idx, start:start + copy_len, :] = torch.from_numpy(probe_lp[:copy_len])
                if position_probe_logprobs_out is not None:
                    position_probe_logprobs_out[global_idx, start:start + copy_len, :] = torch.from_numpy(
                        position_probe_lp[:copy_len])
                if placebo_logprobs_out is not None and placebo_lp is not None and placebo_ids is not None:
                    placebo_logprobs_out[global_idx, start:start + copy_len] = torch.from_numpy(placebo_lp[:copy_len])
                    placebo_token_ids_out[global_idx, start:start + copy_len] = torch.from_numpy(placebo_ids[:copy_len])
            else:
                actual_out_len = min(actual_out_len, out_len)
                logprobs_out[global_idx, :actual_out_len, :] = torch.from_numpy(lp[:actual_out_len])
                indices_out[global_idx, :actual_out_len, :] = torch.from_numpy(ids[:actual_out_len])
                if probe_logprobs_out is not None and probe_lp is not None and probe_lp.shape[-1] == len(probe_token_ids):
                    probe_logprobs_out[global_idx, :actual_out_len, :] = torch.from_numpy(probe_lp[:actual_out_len])
                if position_probe_logprobs_out is not None:
                    position_probe_logprobs_out[global_idx, :actual_out_len, :] = torch.from_numpy(
                        position_probe_lp[:actual_out_len])
                if placebo_logprobs_out is not None and placebo_lp is not None and placebo_ids is not None:
                    placebo_logprobs_out[global_idx, :actual_out_len] = torch.from_numpy(placebo_lp[:actual_out_len])
                    placebo_token_ids_out[global_idx, :actual_out_len] = torch.from_numpy(placebo_ids[:actual_out_len])

        def _fetch_url_group(base_url, group_indices):
            base_url = base_url.rstrip('/')
            api_url = f'{base_url}/v1/logprobs/batch'
            n_groups = min(max_workers, len(group_indices)) if max_workers >= 2 else 1
            group_size = (len(group_indices) + n_groups - 1) // n_groups
            chunks = [
                group_indices[start:start + group_size]
                for start in range(0, len(group_indices), group_size)
            ]

            def _fetch_chunk(chunk_indices):
                group_ids = [input_ids_list[i] for i in chunk_indices]
                group_ltk = [logits_to_keep_list[i] for i in chunk_indices]

                payload = {
                    'input_ids_batch': group_ids,
                    'topk': topk,
                    'logits_to_keep_list': group_ltk,
                }
                if probe_token_ids:
                    payload['probe_token_ids'] = probe_token_ids
                if position_probe_token_ids_batch is not None:
                    payload['position_probe_token_ids_batch'] = [
                        position_probe_token_ids_batch[i] for i in chunk_indices
                    ]
                chunk_has_response = (
                    teacher_tags is None
                    or any(teacher_tags[index] == 'response' for index in chunk_indices)
                )
                if placebo_anchor_token_id is not None and chunk_has_response:
                    payload['placebo_anchor_token_id'] = int(placebo_anchor_token_id)
                    payload['placebo_banned_token_ids'] = [
                        int(token_id) for token_id in (placebo_banned_token_ids or [])
                    ]

                try:
                    resp = requests.post(api_url, json=payload, timeout=300.0)
                    resp.raise_for_status()
                    data = np.load(io.BytesIO(resp.content), allow_pickle=False)

                    group_success = data['success']
                    for local_idx, global_idx in enumerate(chunk_indices):
                        if not group_success[local_idx]:
                            success_mask[global_idx] = False
                            continue
                        _copy_hf_logprobs(data, local_idx, global_idx)

                except Exception as e:
                    logger.warning(f'HF teacher server {base_url} failed for group of {len(chunk_indices)} seqs: {e}')
                    for idx in chunk_indices:
                        success_mask[idx] = False

            if n_groups >= 2:
                with ThreadPoolExecutor(max_workers=n_groups) as pool:
                    list(pool.map(_fetch_chunk, chunks))
            else:
                for chunk in chunks:
                    _fetch_chunk(chunk)

        if len(url_groups) >= 2:
            with ThreadPoolExecutor(max_workers=len(url_groups)) as pool:
                futures = [
                    pool.submit(_fetch_url_group, base_url, group_indices)
                    for base_url, group_indices in url_groups.items()
                ]
                for future in futures:
                    future.result()
        else:
            for base_url, group_indices in url_groups.items():
                _fetch_url_group(base_url, group_indices)

        common_outputs = (
            logprobs_out,
            indices_out,
            success_mask,
            probe_logprobs_out,
            probe_token_ids_tensor,
        )
        if position_probe_logprobs_out is None:
            return common_outputs + (placebo_logprobs_out, placebo_token_ids_out)
        return common_outputs + (
            position_probe_logprobs_out,
            placebo_logprobs_out,
            placebo_token_ids_out,
        )

    def _compute_teacher_logits_from_api(self, encoded_batches: List[Dict]) -> None:
        topk = self.gkd_logits_topk
        max_workers = self._get_effective_max_workers()

        rollout_group = self._get_rollout_group()
        rollout_rank = torch.distributed.get_rank(group=rollout_group)
        rollout_src = torch.distributed.get_global_rank(rollout_group, 0)

        for encoded_batch in encoded_batches:
            opsd_batch = encoded_batch.get('opsd_teacher_batch')
            source = opsd_batch if opsd_batch is not None else encoded_batch
            input_ids = source['input_ids']
            device = input_ids.device
            bs, seq_len = input_ids.shape

            teacher_tags = encoded_batch.get('_teacher_tags', None)
            packed_input_ids_list = encoded_batch.get('_gkd_input_ids_list', None)
            packed_labels_list = encoded_batch.get('_gkd_labels_list', None)
            packed_sample_lengths = encoded_batch.get('_gkd_sample_lengths', None)
            is_padding_free_batch = (
                packed_input_ids_list is not None
                and packed_sample_lengths is not None
                and bs == 1
                and len(packed_input_ids_list) > 1
            )
            student_topk_indices = encoded_batch.get('_gkd_student_topk_indices')

            if rollout_rank == 0:
                input_ids_list = packed_input_ids_list if is_padding_free_batch else input_ids.tolist()
                labels_for_hf = (
                    packed_labels_list if is_padding_free_batch else encoded_batch.get('labels')
                ) if self.teacher_api_type == 'hf' else None
                if self.gkd_support_mode == 'teacher_student_union':
                    if student_topk_indices is None or labels_for_hf is None:
                        raise RuntimeError(
                            'teacher_student_union requires student prepass indices and labels.')
                    position_probe_token_ids_batch = self._build_position_probe_token_ids_batch(
                        student_topk_indices,
                        input_ids_list,
                        labels_for_hf,
                        packed_sample_lengths if is_padding_free_batch else None,
                    )
                else:
                    position_probe_token_ids_batch = None
                tool_id, _ = self._get_decision_token_ids()
                probe_token_ids = [tool_id] if self.teacher_api_type == 'hf' and tool_id is not None else None
                placebo_enabled = self._uses_probability_matched_candidate_protocol()
                placebo_anchor_token_id = tool_id if placebo_enabled else None
                if placebo_enabled:
                    if getattr(
                        self, 'gkd_response_all_position_identity_rerouted_gradient', False
                    ):
                        placebo_banned_token_ids = (
                            self._get_identity_rerouted_banned_token_ids())
                    else:
                        placebo_banned_token_ids = (
                            self._get_probability_matched_placebo_banned_token_ids())
                else:
                    placebo_banned_token_ids = None

                # Retry loop for fault tolerance
                for attempt in range(self.teacher_api_max_step_retries + 1):
                    if self.teacher_api_type == 'hf':
                        hf_outputs = self._fetch_teacher_logprobs_hf(
                            input_ids_list,
                            teacher_tags,
                            topk,
                            max_workers,
                            labels=labels_for_hf,
                            probe_token_ids=probe_token_ids,
                            position_probe_token_ids_batch=position_probe_token_ids_batch,
                            placebo_anchor_token_id=placebo_anchor_token_id,
                            placebo_banned_token_ids=placebo_banned_token_ids,
                        )
                        if position_probe_token_ids_batch is None:
                            (
                                teacher_logprobs,
                                teacher_indices,
                                success_mask,
                                probe_logprobs,
                                probe_token_ids_tensor,
                                placebo_logprobs,
                                placebo_token_ids,
                            ) = hf_outputs
                            position_probe_logprobs = None
                        else:
                            (
                                teacher_logprobs,
                                teacher_indices,
                                success_mask,
                                probe_logprobs,
                                probe_token_ids_tensor,
                                position_probe_logprobs,
                                placebo_logprobs,
                                placebo_token_ids,
                            ) = hf_outputs
                    else:
                        teacher_logprobs, teacher_indices, success_mask = self._fetch_teacher_logprobs_with_routing(
                            input_ids_list, teacher_tags, topk, max_workers)
                        probe_logprobs = None
                        probe_token_ids_tensor = None
                        position_probe_logprobs = None
                        placebo_logprobs = None
                        placebo_token_ids = None

                    success_ratio = success_mask.float().mean().item()
                    if success_ratio >= self.teacher_api_min_success_ratio:
                        break
                    if attempt < self.teacher_api_max_step_retries:
                        logger.warning(
                            f'Teacher API success ratio {success_ratio:.1%} < {self.teacher_api_min_success_ratio:.1%}, '
                            f'retrying (attempt {attempt + 1}/{self.teacher_api_max_step_retries})...')
                        time.sleep(5)
                    else:
                        raise RuntimeError(
                            f'Teacher API success ratio {success_ratio:.1%} < {self.teacher_api_min_success_ratio:.1%} '
                            f'after {self.teacher_api_max_step_retries} retries. '
                            f'Failed {(~success_mask).sum().item()}/{bs} sequences.')

                # Pad to match input_ids seq_len.
                teacher_logprobs = F.pad(teacher_logprobs, (0, 0, 0, 1), value=float('-inf'))
                teacher_indices = F.pad(teacher_indices, (0, 0, 0, 1), value=0)
                if probe_logprobs is not None:
                    probe_logprobs = F.pad(probe_logprobs, (0, 0, 0, 1), value=float('-inf'))
                if position_probe_logprobs is not None:
                    position_probe_logprobs = F.pad(
                        position_probe_logprobs, (0, 0, 0, 1), value=float('-inf'))
                if placebo_logprobs is not None:
                    placebo_logprobs = F.pad(placebo_logprobs, (0, 1), value=float('-inf'))
                if placebo_token_ids is not None:
                    placebo_token_ids = F.pad(placebo_token_ids, (0, 1), value=-1)
                if is_padding_free_batch:
                    packed_logprobs = torch.full((1, seq_len, topk), float('-inf'), dtype=torch.float32)
                    packed_indices = torch.zeros((1, seq_len, topk), dtype=torch.long)
                    packed_probe_logprobs = (
                        torch.full((1, seq_len, probe_logprobs.shape[-1]), float('-inf'), dtype=torch.float32)
                        if probe_logprobs is not None else None
                    )
                    packed_position_probe_logprobs = (
                        torch.full(
                            (1, seq_len, position_probe_logprobs.shape[-1]),
                            float('-inf'),
                            dtype=torch.float32,
                        )
                        if position_probe_logprobs is not None else None
                    )
                    packed_placebo_logprobs = (
                        torch.full((1, seq_len), float('-inf'), dtype=torch.float32)
                        if placebo_logprobs is not None else None
                    )
                    packed_placebo_token_ids = (
                        torch.full((1, seq_len), -1, dtype=torch.long)
                        if placebo_token_ids is not None else None
                    )
                    offset = 0
                    for sample_idx, sample_len in enumerate(packed_sample_lengths):
                        copy_len = min(sample_len, seq_len - offset, teacher_logprobs.shape[1])
                        if copy_len <= 0:
                            break
                        packed_logprobs[0, offset:offset + copy_len, :] = teacher_logprobs[sample_idx, :copy_len, :]
                        packed_indices[0, offset:offset + copy_len, :] = teacher_indices[sample_idx, :copy_len, :]
                        if packed_probe_logprobs is not None:
                            packed_probe_logprobs[0, offset:offset + copy_len, :] = probe_logprobs[
                                sample_idx, :copy_len, :]
                        if packed_position_probe_logprobs is not None:
                            packed_position_probe_logprobs[0, offset:offset + copy_len, :] = (
                                position_probe_logprobs[sample_idx, :copy_len, :]
                            )
                        if packed_placebo_logprobs is not None:
                            packed_placebo_logprobs[0, offset:offset + copy_len] = placebo_logprobs[
                                sample_idx, :copy_len]
                        if packed_placebo_token_ids is not None:
                            packed_placebo_token_ids[0, offset:offset + copy_len] = placebo_token_ids[
                                sample_idx, :copy_len]
                        if not success_mask[sample_idx]:
                            labels = encoded_batch.get('labels')
                            if labels is not None:
                                labels[0, offset:offset + copy_len] = -100
                        offset += sample_len
                    teacher_logprobs = packed_logprobs
                    teacher_indices = packed_indices
                    probe_logprobs = packed_probe_logprobs
                    position_probe_logprobs = packed_position_probe_logprobs
                    placebo_logprobs = packed_placebo_logprobs
                    placebo_token_ids = packed_placebo_token_ids
                    success_mask = torch.ones(1, dtype=torch.bool)
                teacher_logprobs = teacher_logprobs.to(device)
                teacher_indices = teacher_indices.to(device)
                probe_logprobs = probe_logprobs.to(device) if probe_logprobs is not None else None
                position_probe_logprobs = (
                    position_probe_logprobs.to(device)
                    if position_probe_logprobs is not None else None
                )
                placebo_logprobs = placebo_logprobs.to(device) if placebo_logprobs is not None else None
                placebo_token_ids = placebo_token_ids.to(device) if placebo_token_ids is not None else None
                probe_token_ids_tensor = (
                    probe_token_ids_tensor.to(device) if probe_token_ids_tensor is not None else None
                )
                success_mask = success_mask.to(device)
            else:
                teacher_logprobs = torch.empty(bs, seq_len, topk, dtype=torch.float32, device=device)
                teacher_indices = torch.empty(bs, seq_len, topk, dtype=torch.long, device=device)
                tool_id, _ = self._get_decision_token_ids()
                if self.teacher_api_type == 'hf' and tool_id is not None:
                    probe_logprobs = torch.empty(bs, seq_len, 1, dtype=torch.float32, device=device)
                    probe_token_ids_tensor = torch.tensor([tool_id], dtype=torch.long, device=device)
                else:
                    probe_logprobs = None
                    probe_token_ids_tensor = None
                if self.gkd_support_mode == 'teacher_student_union':
                    position_probe_logprobs = torch.empty(
                        bs,
                        seq_len,
                        self.gkd_student_logits_topk,
                        dtype=torch.float32,
                        device=device,
                    )
                else:
                    position_probe_logprobs = None
                if self._uses_probability_matched_candidate_protocol():
                    placebo_logprobs = torch.empty(bs, seq_len, dtype=torch.float32, device=device)
                    placebo_token_ids = torch.empty(bs, seq_len, dtype=torch.long, device=device)
                else:
                    placebo_logprobs = None
                    placebo_token_ids = None
                success_mask = torch.ones(bs, dtype=torch.bool, device=device)

            torch.distributed.broadcast(teacher_logprobs, src=rollout_src, group=rollout_group)
            torch.distributed.broadcast(teacher_indices, src=rollout_src, group=rollout_group)
            if probe_logprobs is not None:
                torch.distributed.broadcast(probe_logprobs, src=rollout_src, group=rollout_group)
            if probe_token_ids_tensor is not None:
                torch.distributed.broadcast(probe_token_ids_tensor, src=rollout_src, group=rollout_group)
            if position_probe_logprobs is not None:
                torch.distributed.broadcast(position_probe_logprobs, src=rollout_src, group=rollout_group)
            if placebo_logprobs is not None:
                torch.distributed.broadcast(placebo_logprobs, src=rollout_src, group=rollout_group)
            if placebo_token_ids is not None:
                torch.distributed.broadcast(placebo_token_ids, src=rollout_src, group=rollout_group)
            torch.distributed.broadcast(success_mask, src=rollout_src, group=rollout_group)

            # Mask labels for failed sequences so they don't contribute to loss
            if not success_mask.all():
                labels = encoded_batch.get('labels')
                if labels is not None:
                    for i in range(bs):
                        if not success_mask[i]:
                            labels[i, :] = -100

            opsd_teacher_labels = opsd_batch.get('labels') if opsd_batch is not None else None
            if opsd_teacher_labels is not None:
                opsd_teacher_labels = torch.roll(opsd_teacher_labels, shifts=-1, dims=-1)
            encoded_batch['teacher_output'] = TeacherOutput(
                topk_logprobs=teacher_logprobs,
                topk_indices=teacher_indices,
                probe_logprobs=probe_logprobs,
                probe_token_ids=probe_token_ids_tensor,
                student_topk_indices=student_topk_indices,
                teacher_logprobs_on_student_topk=position_probe_logprobs,
                placebo_logprobs=placebo_logprobs,
                placebo_token_ids=placebo_token_ids,
                opsd_teacher_labels=opsd_teacher_labels,
            )

    def _replace_data_iterator(self, data_iterator):
        from swift.rlhf_trainers.utils import step_profiling_context

        num_microbatches = self.args.num_microbatches

        with step_profiling_context(self, 'determine_data_source'):
            data_source = self._determine_data_source()

        self._validate_teacher_student_union_protocol()
        self._validate_identity_rerouted_protocol()

        with step_profiling_context(self, 'data_collect'):
            global_batch = []
            for _ in range(num_microbatches):
                raw_batch = next(data_iterator)
                if self.truncation_strategy == 'delete' and self.resample_data_iterator is not None:
                    raw_batch = self.resample_encode_failed_inputs(raw_batch)
                global_batch.extend(raw_batch)

        with step_profiling_context(self, 'student_generate'):
            if data_source == DataSource.STUDENT:
                local_batch = self._get_local_rollout_batch(global_batch)
                local_batch = self._generate_completions(local_batch)
                global_batch = self._gather_rollout_results(local_batch)
            elif data_source == DataSource.TEACHER:
                logger.warning_once(
                    'Teacher mode triggered but teacher generation is not implemented in Megatron GKD yet. '
                    'Falling back to dataset responses.')

        # Build OPSD teacher data if teacher_prompt is present
        teacher_global_batch = self._build_opsd_teacher_data(global_batch)

        # Extract teacher_tags from raw data before encoding
        global_teacher_tags = None
        if self.teacher_model_servers or self.teacher_loss_weights or self.gkd_uncertainty_weighting:
            global_teacher_tags = [data.get('teacher_tag') for data in global_batch]
            if self.teacher_model_servers and len(self.teacher_model_servers) > 1:
                missing = [i for i, t in enumerate(global_teacher_tags) if not t]
                if missing:
                    raise RuntimeError(
                        f'teacher_model_servers has multiple entries but {len(missing)} samples are missing teacher_tag. '
                        f'First missing indices: {missing[:5]}')

        with step_profiling_context(self, 'encode_batch'):
            encoded_batches = []
            micro_batch_size = len(global_batch) // num_microbatches
            for i in range(num_microbatches):
                start_idx = i * micro_batch_size
                end_idx = start_idx + micro_batch_size
                raw_batch = global_batch[start_idx:end_idx]
                encoded_batch = self._encode_batch(raw_batch)
                encoded_bs = len(encoded_batch.get('_gkd_input_ids_list') or encoded_batch['input_ids'])
                encoded_batch['data_source'] = data_source
                if global_teacher_tags is not None:
                    encoded_batch['_teacher_tags'] = self._truncate_batch_meta(
                        global_teacher_tags[start_idx:end_idx], encoded_bs, '_teacher_tags')
                if teacher_global_batch is not None:
                    encoded_batch['opsd_teacher_batch'] = self._encode_batch(
                        teacher_global_batch[start_idx:start_idx + encoded_bs])
                encoded_batches.append(encoded_batch)

        if self.gkd_support_mode == 'teacher_student_union':
            with step_profiling_context(self, 'student_support_prepass'):
                self._compute_student_topk_for_teacher_union(encoded_batches)

        with step_profiling_context(self, 'teacher_logits'):
            self._compute_teacher_logits(encoded_batches)

        # Increment step counter (used for deterministic random and weight sync)
        self._step += 1

        return RerunDataIterator(iter(encoded_batches))

    def _align_vocab_size(
        self,
        student_logits: torch.Tensor,
        teacher_logits: Optional[torch.Tensor],
    ) -> tuple:
        """Align vocab size between student and teacher logits.

        When student and teacher have different vocab sizes, pad the smaller one
        and copy logits from the larger one for the extra tokens.

        Args:
            student_logits: Student logits [..., student_vocab_size]
            teacher_logits: Teacher logits [..., teacher_vocab_size]

        Returns:
            Tuple of aligned (student_logits, teacher_logits)
        """
        stu_vocab = student_logits.shape[-1]
        tea_vocab = teacher_logits.shape[-1]

        if stu_vocab == tea_vocab:
            return student_logits, teacher_logits

        if stu_vocab < tea_vocab:
            # Pad student logits and copy teacher's extra vocab logits
            student_logits = F.pad(student_logits, (0, tea_vocab - stu_vocab), 'constant', 0)
            student_logits[..., stu_vocab:] = teacher_logits[..., stu_vocab:]
        else:
            # Pad teacher logits and copy student's extra vocab logits
            teacher_logits = F.pad(teacher_logits, (0, stu_vocab - tea_vocab), 'constant', 0)
            teacher_logits[..., tea_vocab:] = student_logits[..., tea_vocab:]

        return student_logits, teacher_logits

    def _encode_first_token_ids(self, texts: List[str]) -> List[int]:
        tokenizer = getattr(self.template, 'tokenizer', None)
        if tokenizer is None:
            return []
        token_ids = []
        for text in texts:
            ids = tokenizer.encode(text, add_special_tokens=False)
            if ids:
                token_ids.append(int(ids[0]))
        return sorted(set(token_ids))

    def _encode_all_token_ids(self, texts: List[str]) -> List[int]:
        tokenizer = getattr(self.template, 'tokenizer', None)
        if tokenizer is None:
            return []
        token_ids = []
        for text in texts:
            token_ids.extend(int(t) for t in tokenizer.encode(text, add_special_tokens=False))
        return sorted(set(token_ids))

    def _get_decision_token_ids(self) -> Tuple[Optional[int], List[int]]:
        """Return the tool-call start token and natural-language start proxy tokens."""
        if self._decision_token_id_cache is not None:
            return self._decision_token_id_cache

        if self.gkd_tool_entry_prefix is not None:
            tool_entry_texts = [self.gkd_tool_entry_prefix]
        else:
            tool_entry_texts = ['<tool_call>', '<tool_call>\n']
        tool_ids = self._encode_first_token_ids(tool_entry_texts)
        response_starters = [
            'Sure', 'I', 'Yes', 'No', 'The', 'We', 'Let', 'Based', 'It', 'This', 'There',
            'Unfortunately', 'Sorry', 'To', 'For', 'In', 'You', 'Your', 'Please', 'Thank', 'Okay', 'Of course',
        ]
        response_ids = self._encode_first_token_ids(response_starters)
        tool_id = tool_ids[0] if tool_ids else None
        response_ids = [tid for tid in response_ids if tid != tool_id]
        self._decision_token_id_cache = (tool_id, response_ids)
        return self._decision_token_id_cache

    def _get_mode_switch_token_ids(self) -> List[int]:
        """Token ids for structural tool-call markers that flip the model into tool-call mode."""
        if self._mode_switch_token_id_cache is not None:
            return self._mode_switch_token_id_cache
        if self.gkd_tool_entry_prefix is not None:
            tool_id, _ = self._get_decision_token_ids()
            self._mode_switch_token_id_cache = [tool_id] if tool_id is not None else []
            return self._mode_switch_token_id_cache
        markers = [
            '<tool_call>', '</tool_call>', '<function=', '</function>', '<parameter=', '</parameter>',
        ]
        self._mode_switch_token_id_cache = self._encode_all_token_ids(markers)
        return self._mode_switch_token_id_cache

    def _get_probability_matched_placebo_banned_token_ids(self) -> List[int]:
        """Return special/structural ids that cannot serve as placebo coordinates."""
        cached = getattr(self, '_probability_matched_placebo_banned_token_ids_cache', None)
        if cached is not None:
            return cached
        tokenizer = getattr(self.template, 'tokenizer', None)
        banned = set(getattr(tokenizer, 'all_special_ids', []) if tokenizer is not None else [])
        banned.update(self._get_mode_switch_token_ids())
        banned.update(self._encode_all_token_ids([
            ' ', '\n', '\n\n', '\t', '<', '>', '</', '=', '/>', '<think>', '</think>',
        ]))
        tool_id, _ = self._get_decision_token_ids()
        if tool_id is not None:
            banned.add(int(tool_id))
        self._probability_matched_placebo_banned_token_ids_cache = sorted(int(token_id) for token_id in banned)
        return self._probability_matched_placebo_banned_token_ids_cache

    def _uses_probability_matched_candidate_protocol(self) -> bool:
        """Whether the HF response teacher must return a legal non-tool coordinate."""
        return bool(
            getattr(
                self, 'gkd_response_all_position_probability_matched_placebo', False)
            or getattr(
                self, 'gkd_response_all_position_identity_rerouted_gradient', False)
        )

    def _get_identity_rerouted_banned_token_ids(self) -> List[int]:
        """Match the frozen audit's strict lexical non-tool candidate policy."""
        cached = getattr(self, '_identity_rerouted_banned_token_ids_cache', None)
        if cached is not None:
            return cached
        tokenizer = getattr(self.template, 'tokenizer', None)
        if tokenizer is None:
            raise RuntimeError('Identity rerouting requires a tokenizer for candidate filtering.')
        tokenizer_size = len(tokenizer)
        config = getattr(self.template, 'config', None)
        text_config = getattr(config, 'text_config', None)
        vocab_size = (
            getattr(config, 'vocab_size', None)
            or getattr(text_config, 'vocab_size', None)
            or tokenizer_size
        )
        vocab_size = int(vocab_size)
        if tokenizer_size > vocab_size:
            raise RuntimeError(
                f'Tokenizer size {tokenizer_size} exceeds model vocabulary {vocab_size}.')

        banned = set(self._get_probability_matched_placebo_banned_token_ids())
        banned.update(range(tokenizer_size, vocab_size))
        structural_fragments = ('tool', 'function', 'parameter', 'call', '<', '>')
        for start in range(0, tokenizer_size, 4096):
            end = min(start + 4096, tokenizer_size)
            pieces = tokenizer.convert_ids_to_tokens(list(range(start, end)))
            for offset, piece in enumerate(pieces):
                normalized = str(piece).replace('Ġ', ' ').replace('▁', ' ').strip().lower()
                if (
                    not normalized
                    or not any(char.isalnum() for char in normalized)
                    or any(fragment in normalized for fragment in structural_fragments)
                ):
                    banned.add(start + offset)
        self._identity_rerouted_banned_token_ids_cache = sorted(
            int(token_id) for token_id in banned if 0 <= int(token_id) < vocab_size)
        return self._identity_rerouted_banned_token_ids_cache

    def _gather_vocab_parallel_logprobs(self, log_probs: torch.Tensor, token_ids: List[int]) -> Optional[torch.Tensor]:
        """Gather log-probs for global token ids from a vocab-parallel log-prob tensor."""
        if not token_ids or log_probs.numel() == 0:
            return None
        ids = torch.tensor(token_ids, dtype=torch.long, device=log_probs.device)
        ids = ids.view(*([1] * (log_probs.dim() - 1)), -1).expand(*log_probs.shape[:-1], -1)

        tp_size = mpu.get_tensor_model_parallel_world_size()
        if tp_size == 1:
            in_range = (ids >= 0) & (ids < log_probs.shape[-1])
            local_ids = ids.clamp(0, log_probs.shape[-1] - 1)
            gathered = torch.gather(log_probs, dim=-1, index=local_ids)
            return gathered.masked_fill(~in_range, float('-inf'))

        tp_rank = mpu.get_tensor_model_parallel_rank()
        partition_vocab_size = log_probs.shape[-1]
        vocab_start = tp_rank * partition_vocab_size
        in_range = (ids >= vocab_start) & (ids < vocab_start + partition_vocab_size)
        local_ids = (ids - vocab_start).clamp(0, partition_vocab_size - 1)
        gathered = torch.gather(log_probs, dim=-1, index=local_ids)
        gathered = gathered.masked_fill(~in_range, float('-inf'))
        torch.distributed.all_reduce(gathered, op=torch.distributed.ReduceOp.MAX, group=mpu.get_tensor_model_parallel_group())
        return gathered

    @staticmethod
    def _add_sum_count_stats(stats: Dict[str, float], prefix: str, values: torch.Tensor) -> None:
        if values.numel() == 0:
            return
        values = values.detach().float()
        stats[f'{prefix}_sum'] = values.sum().item()
        stats[f'{prefix}_count'] = float(values.numel())

    def _add_decision_boundary_stats(
        self,
        loss_stats: Dict[str, float],
        student_logits: torch.Tensor,
        labels: Optional[torch.Tensor],
        teacher_tags: Optional[List[str]],
        sample_lengths: Optional[List[int]] = None,
    ) -> None:
        """Log first-token tool-call bias, the closest proxy to call-vs-response behavior."""
        if labels is None or labels.dim() != 2:
            return
        tool_id, response_ids = self._get_decision_token_ids()
        if tool_id is None:
            return

        with torch.no_grad():
            sample_mask = labels != -100
            entries = self._sample_entries(labels, sample_mask, sample_lengths)
            if not entries:
                return
            sample_indices = [entry[0] for entry in entries]
            batch_idx = torch.tensor([entry[1] for entry in entries], dtype=torch.long, device=labels.device)
            first_pos = torch.stack([entry[2][0] for entry in entries])
            first_logits = student_logits[batch_idx, first_pos].float()
            first_log_probs = vocab_parallel_log_softmax(first_logits)

            tool_lp = self._gather_vocab_parallel_logprobs(first_log_probs, [tool_id])
            if tool_lp is None:
                return
            tool_lp = tool_lp.squeeze(-1)
            tool_prob = tool_lp.exp().clamp(min=0.0, max=1.0 - 1e-7)
            other_lp = torch.log1p(-tool_prob)
            margin_other = tool_lp - other_lp

            response_lp = self._gather_vocab_parallel_logprobs(first_log_probs, response_ids)
            if response_lp is not None:
                response_start_lp = torch.logsumexp(response_lp, dim=-1)
                margin_response = tool_lp - response_start_lp
            else:
                response_start_lp = None
                margin_response = None

            top1_vals, top1_ids = self._vocab_parallel_topk(first_log_probs.unsqueeze(0), k=1)
            del top1_vals
            tool_top1 = (top1_ids.squeeze(0).squeeze(-1) == tool_id).float()

            def _record(mask_1d: torch.Tensor, suffix: str = '') -> None:
                if mask_1d.numel() == 0 or not mask_1d.any():
                    return
                suff = f'_{suffix}' if suffix else ''
                self._add_sum_count_stats(loss_stats, f'decision_toolcall_prob{suff}', tool_prob[mask_1d])
                self._add_sum_count_stats(loss_stats, f'decision_toolcall_logprob{suff}', tool_lp[mask_1d])
                self._add_sum_count_stats(loss_stats, f'decision_other_logprob{suff}', other_lp[mask_1d])
                self._add_sum_count_stats(loss_stats, f'decision_toolcall_vs_other_margin{suff}', margin_other[mask_1d])
                self._add_sum_count_stats(loss_stats, f'decision_toolcall_top1_rate{suff}', tool_top1[mask_1d])
                if response_start_lp is not None and margin_response is not None:
                    self._add_sum_count_stats(
                        loss_stats, f'decision_response_start_logprob{suff}', response_start_lp[mask_1d])
                    self._add_sum_count_stats(
                        loss_stats, f'decision_toolcall_vs_response_start_margin{suff}', margin_response[mask_1d])

            all_mask = torch.ones_like(tool_prob, dtype=torch.bool)
            _record(all_mask)
            if teacher_tags is not None:
                selected_tags = [
                    teacher_tags[i] if i < len(teacher_tags) else None for i in sample_indices
                ]
                for tag, suffix in (('tool_call', 'toolcall'), ('response', 'response')):
                    tag_mask = torch.tensor([t == tag for t in selected_tags], dtype=torch.bool, device=tool_prob.device)
                    _record(tag_mask, suffix)

    def _add_signed_toolcall_pressure_stats(
        self,
        loss_stats: Dict[str, float],
        student_logits: torch.Tensor,
        teacher_logits: Optional[torch.Tensor],
        teacher_topk_logprobs: Optional[torch.Tensor],
        teacher_topk_indices: Optional[torch.Tensor],
        teacher_probe_logprobs: Optional[torch.Tensor],
        teacher_probe_token_ids: Optional[torch.Tensor],
        labels: Optional[torch.Tensor],
        teacher_tags: Optional[List[str]],
        sample_lengths: Optional[List[int]] = None,
    ) -> None:
        """Log a full-vocabulary probability-gap proxy at the first token.

        Positive values mean the teacher assigns more probability to the
        `<tool_call>` start token than the student at the first supervised
        response token. This diagnostic is not the derivative of top-k JSD:
        if the tool token is absent from teacher top-k support, that loss has
        zero direct derivative with respect to its logit.
        """
        if labels is None or labels.dim() != 2:
            return
        tool_id, _ = self._get_decision_token_ids()
        if tool_id is None:
            return

        with torch.no_grad():
            sample_mask = labels != -100
            entries = self._sample_entries(labels, sample_mask, sample_lengths)
            if not entries:
                return
            sample_indices = [entry[0] for entry in entries]
            batch_idx = torch.tensor([entry[1] for entry in entries], dtype=torch.long, device=labels.device)
            first_pos = torch.stack([entry[2][0] for entry in entries])

            pressure = None
            valid_rows = None

            if teacher_probe_logprobs is not None and teacher_probe_token_ids is not None:
                probe_ids = teacher_probe_token_ids.to(device=teacher_probe_logprobs.device)
                tool_cols = probe_ids == tool_id
                if tool_cols.any():
                    t_tool_lp = teacher_probe_logprobs[batch_idx, first_pos][:, tool_cols].float()
                    valid_rows = torch.isfinite(t_tool_lp).any(dim=-1)
                    if valid_rows.any():
                        t_tool_lp = torch.where(
                            torch.isfinite(t_tool_lp),
                            t_tool_lp,
                            torch.full_like(t_tool_lp, float('-inf')),
                        )
                        teacher_tool_prob = torch.logsumexp(t_tool_lp[valid_rows], dim=-1).exp()

                        s_logits = student_logits[batch_idx[valid_rows], first_pos[valid_rows]].float()
                        s_log_probs = vocab_parallel_log_softmax(s_logits)
                        s_tool_lp = self._gather_vocab_parallel_logprobs(s_log_probs, [tool_id])
                        if s_tool_lp is not None:
                            student_tool_prob = s_tool_lp.squeeze(-1).exp()
                            pressure = teacher_tool_prob - student_tool_prob

            if pressure is None and teacher_topk_logprobs is not None and teacher_topk_indices is not None:
                t_ids = teacher_topk_indices[batch_idx, first_pos]
                t_vals = teacher_topk_logprobs[batch_idx, first_pos].float() / self.temperature
                t_finite = torch.isfinite(t_vals)
                tool_match = (t_ids == tool_id) & t_finite
                valid_rows = tool_match.any(dim=-1)
                if not valid_rows.any():
                    return

                finite_min = torch.finfo(t_vals.dtype).min
                t_vals = torch.where(t_finite, t_vals, torch.full_like(t_vals, finite_min))
                t_log_probs = F.log_softmax(t_vals[valid_rows], dim=-1)

                s_vals = self._tp_gather_topk(student_logits[batch_idx[valid_rows], first_pos[valid_rows]], t_ids[valid_rows])
                s_vals = s_vals.float().clamp(min=-30000, max=30000) / self.temperature
                s_log_probs = F.log_softmax(s_vals, dim=-1)

                tool_match_valid = tool_match[valid_rows]
                teacher_tool_prob = (torch.exp(t_log_probs) * tool_match_valid.float()).sum(dim=-1)
                student_tool_prob = (torch.exp(s_log_probs) * tool_match_valid.float()).sum(dim=-1)
                pressure = teacher_tool_prob - student_tool_prob

            elif teacher_logits is not None:
                s_logits = student_logits[batch_idx, first_pos].float() / self.temperature
                t_logits = teacher_logits[batch_idx, first_pos].float() / self.temperature
                s_log_probs = vocab_parallel_log_softmax(s_logits)
                t_log_probs = vocab_parallel_log_softmax(t_logits)
                s_tool_lp = self._gather_vocab_parallel_logprobs(s_log_probs, [tool_id])
                t_tool_lp = self._gather_vocab_parallel_logprobs(t_log_probs, [tool_id])
                if s_tool_lp is None or t_tool_lp is None:
                    return
                pressure = t_tool_lp.squeeze(-1).exp() - s_tool_lp.squeeze(-1).exp()
                valid_rows = torch.ones_like(pressure, dtype=torch.bool)

            if pressure is None or valid_rows is None or pressure.numel() == 0:
                return

            selected_sample_indices = [
                sample_indices[i] for i in range(len(sample_indices)) if bool(valid_rows[i].item())
            ]

            def _record(mask_1d: torch.Tensor, suffix: str = '') -> None:
                if mask_1d.numel() == 0 or not mask_1d.any():
                    return
                suff = f'_{suffix}' if suffix else ''
                self._add_sum_count_stats(loss_stats, f'signed_toolcall_pressure{suff}', pressure[mask_1d])

            _record(torch.ones_like(pressure, dtype=torch.bool))
            if teacher_tags is not None:
                selected_tags = [
                    teacher_tags[i] if i < len(teacher_tags) else None for i in selected_sample_indices
                ]
                for tag, suffix in (('tool_call', 'toolcall'), ('response', 'response')):
                    tag_mask = torch.tensor([t == tag for t in selected_tags], dtype=torch.bool, device=pressure.device)
                    _record(tag_mask, suffix)

    def _add_localized_jsd_stats(
        self,
        loss_stats: Dict[str, float],
        labels: torch.Tensor,
        valid_mask: torch.Tensor,
        per_token_jsd: torch.Tensor,
        teacher_tags: Optional[List[str]],
        prefix: str = '',
        sample_lengths: Optional[List[int]] = None,
    ) -> None:
        """Track high-leverage structural and early-response JSD slices."""
        if labels.dim() != 2:
            return
        flat_labels = labels[valid_mask]
        if flat_labels.numel() != per_token_jsd.numel():
            return

        def _stats_for_mask(name: str, mask_1d: torch.Tensor) -> None:
            if mask_1d.numel() == 0 or not mask_1d.any():
                return
            vals = per_token_jsd.detach()[mask_1d].float()
            loss_stats[f'{prefix}{name}_jsd_sum'] = vals.sum().item()
            loss_stats[f'{prefix}{name}_grad_sq_sum'] = vals.square().sum().item()
            loss_stats[f'{prefix}{name}_token_count'] = float(vals.numel())

        mode_ids = self._get_mode_switch_token_ids()
        if mode_ids:
            mode_ids_t = torch.tensor(mode_ids, dtype=flat_labels.dtype, device=flat_labels.device)
            mode_mask = (flat_labels[:, None] == mode_ids_t[None, :]).any(dim=-1)
            _stats_for_mask('mode_switch', mode_mask)

        entries = self._sample_entries(labels, valid_mask, sample_lengths)
        first_masks = {}
        for n in (1, 4, 8, 16, 32):
            first_mask = torch.zeros_like(valid_mask, dtype=torch.bool)
            for _, row_idx, valid_positions in entries:
                first_mask[row_idx, valid_positions[:n]] = True
            first_masks[n] = first_mask[valid_mask]
        for n, first_mask in first_masks.items():
            _stats_for_mask(f'first{n}', first_mask)

        if teacher_tags is None:
            return
        for tag, suffix in self._metric_tag_pairs(teacher_tags):
            tag_flat = self._tag_token_mask(
                labels, valid_mask, teacher_tags, tag, sample_lengths=sample_lengths)
            if tag_flat is None or not tag_flat.any():
                continue
            if mode_ids:
                _stats_for_mask(f'mode_switch_{suffix}', mode_mask & tag_flat)
            for n, first_mask in first_masks.items():
                _stats_for_mask(f'first{n}_{suffix}', first_mask & tag_flat)

    def _build_token_weights(
        self,
        labels: torch.Tensor,
        teacher_tags: Optional[List[str]],
        sample_lengths: Optional[List[int]] = None,
    ) -> Optional[torch.Tensor]:
        """Build per-token weight tensor based on teacher_tags and teacher_loss_weights.

        Returns None if teacher_loss_weights is not configured.
        """
        if self.teacher_loss_weights is None or teacher_tags is None:
            return None

        weights = torch.ones_like(labels, dtype=torch.float32)
        for sample_idx, row_idx, start, end in self._sample_spans(labels, sample_lengths):
            tag = teacher_tags[sample_idx] if sample_idx < len(teacher_tags) else None
            w = self.teacher_loss_weights.get(tag, 1.0) if tag else 1.0
            if w != 1.0:
                weights[row_idx, start:end] = w
        return weights

    def _build_tag_masks(
        self,
        labels: torch.Tensor,
        teacher_tags: Optional[List[str]],
        sample_lengths: Optional[List[int]] = None,
    ) -> Optional[Dict[str, torch.Tensor]]:
        """Build per-tag boolean masks for uncertainty weighting."""
        if not self.gkd_uncertainty_weighting or teacher_tags is None:
            return None

        tag_masks = {}
        for tag in self._uncertainty_tags:
            mask = torch.zeros_like(labels, dtype=torch.bool)
            for sample_idx, row_idx, start, end in self._sample_spans(labels, sample_lengths):
                if sample_idx < len(teacher_tags) and teacher_tags[sample_idx] == tag:
                    mask[row_idx, start:end] = True
            tag_masks[tag] = mask
        return tag_masks

    def _tag_token_mask(
        self,
        labels: torch.Tensor,
        valid_mask: torch.Tensor,
        teacher_tags: Optional[List[str]],
        tag: str,
        sample_lengths: Optional[List[int]] = None,
    ) -> Optional[torch.Tensor]:
        if teacher_tags is None or labels.dim() != 2:
            return None
        tag_mask = torch.zeros_like(labels, dtype=torch.bool)
        for sample_idx, row_idx, start, end in self._sample_spans(labels, sample_lengths):
            if sample_idx < len(teacher_tags) and teacher_tags[sample_idx] == tag:
                tag_mask[row_idx, start:end] = True
        return tag_mask[valid_mask]

    @staticmethod
    def _metric_tag_suffix(tag: str) -> str:
        """Return a stable log-key suffix while preserving legacy names."""
        suffix = re.sub(r'[^a-zA-Z0-9]+', '_', tag.strip()).strip('_').lower()
        if suffix == 'tool_call':
            suffix = 'toolcall'
        if not suffix:
            raise ValueError(f'Cannot build a metric suffix from teacher tag {tag!r}')
        return suffix

    def _metric_tag_pairs(self, teacher_tags: Optional[List[str]] = None) -> List[Tuple[str, str]]:
        """Return configured/observed teacher tags and collision-free metric suffixes."""
        configured = list(self.teacher_model_servers.keys()) if isinstance(self.teacher_model_servers, dict) else []
        if teacher_tags is None:
            tags = configured or ['tool_call', 'response']
        else:
            observed = list(dict.fromkeys(tag for tag in teacher_tags if isinstance(tag, str) and tag))
            tags = [tag for tag in configured if tag in observed]
            tags.extend(tag for tag in observed if tag not in tags)

        pairs = [(tag, self._metric_tag_suffix(tag)) for tag in tags]
        suffixes = [suffix for _, suffix in pairs]
        if len(set(suffixes)) != len(suffixes):
            raise ValueError(f'Teacher tags produce colliding metric suffixes: {pairs}')
        return pairs

    def _add_teacher_contribution_stats(
        self,
        loss_stats: Dict[str, float],
        labels: torch.Tensor,
        valid_mask: torch.Tensor,
        per_token_jsd: torch.Tensor,
        teacher_tags: Optional[List[str]],
        clamp_mask: Optional[torch.Tensor] = None,
        prefix: str = '',
        emit_clamp_stats: bool = True,
        sample_lengths: Optional[List[int]] = None,
    ) -> None:
        """Add per-tag JSD contribution and gradient-norm proxy stats."""
        if teacher_tags is None or labels.dim() != 2:
            return

        args = self.args

        def _tag_sample_count(tag: str) -> torch.Tensor:
            device = labels.device
            sample_flags = torch.zeros(len(teacher_tags), dtype=torch.float32, device=device)
            for sample_idx, _, _ in self._sample_entries(labels, valid_mask, sample_lengths):
                if sample_idx < len(teacher_tags) and teacher_tags[sample_idx] == tag:
                    sample_flags[sample_idx] = 1.0
            if args.context_parallel_size > 1:
                torch.distributed.all_reduce(
                    sample_flags, op=torch.distributed.ReduceOp.MAX, group=mpu.get_context_parallel_group())
            return sample_flags.sum()

        def _tag_stats(tag: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            tag_flat_mask = self._tag_token_mask(
                labels, valid_mask, teacher_tags, tag, sample_lengths=sample_lengths)
            device = per_token_jsd.device
            if tag_flat_mask is None or not tag_flat_mask.any():
                stats = torch.zeros(4, device=device, dtype=torch.float32)
            else:
                tag_jsd = per_token_jsd.detach()[tag_flat_mask]
                clamp_count = (
                    clamp_mask.detach()[tag_flat_mask].float().sum()
                    if clamp_mask is not None else torch.zeros((), device=device)
                )
                stats = torch.stack([
                    tag_jsd.sum().float(),
                    tag_jsd.square().sum().float(),
                    tag_flat_mask.float().sum(),
                    clamp_count.float(),
                ])
            if args.context_parallel_size > 1:
                torch.distributed.all_reduce(
                    stats, op=torch.distributed.ReduceOp.SUM, group=mpu.get_context_parallel_group())
            return stats[0], stats[1], stats[2], stats[3], _tag_sample_count(tag).to(device=stats.device)

        eps = 1e-8
        tag_stats = {}
        for tag, suffix in self._metric_tag_pairs(teacher_tags):
            jsd_sum, grad_sq_sum, token_count, clamp_count, sample_count = _tag_stats(tag)
            tag_stats[suffix] = jsd_sum
            loss_stats[f'{prefix}jsd_{suffix}_sum'] = jsd_sum.item()
            loss_stats[f'{prefix}grad_sq_sum_{suffix}'] = grad_sq_sum.item()
            loss_stats[f'{prefix}grad_norm_{suffix}'] = torch.sqrt(grad_sq_sum + eps).item()
            loss_stats[f'{prefix}token_count_{suffix}'] = token_count.item()
            loss_stats[f'{prefix}sample_count_{suffix}'] = sample_count.item()
            if emit_clamp_stats:
                loss_stats[f'{prefix}clamp_count_{suffix}'] = clamp_count.item()
                loss_stats[f'{prefix}clamp_ratio_{suffix}'] = (clamp_count / (token_count + eps)).item()

        suffixes = list(tag_stats)
        if len(suffixes) == 2:
            left, right = suffixes
            ratio = (tag_stats[left] / (tag_stats[right] + eps)).item()
            loss_stats[f'{prefix}teacher_contribution_ratio_{left}_to_{right}'] = ratio
            if (left, right) == ('toolcall', 'response'):
                loss_stats[f'{prefix}teacher_contribution_ratio'] = ratio

    def _should_store_diagnostics(self, labels: Optional[torch.Tensor] = None) -> bool:
        if self.gkd_diag_steps <= 0 or int(self._step) % self.gkd_diag_steps != 0:
            return False
        if self._diag_sample_count >= self.gkd_diag_samples:
            return False
        return labels is None or (labels is not None and labels.dim() == 2)

    @staticmethod
    def _is_valid_diag_tag(tag: Optional[str]) -> bool:
        return isinstance(tag, str) and bool(tag)

    def _get_diag_target_tags(self, teacher_tags: Optional[List[str]]) -> List[str]:
        """Return target tags for stratified diagnostics, or [] to use sequential sampling."""
        if self._diag_target_tags is not None:
            return self._diag_target_tags

        known_tags = list(self.teacher_model_servers.keys()) if isinstance(self.teacher_model_servers, dict) else []
        if len(known_tags) <= 1 and teacher_tags:
            known_tags = []
            for tag in teacher_tags:
                if self._is_valid_diag_tag(tag) and tag not in known_tags:
                    known_tags.append(tag)

        # With a single/no tag, keep the old first-N behavior for single-teacher
        # runs and datasets without teacher_tag.
        self._diag_target_tags = known_tags if len(known_tags) > 1 else []
        return self._diag_target_tags

    def _should_write_diag_sample(self, tag: Optional[str], teacher_tags: Optional[List[str]]) -> bool:
        if self._diag_sample_count >= self.gkd_diag_samples:
            return False

        target_tags = self._get_diag_target_tags(teacher_tags)
        if not target_tags or not self._is_valid_diag_tag(tag):
            return True

        if tag not in target_tags:
            if tag not in self._diag_tag_counts:
                self._diag_tag_counts[tag] = 0
            target_tags = target_tags + [tag]

        missing_target_count = sum(1 for target in target_tags if self._diag_tag_counts.get(target, 0) == 0)
        remaining_slots = self.gkd_diag_samples - self._diag_sample_count
        tag_count = self._diag_tag_counts.get(tag, 0)

        # First pass: reserve capacity for unseen tags when possible.
        if tag_count == 0:
            return True
        if missing_target_count > 0 and remaining_slots <= missing_target_count:
            return False

        # After coverage, add extra samples in a balanced way.
        min_count = min(self._diag_tag_counts.get(target, 0) for target in target_tags)
        return tag_count <= min_count

    def _mark_diag_sample_written(self, tag: Optional[str]) -> None:
        self._diag_sample_count += 1
        if self._is_valid_diag_tag(tag):
            self._diag_tag_counts[tag] = self._diag_tag_counts.get(tag, 0) + 1

    def _maybe_store_token_diagnostics(
        self,
        labels: torch.Tensor,
        valid_mask: torch.Tensor,
        per_token_jsd: torch.Tensor,
        clamp_mask: Optional[torch.Tensor] = None,
        raw_per_token_jsd: Optional[torch.Tensor] = None,
        teacher_entropy: Optional[torch.Tensor] = None,
        teacher_entropy_mask: Optional[torch.Tensor] = None,
        diag_labels_list: Optional[List[List[int]]] = None,
        diag_sample_lengths: Optional[List[int]] = None,
    ) -> None:
        if not self._should_store_diagnostics(labels):
            return

        self._last_diag_per_token_jsd = []
        self._last_diag_per_token_clamped = [] if clamp_mask is not None else None
        self._last_diag_sample_stats = []
        offset = 0
        jsd_cpu = per_token_jsd.detach().float().cpu()
        raw_jsd_cpu = raw_per_token_jsd.detach().float().cpu() if raw_per_token_jsd is not None else jsd_cpu
        clamp_cpu = clamp_mask.detach().bool().cpu() if clamp_mask is not None else None
        entropy_cpu = teacher_entropy.detach().float().cpu() if teacher_entropy is not None else None
        entropy_mask_cpu = teacher_entropy_mask.detach().bool().cpu() if teacher_entropy_mask is not None else None

        def _round(value: float) -> float:
            return round(float(value), 6)

        for _, _, valid_positions in self._diagnostic_sample_entries(
                labels, valid_mask, diag_labels_list, diag_sample_lengths):
            n_valid = int(valid_positions.numel())
            jsd_slice = jsd_cpu[offset:offset + n_valid]
            raw_slice = raw_jsd_cpu[offset:offset + n_valid]
            self._last_diag_per_token_jsd.append([_round(v) for v in jsd_slice.tolist()])
            if clamp_cpu is not None:
                self._last_diag_per_token_clamped.append(clamp_cpu[offset:offset + n_valid].tolist())

            raw_sum = raw_slice.sum().item()
            jsd_sum = jsd_slice.sum().item()
            raw_grad_proxy = torch.sqrt(raw_slice.square().sum()).item()
            grad_proxy = torch.sqrt(jsd_slice.square().sum()).item()
            stats = {
                'raw_jsd_sum': _round(raw_sum),
                'raw_jsd_mean': _round(raw_sum / max(n_valid, 1)),
                'raw_grad_proxy': _round(raw_grad_proxy),
                'jsd_sum': _round(jsd_sum),
                'jsd_mean': _round(jsd_sum / max(n_valid, 1)),
                'grad_proxy': _round(grad_proxy),
                'grad_shrinkage_ratio': _round(grad_proxy / (raw_grad_proxy + 1e-8)),
                'clamp_count': 0,
                'clamp_ratio': 0.0,
            }
            if clamp_cpu is not None:
                clamp_slice = clamp_cpu[offset:offset + n_valid]
                clamp_count = int(clamp_slice.sum().item())
                stats['clamp_count'] = clamp_count
                stats['clamp_ratio'] = _round(clamp_count / max(n_valid, 1))

            if entropy_cpu is not None:
                entropy_slice = entropy_cpu[offset:offset + n_valid]
                if entropy_mask_cpu is not None:
                    entropy_valid = entropy_slice[entropy_mask_cpu[offset:offset + n_valid]]
                else:
                    entropy_valid = entropy_slice
                entropy_valid = entropy_valid[torch.isfinite(entropy_valid)]
                stats['teacher_entropy_token_count'] = int(entropy_valid.numel())
                if entropy_valid.numel() > 0:
                    stats['teacher_entropy_mean'] = _round(entropy_valid.mean().item())
                    stats['teacher_entropy_p50'] = _round(torch.quantile(entropy_valid, 0.5).item())
                    stats['teacher_entropy_p90'] = _round(torch.quantile(entropy_valid, 0.9).item())
                else:
                    stats['teacher_entropy_mean'] = None
                    stats['teacher_entropy_p50'] = None
                    stats['teacher_entropy_p90'] = None

            self._last_diag_sample_stats.append(stats)
            offset += n_valid

    @staticmethod
    def _sample_spans(
        labels: torch.Tensor,
        sample_lengths: Optional[List[int]] = None,
    ) -> List[Tuple[int, int, int, int]]:
        """Return `(sample_idx, row_idx, start, end)` spans for a batch."""
        if labels.dim() != 2:
            return []

        if labels.shape[0] == 1 and sample_lengths:
            lengths = [int(length) for length in sample_lengths]
            total_length = sum(lengths)
            trailing_labels = labels[0, total_length:] if total_length <= labels.shape[1] else None
            if (
                all(length > 0 for length in lengths)
                and total_length <= labels.shape[1]
                and (trailing_labels is None or not (trailing_labels != -100).any())
            ):
                spans = []
                offset = 0
                for sample_idx, length in enumerate(lengths):
                    spans.append((sample_idx, 0, offset, offset + length))
                    offset += length
                return spans

        return [(row_idx, row_idx, 0, labels.shape[1]) for row_idx in range(labels.shape[0])]

    def _sample_entries(
        self,
        labels: torch.Tensor,
        valid_mask: torch.Tensor,
        sample_lengths: Optional[List[int]] = None,
    ) -> List[Tuple[int, int, torch.Tensor]]:
        """Return `(sample_idx, tensor_row_idx, valid_positions)` for a batch.

        Megatron padding-free packs a micro-batch into one tensor row. The
        preserved sample lengths recover the original contiguous segments.
        """
        entries: List[Tuple[int, int, torch.Tensor]] = []
        for sample_idx, row_idx, start, end in self._sample_spans(labels, sample_lengths):
            valid_positions = valid_mask[row_idx, start:end].nonzero(as_tuple=True)[0] + start
            if valid_positions.numel() > 0:
                entries.append((sample_idx, row_idx, valid_positions))
        return entries

    def _build_response_entry_support_injection(
        self,
        labels: torch.Tensor,
        teacher_tags: Optional[List[str]],
        teacher_topk_indices: torch.Tensor,
        teacher_probe_logprobs: Optional[torch.Tensor],
        teacher_probe_token_ids: Optional[torch.Tensor],
        sample_lengths: Optional[List[int]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """Select response-tagged first-token positions missing the tool token."""
        if teacher_tags is None:
            raise RuntimeError('Response-entry support injection requires teacher_tags.')
        if teacher_probe_logprobs is None or teacher_probe_token_ids is None:
            raise RuntimeError('Response-entry support injection requires teacher probe logprobs.')
        tool_id, _ = self._get_decision_token_ids()
        if tool_id is None:
            raise RuntimeError('Could not resolve the configured tool-entry token id for support injection.')

        probe_ids = teacher_probe_token_ids.to(device=teacher_probe_logprobs.device).reshape(-1)
        tool_columns = probe_ids == int(tool_id)
        if not tool_columns.any():
            raise RuntimeError('Teacher probe output does not contain the configured tool-entry token id.')
        tool_probe = torch.logsumexp(teacher_probe_logprobs[..., tool_columns].float(), dim=-1)
        active = torch.zeros_like(labels, dtype=torch.bool)
        entries = self._sample_entries(labels, labels != -100, sample_lengths)
        if entries and max(sample_idx for sample_idx, _, _ in entries) >= len(teacher_tags):
            raise RuntimeError(
                f'teacher_tags has {len(teacher_tags)} entries but support injection found '
                f'{len(entries)} encoded samples.')
        for sample_idx, row_idx, valid_positions in entries:
            if teacher_tags[sample_idx] != 'response' or valid_positions.numel() == 0:
                continue
            first_pos = valid_positions[0]
            if not torch.isfinite(tool_probe[row_idx, first_pos]):
                continue
            if (teacher_topk_indices[row_idx, first_pos] == int(tool_id)).any():
                continue
            active[row_idx, first_pos] = True
        return active, tool_probe, int(tool_id)

    def _build_response_all_position_support_injection(
        self,
        labels: torch.Tensor,
        teacher_tags: Optional[List[str]],
        teacher_topk_indices: torch.Tensor,
        teacher_probe_logprobs: Optional[torch.Tensor],
        teacher_probe_token_ids: Optional[torch.Tensor],
        sample_lengths: Optional[List[int]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """Select every valid response position missing the tool token."""
        if teacher_tags is None:
            raise RuntimeError('Response all-position support injection requires teacher_tags.')
        if teacher_probe_logprobs is None or teacher_probe_token_ids is None:
            raise RuntimeError('Response all-position support injection requires teacher probe logprobs.')
        tool_id, _ = self._get_decision_token_ids()
        if tool_id is None:
            raise RuntimeError('Could not resolve the configured tool-entry token id for support injection.')

        probe_ids = teacher_probe_token_ids.to(device=teacher_probe_logprobs.device).reshape(-1)
        tool_columns = probe_ids == int(tool_id)
        if not tool_columns.any():
            raise RuntimeError('Teacher probe output does not contain the configured tool-entry token id.')
        tool_probe = torch.logsumexp(teacher_probe_logprobs[..., tool_columns].float(), dim=-1)
        active = torch.zeros_like(labels, dtype=torch.bool)
        entries = self._sample_entries(labels, labels != -100, sample_lengths)
        if entries and max(sample_idx for sample_idx, _, _ in entries) >= len(teacher_tags):
            raise RuntimeError(
                f'teacher_tags has {len(teacher_tags)} entries but support injection found '
                f'{len(entries)} encoded samples.')
        for sample_idx, row_idx, valid_positions in entries:
            if teacher_tags[sample_idx] != 'response' or valid_positions.numel() == 0:
                continue
            finite_probe = torch.isfinite(tool_probe[row_idx, valid_positions])
            missing_support = ~(
                teacher_topk_indices[row_idx, valid_positions] == int(tool_id)).any(dim=-1)
            selected = valid_positions[finite_probe & missing_support]
            active[row_idx, selected] = True
        return active, tool_probe, int(tool_id)

    def _build_response_all_position_probability_matched_placebo(
        self,
        labels: torch.Tensor,
        teacher_tags: Optional[List[str]],
        teacher_topk_indices: torch.Tensor,
        teacher_probe_logprobs: Optional[torch.Tensor],
        teacher_probe_token_ids: Optional[torch.Tensor],
        teacher_placebo_logprobs: Optional[torch.Tensor],
        teacher_placebo_token_ids: Optional[torch.Tensor],
        sample_lengths: Optional[List[int]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select the support-matched mask and attach dynamic non-tool coordinates."""
        if teacher_placebo_logprobs is None or teacher_placebo_token_ids is None:
            raise RuntimeError(
                'Probability-matched placebo requires teacher placebo logprobs and token ids. '
                'Restart the teacher service with the updated hf_teacher_server.py.')
        active, tool_probe, tool_id = self._build_response_all_position_support_injection(
            labels,
            teacher_tags,
            teacher_topk_indices,
            teacher_probe_logprobs,
            teacher_probe_token_ids,
            sample_lengths=sample_lengths,
        )
        placebo_logprobs = teacher_placebo_logprobs.to(device=teacher_topk_indices.device)
        placebo_token_ids = teacher_placebo_token_ids.to(device=teacher_topk_indices.device, dtype=torch.long)
        if placebo_logprobs.shape != labels.shape or placebo_token_ids.shape != labels.shape:
            raise RuntimeError(
                'Probability-matched placebo tensors must match labels shape: '
                f'labels={tuple(labels.shape)}, logprobs={tuple(placebo_logprobs.shape)}, '
                f'token_ids={tuple(placebo_token_ids.shape)}.')
        finite = torch.isfinite(placebo_logprobs)
        valid_ids = placebo_token_ids >= 0
        non_tool = placebo_token_ids != int(tool_id)
        outside_topk = ~(
            teacher_topk_indices == placebo_token_ids.unsqueeze(-1)).any(dim=-1)
        active = active & finite & valid_ids & non_tool & outside_topk
        return active, placebo_logprobs, placebo_token_ids, tool_probe

    def _gather_topk_with_support_injection(
        self,
        student_logits: torch.Tensor,
        teacher_topk_logprobs: torch.Tensor,
        teacher_topk_indices: torch.Tensor,
        injection_mask: torch.Tensor,
        injection_logprobs: torch.Tensor,
        injection_token_id: Union[int, torch.Tensor],
        injection_forward_token_id: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Append one support column and make it inert outside ``injection_mask``.

        When ``injection_forward_token_id`` is set, the appended student value
        is numerically taken from that token while its selected-coordinate
        gradient is routed only to ``injection_token_id``.
        """
        student_topk = self._tp_gather_topk(student_logits, teacher_topk_indices)
        if isinstance(injection_token_id, torch.Tensor):
            if injection_token_id.shape != teacher_topk_indices.shape[:-1]:
                raise RuntimeError(
                    'Dynamic support token ids must match teacher sequence shape: '
                    f'ids={tuple(injection_token_id.shape)}, '
                    f'topk={tuple(teacher_topk_indices.shape)}.')
            dynamic_ids = injection_token_id.to(
                device=teacher_topk_indices.device, dtype=torch.long)
            if (dynamic_ids[injection_mask] < 0).any():
                raise RuntimeError('Active dynamic support token ids must be non-negative.')
            # Teacher-only/tool samples and padding carry the protocol sentinel
            # ``-1``. Sanitize those inactive coordinates before torch.gather;
            # the gathered value is masked back to -inf immediately below.
            dynamic_ids = torch.where(
                injection_mask,
                dynamic_ids,
                torch.zeros_like(dynamic_ids),
            )
            probe_indices = dynamic_ids.unsqueeze(-1)
        else:
            probe_indices = torch.full_like(teacher_topk_indices[..., :1], int(injection_token_id))
        student_probe = self._tp_gather_topk(student_logits, probe_indices)
        if injection_forward_token_id is not None:
            if not isinstance(injection_token_id, torch.Tensor):
                raise RuntimeError(
                    'Identity-rerouted support requires dynamic non-tool token ids.')
            if (dynamic_ids[injection_mask] == int(injection_forward_token_id)).any():
                raise RuntimeError(
                    'Identity-rerouted support token must differ from its forward token.')
            forward_indices = torch.full_like(
                teacher_topk_indices[..., :1], int(injection_forward_token_id))
            student_forward = self._tp_gather_topk(student_logits, forward_indices)
            student_probe = (
                student_forward.detach()
                + student_probe
                - student_probe.detach()
            )
        active = injection_mask.unsqueeze(-1)
        student_probe = torch.where(
            active,
            student_probe,
            torch.full_like(student_probe, float('-inf')),
        )
        teacher_probe = torch.where(
            active,
            injection_logprobs.unsqueeze(-1).to(device=teacher_topk_logprobs.device),
            torch.full_like(student_probe, float('-inf')),
        )
        return (
            torch.cat([student_topk, student_probe], dim=-1),
            torch.cat([teacher_topk_logprobs, teacher_probe], dim=-1),
        )

    def _response_tool_probability_penalty(
        self,
        student_logits: torch.Tensor,
        active_mask: torch.Tensor,
        weight: float,
        chunk_size: int = 512,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Return a shift-invariant no-tool BCE on selected response positions.

        For a single tool-entry token this is ``-log(1 - p_tool)``. The
        derivative with respect to the tool logit is ``p_tool``, so gradient
        descent directly lowers its probability without depending on an
        arbitrary absolute-logit origin.
        """
        if weight <= 0:
            raise ValueError(f'Tool logit penalty weight must be positive, got {weight}.')
        if active_mask.shape != student_logits.shape[:-1]:
            raise RuntimeError(
                'Tool logit penalty mask must match student sequence shape: '
                f'mask={tuple(active_mask.shape)}, logits={tuple(student_logits.shape)}.')
        tool_id, _ = self._get_decision_token_ids()
        if tool_id is None:
            raise RuntimeError('Could not resolve the <tool_call> token id for logit penalty.')

        flat_active = active_mask.reshape(-1).nonzero(as_tuple=True)[0]
        if flat_active.numel() == 0:
            zero = student_logits.sum() * 0.0
            return zero, {
                'tool_logit_penalty_active_count': 0.0,
                'tool_logit_penalty_loss': 0.0,
                'tool_logit_penalty_weighted_loss': 0.0,
                'tool_logit_penalty_mean_probability': 0.0,
                'tool_logit_penalty_gradient_proxy': 0.0,
            }

        flat_logits = student_logits.reshape(-1, student_logits.shape[-1])
        penalty_sum = student_logits.float().new_zeros(())
        probability_sum = student_logits.float().new_zeros(())
        for start in range(0, flat_active.numel(), chunk_size):
            indices = flat_active[start:start + chunk_size]
            logits_chunk = flat_logits.index_select(0, indices).float()
            log_probs = vocab_parallel_log_softmax(logits_chunk)
            tool_indices = torch.full(
                (logits_chunk.shape[0], 1),
                int(tool_id),
                dtype=torch.long,
                device=student_logits.device,
            )
            tool_logprobs = self._tp_gather_topk(log_probs, tool_indices).squeeze(-1)
            tool_probabilities = tool_logprobs.exp().clamp(max=1.0 - 1e-6)
            penalty_sum = penalty_sum + (-torch.log1p(-tool_probabilities)).sum()
            probability_sum = probability_sum + tool_probabilities.detach().sum()

        count = float(flat_active.numel())
        penalty_mean = penalty_sum / count
        probability_mean = probability_sum / count
        weighted_loss = float(weight) * penalty_mean
        return weighted_loss, {
            'tool_logit_penalty_active_count': count,
            'tool_logit_penalty_loss': float(penalty_mean.detach().item()),
            'tool_logit_penalty_weighted_loss': float(weighted_loss.detach().item()),
            'tool_logit_penalty_mean_probability': float(probability_mean.item()),
            'tool_logit_penalty_gradient_proxy': float(weight) * float(probability_mean.item()),
        }

    def _diagnostic_sample_entries(
        self,
        labels: torch.Tensor,
        valid_mask: torch.Tensor,
        diag_labels_list: Optional[List[List[int]]] = None,
        diag_sample_lengths: Optional[List[int]] = None,
    ) -> List[Tuple[int, int, torch.Tensor]]:
        """Compatibility wrapper for sample-level diagnostic iteration."""
        del diag_labels_list
        return self._sample_entries(labels, valid_mask, diag_sample_lengths)

    def _apply_global_reweighting(
        self,
        per_token_jsd: torch.Tensor,
        loss_stats: Dict[str, float],
    ) -> torch.Tensor:
        """Apply GNDPO-inspired batch-relative reweighting to per-token JSD."""
        jsd_detached = per_token_jsd.detach().float()
        device = per_token_jsd.device
        count = torch.tensor(float(jsd_detached.numel()), device=device)
        sum_jsd = jsd_detached.sum()
        sq_sum_jsd = jsd_detached.square().sum()

        if self.args.context_parallel_size > 1:
            stats = torch.stack([sum_jsd, sq_sum_jsd, count])
            torch.distributed.all_reduce(
                stats, op=torch.distributed.ReduceOp.SUM, group=mpu.get_context_parallel_group())
            sum_jsd, sq_sum_jsd, count = stats[0], stats[1], stats[2]

        mean_jsd = sum_jsd / count.clamp(min=1.0)
        var_jsd = (sq_sum_jsd / count.clamp(min=1.0) - mean_jsd.square()).clamp(min=0.0)
        std_jsd = torch.sqrt(var_jsd + 1e-8)

        z = ((jsd_detached - mean_jsd) / std_jsd).clamp(
            min=-self.gkd_jsd_global_reweight_zmax,
            max=self.gkd_jsd_global_reweight_zmax,
        )
        weight = torch.exp(-self.gkd_jsd_global_reweight_alpha * z)

        local_weight_sum = weight.sum()
        weight_count = torch.tensor(float(weight.numel()), device=device)
        if self.args.context_parallel_size > 1:
            weight_stats = torch.stack([local_weight_sum, weight_count])
            torch.distributed.all_reduce(
                weight_stats, op=torch.distributed.ReduceOp.SUM, group=mpu.get_context_parallel_group())
            local_weight_sum, weight_count = weight_stats[0], weight_stats[1]

        weight_mean = local_weight_sum / weight_count.clamp(min=1.0)
        weight = (weight / weight_mean.clamp(min=1e-8)).clamp(
            min=self.gkd_jsd_global_reweight_min,
            max=self.gkd_jsd_global_reweight_max,
        )

        loss_stats['batch_mean_jsd'] = mean_jsd.item()
        loss_stats['global_reweight_std_jsd'] = std_jsd.item()
        loss_stats['global_reweight_alpha'] = float(self.gkd_jsd_global_reweight_alpha)
        loss_stats['global_reweight_weight_mean'] = weight.detach().mean().item()
        loss_stats['global_reweight_weight_min'] = weight.detach().min().item()
        loss_stats['global_reweight_weight_max'] = weight.detach().max().item()

        return per_token_jsd * weight.detach().to(dtype=per_token_jsd.dtype)

    def _build_jsd_clamp_scope_mask(
        self,
        labels: Optional[torch.Tensor],
        valid_mask: Optional[torch.Tensor],
        sample_lengths: Optional[List[int]] = None,
    ) -> Optional[torch.Tensor]:
        """Return a flattened bool mask selecting where Soft Clamp may apply.

        The returned tensor is aligned with values produced by ``values[valid_mask]``.
        ``None`` means every valid token is eligible, preserving the original full
        Soft Clamp behavior.
        """
        scope = self.gkd_jsd_clamp_scope
        if scope == 'all':
            return None
        if labels is None or valid_mask is None or labels.dim() != 2:
            return None

        valid_mask = valid_mask.bool()
        k = int(self.gkd_jsd_clamp_k)
        scoped_mask = torch.zeros_like(valid_mask, dtype=torch.bool)
        entries = self._sample_entries(labels, valid_mask, sample_lengths)
        if scope == 'entry_k':
            for _, row_idx, valid_positions in entries:
                scoped_mask[row_idx, valid_positions[:k]] = True
            return scoped_mask[valid_mask]

        if scope == 'random_k':
            step = int(getattr(self, '_step', 0) or 0) + 1
            modulus = 2147483647
            for sample_idx, row_idx, valid_positions in entries:
                token_count = int(valid_positions.numel())
                select_count = min(k, token_count)
                token_ranks = torch.arange(token_count, device=valid_mask.device, dtype=torch.long)
                scores = (sample_idx + 1) * 1000003 + (token_ranks + 1) * 9176 + step * 1013904223
                scores = torch.remainder(scores, modulus)
                scores = torch.bitwise_xor(scores, torch.bitwise_right_shift(scores, 16))
                scores = torch.remainder(scores * 2246822519, modulus)
                scores = torch.bitwise_xor(scores, torch.bitwise_right_shift(scores, 13))
                scores = torch.remainder(scores * 3266489917, modulus)
                scores = torch.bitwise_xor(scores, torch.bitwise_right_shift(scores, 16))
                scores = torch.remainder(scores, modulus)
                selected = scores.argsort()[:select_count]
                scoped_mask[row_idx, valid_positions[selected]] = True
            return scoped_mask[valid_mask]

        raise ValueError(f'Unsupported gkd_jsd_clamp_scope: {scope}')

    def _apply_soft_clamp(
        self,
        per_token_jsd: torch.Tensor,
        loss_stats: Dict[str, float],
        labels: Optional[torch.Tensor],
        valid_mask: Optional[torch.Tensor],
        local_num_valid_int: int,
        sample_lengths: Optional[List[int]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply Soft Clamp to all or a targeted subset of flattened JSD values."""
        args = self.args
        batch_mean_jsd = per_token_jsd.detach().mean()
        if args.context_parallel_size > 1:
            jsd_stats = torch.stack([per_token_jsd.detach().sum(), torch.tensor(
                float(local_num_valid_int), device=batch_mean_jsd.device)])
            torch.distributed.all_reduce(
                jsd_stats, op=torch.distributed.ReduceOp.SUM, group=mpu.get_context_parallel_group())
            batch_mean_jsd = jsd_stats[0] / jsd_stats[1]

        C = self.gkd_jsd_clamp_factor * batch_mean_jsd
        eligible_mask = self._build_jsd_clamp_scope_mask(
            labels, valid_mask, sample_lengths=sample_lengths)
        if eligible_mask is None:
            eligible_mask = torch.ones_like(per_token_jsd, dtype=torch.bool)
        else:
            eligible_mask = eligible_mask.to(device=per_token_jsd.device, dtype=torch.bool)

        clamp_mask = eligible_mask & (per_token_jsd.detach() > C)
        scale = torch.where(clamp_mask, C / per_token_jsd.detach(), torch.ones_like(per_token_jsd))
        per_token_jsd = per_token_jsd * scale

        eligible_count = eligible_mask.float().sum().item()
        clamp_count = clamp_mask.float().sum().item()
        loss_stats['batch_mean_jsd'] = batch_mean_jsd.item()
        loss_stats['clamp_threshold_C'] = C.item()
        loss_stats['clamp_ratio'] = clamp_count / max(float(per_token_jsd.numel()), 1.0)
        loss_stats['clamp_scope_k'] = float(self.gkd_jsd_clamp_k)
        loss_stats['clamp_scope_ratio'] = eligible_count / max(float(per_token_jsd.numel()), 1.0)
        loss_stats['clamp_ratio_in_scope'] = clamp_count / max(eligible_count, 1.0)
        if self.gkd_jsd_clamp_scope != 'all' and labels is not None and valid_mask is not None:
            loss_stats['clamp_scope_eligible_count'] = eligible_count
            loss_stats['clamp_scope_sample_count'] = float(
                len(self._sample_entries(labels, valid_mask.bool(), sample_lengths)))
        return per_token_jsd, clamp_mask

    def _reduce_jsd_values(
        self,
        per_token_jsd: torch.Tensor,
        token_weights_masked: Optional[torch.Tensor],
        labels: Optional[torch.Tensor],
        valid_mask: Optional[torch.Tensor],
        num_valid: torch.Tensor,
    ) -> torch.Tensor:
        """Reduce flattened token-level JSD values to the scalar training loss."""
        args = self.args

        if self.gkd_per_sample_norm and labels is not None and valid_mask is not None and labels.dim() == 2:
            batch_size = labels.shape[0]
            sample_ids = torch.arange(batch_size, device=labels.device).unsqueeze(1).expand_as(labels)[valid_mask]

            if token_weights_masked is not None:
                token_denoms = token_weights_masked.float()
                token_values = per_token_jsd.float() * token_weights_masked.float()
            else:
                token_denoms = torch.ones_like(per_token_jsd, dtype=torch.float)
                token_values = per_token_jsd.float()

            sample_sums = torch.zeros(batch_size, dtype=torch.float32, device=per_token_jsd.device)
            sample_denoms = torch.zeros(batch_size, dtype=torch.float32, device=per_token_jsd.device)
            sample_sums.scatter_add_(0, sample_ids, token_values)
            sample_denoms.scatter_add_(0, sample_ids, token_denoms)

            if args.context_parallel_size > 1:
                torch.distributed.all_reduce(
                    sample_sums, op=torch.distributed.ReduceOp.SUM, group=mpu.get_context_parallel_group())
                torch.distributed.all_reduce(
                    sample_denoms, op=torch.distributed.ReduceOp.SUM, group=mpu.get_context_parallel_group())

            valid_samples = sample_denoms > 0
            if not valid_samples.any():
                return per_token_jsd.sum() * 0
            sample_means = sample_sums[valid_samples] / sample_denoms[valid_samples].clamp(min=1e-8)
            return sample_means.mean()

        if token_weights_masked is not None:
            total_loss = (per_token_jsd * token_weights_masked).sum()
        else:
            total_loss = per_token_jsd.sum()

        if args.context_parallel_size > 1:
            torch.distributed.all_reduce(
                total_loss, op=torch.distributed.ReduceOp.SUM, group=mpu.get_context_parallel_group())

        return total_loss / num_valid

    def generalized_jsd_loss(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        beta: float = 0.5,
        chunk_size: int = 512,
        teacher_topk_logprobs: Optional[torch.Tensor] = None,
        teacher_topk_indices: Optional[torch.Tensor] = None,
        teacher_probe_logprobs: Optional[torch.Tensor] = None,
        teacher_probe_token_ids: Optional[torch.Tensor] = None,
        teacher_placebo_logprobs: Optional[torch.Tensor] = None,
        teacher_placebo_token_ids: Optional[torch.Tensor] = None,
        student_topk_indices: Optional[torch.Tensor] = None,
        teacher_logprobs_on_student_topk: Optional[torch.Tensor] = None,
        token_weights: Optional[torch.Tensor] = None,
        teacher_tags: Optional[List[str]] = None,
        diag_labels_list: Optional[List[List[int]]] = None,
        diag_sample_lengths: Optional[List[int]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute JSD loss with support for loss optimization methods.

        Returns:
            (loss, loss_stats) where loss_stats contains clamp/entropy metrics for logging.
        """
        args = self.args
        loss_stats = {}

        if labels is not None:
            mask = labels != -100
            local_num_valid = mask.sum()
        else:
            mask = None
            local_num_valid = torch.tensor(
                student_logits.shape[0] * student_logits.shape[1], dtype=torch.long, device=student_logits.device)

        if labels is not None:
            self._add_decision_boundary_stats(
                loss_stats, student_logits, labels, teacher_tags, sample_lengths=diag_sample_lengths)
            self._add_signed_toolcall_pressure_stats(
                loss_stats,
                student_logits,
                teacher_logits,
                teacher_topk_logprobs,
                teacher_topk_indices,
                teacher_probe_logprobs,
                teacher_probe_token_ids,
                labels,
                teacher_tags,
                sample_lengths=diag_sample_lengths,
            )

        # Compute effective num_valid (weighted if token_weights)
        if token_weights is not None and mask is not None:
            weighted_mask = mask.float() * token_weights
            num_valid = weighted_mask.sum()
        else:
            num_valid = local_num_valid.float()

        # All-reduce num_valid across CP group
        if args.context_parallel_size > 1:
            torch.distributed.all_reduce(
                num_valid, op=torch.distributed.ReduceOp.SUM, group=mpu.get_context_parallel_group())

        if num_valid == 0:
            return (student_logits.sum() * 0).reshape(()), loss_stats

        # Top-k mode
        if teacher_topk_logprobs is not None and teacher_topk_indices is not None:
            if mask is None:
                mask = torch.ones(student_logits.shape[:2], dtype=torch.bool, device=student_logits.device)
            injection_mask = None
            injection_logprobs = None
            injection_token_id = None
            injection_forward_token_id = None
            injection_eligible_count = 0
            entry_injection_enabled = self.gkd_response_entry_tool_support_injection
            all_position_injection_enabled = getattr(
                self, 'gkd_response_all_position_tool_support_injection', False)
            placebo_enabled = getattr(
                self, 'gkd_response_all_position_probability_matched_placebo', False)
            identity_rerouted_enabled = getattr(
                self, 'gkd_response_all_position_identity_rerouted_gradient', False)
            candidate_logprobs = None
            candidate_anchor_logprobs = None
            if (
                entry_injection_enabled
                or all_position_injection_enabled
                or placebo_enabled
                or identity_rerouted_enabled
            ):
                if labels is None:
                    raise RuntimeError('Response support injection requires token labels.')
                if placebo_enabled or identity_rerouted_enabled:
                    (
                        injection_mask,
                        candidate_logprobs,
                        injection_token_id,
                        candidate_anchor_logprobs,
                    ) = self._build_response_all_position_probability_matched_placebo(
                        labels,
                        teacher_tags,
                        teacher_topk_indices,
                        teacher_probe_logprobs,
                        teacher_probe_token_ids,
                        teacher_placebo_logprobs,
                        teacher_placebo_token_ids,
                        sample_lengths=diag_sample_lengths,
                    )
                    if identity_rerouted_enabled:
                        tool_id, _ = self._get_decision_token_ids()
                        if tool_id is None:
                            raise RuntimeError(
                                'Could not resolve tool-entry token for identity rerouting.')
                        injection_logprobs = candidate_anchor_logprobs
                        injection_forward_token_id = int(tool_id)
                    else:
                        injection_logprobs = candidate_logprobs
                else:
                    builder = (
                        self._build_response_entry_support_injection
                        if entry_injection_enabled else self._build_response_all_position_support_injection)
                    injection_mask, injection_logprobs, injection_token_id = builder(
                        labels,
                        teacher_tags,
                        teacher_topk_indices,
                        teacher_probe_logprobs,
                        teacher_probe_token_ids,
                        sample_lengths=diag_sample_lengths,
                    )
                injection_eligible_count = sum(
                    1 if entry_injection_enabled else int(valid_positions.numel())
                    for sample_idx, _, valid_positions in self._sample_entries(
                        labels, mask, diag_sample_lengths)
                    if valid_positions.numel() > 0
                    and teacher_tags is not None
                    and sample_idx < len(teacher_tags)
                    and teacher_tags[sample_idx] == 'response'
                )
            total_loss, topk_stats = self._jsd_topk(
                student_logits, teacher_topk_logprobs, teacher_topk_indices, mask, beta, token_weights,
                labels=labels,
                teacher_tags=teacher_tags,
                num_valid=num_valid,
                diag_labels_list=diag_labels_list,
                diag_sample_lengths=diag_sample_lengths,
                support_injection_mask=injection_mask,
                support_injection_logprobs=injection_logprobs,
                support_injection_token_id=injection_token_id,
                support_injection_forward_token_id=injection_forward_token_id,
                student_topk_indices=student_topk_indices,
                teacher_logprobs_on_student_topk=teacher_logprobs_on_student_topk)
            if injection_mask is not None:
                injection_count = int(injection_mask.sum().item())
                if identity_rerouted_enabled:
                    prefix = 'identity_rerouted_gradient'
                elif placebo_enabled:
                    prefix = 'placebo_injection'
                else:
                    prefix = 'support_injection'
                topk_stats[f'{prefix}_count'] = float(injection_count)
                topk_stats[f'{prefix}_eligible_count'] = float(injection_eligible_count)
                topk_stats[f'{prefix}_rate'] = (
                    injection_count / injection_eligible_count if injection_eligible_count else 0.0)
                if (placebo_enabled or identity_rerouted_enabled) and injection_count:
                    active_candidate_ids = injection_token_id[injection_mask]
                    candidate_prefix = (
                        'identity_rerouted_gradient'
                        if identity_rerouted_enabled else 'placebo'
                    )
                    topk_stats[f'{candidate_prefix}_unique_token_count'] = float(
                        torch.unique(active_candidate_ids).numel())
                    topk_stats[f'{candidate_prefix}_teacher_logprob_abs_delta'] = float(
                        (candidate_logprobs[injection_mask] -
                         candidate_anchor_logprobs[injection_mask]).abs().mean().item())
            loss_stats.update(topk_stats)
            return total_loss, loss_stats

        # Full vocabulary mode
        student_logits, teacher_logits = self._align_vocab_size(student_logits, teacher_logits)

        if mask is not None:
            student_logits_masked = student_logits[mask]
            teacher_logits_masked = teacher_logits[mask]
            token_weights_masked = token_weights[mask] if token_weights is not None else None
        else:
            student_logits_masked = student_logits.view(-1, student_logits.size(-1))
            teacher_logits_masked = teacher_logits.view(-1, teacher_logits.size(-1))
            token_weights_masked = token_weights.view(-1) if token_weights is not None else None
        del student_logits, teacher_logits
        student_logits_masked.div_(self.temperature)
        teacher_logits_masked.div_(self.temperature)

        local_num_valid_int = local_num_valid.item()
        total_loss = student_logits_masked.new_zeros(())

        diag_active = labels is not None and self._should_store_diagnostics(labels)

        # Collect per-token JSD for clamp/entropy operations
        all_per_token_jsd = []
        all_teacher_entropy = [] if self.gkd_entropy_normalization or diag_active else None

        if beta != 0 and beta != 1:
            beta_t = torch.tensor(beta, dtype=student_logits_masked.dtype, device=student_logits_masked.device)
            log_beta = torch.log(beta_t)
            log_1_minus_beta = torch.log1p(-beta_t)
        else:
            beta_t = log_beta = log_1_minus_beta = None

        for start_idx in range(0, local_num_valid_int, chunk_size):
            end_idx = min(start_idx + chunk_size, local_num_valid_int)
            s_chunk = student_logits_masked[start_idx:end_idx]
            t_chunk = teacher_logits_masked[start_idx:end_idx]

            s_log_probs = vocab_parallel_log_softmax(s_chunk)
            t_log_probs = vocab_parallel_log_softmax(t_chunk)

            # Compute teacher entropy if needed
            if all_teacher_entropy is not None:
                t_probs = torch.exp(t_log_probs)
                chunk_entropy = -(t_probs * t_log_probs).sum(dim=-1)  # [chunk_size]
                all_teacher_entropy.append(chunk_entropy.detach())

            del s_chunk, t_chunk

            if beta == 0:
                jsd_chunk = vocab_parallel_kl_div(s_log_probs, t_log_probs)
            elif beta == 1:
                jsd_chunk = vocab_parallel_kl_div(t_log_probs, s_log_probs)
            else:
                mixture_log_probs = torch.logsumexp(
                    torch.stack([s_log_probs + log_1_minus_beta, t_log_probs + log_beta]),
                    dim=0,
                )
                kl_teacher = vocab_parallel_kl_div(mixture_log_probs, t_log_probs)
                kl_student = vocab_parallel_kl_div(mixture_log_probs, s_log_probs)
                del mixture_log_probs
                jsd_chunk = beta_t * kl_teacher + (1 - beta_t) * kl_student
                del kl_teacher, kl_student

            all_per_token_jsd.append(jsd_chunk)
            del s_log_probs, t_log_probs

        del student_logits_masked, teacher_logits_masked

        # Concatenate all per-token JSD values
        per_token_jsd = torch.cat(all_per_token_jsd)  # [local_num_valid]
        raw_per_token_jsd = per_token_jsd.detach().clone() if diag_active else None

        if labels is not None:
            valid_mask = mask if mask is not None else torch.ones(labels.shape, dtype=torch.bool, device=labels.device)
            self._add_teacher_contribution_stats(
                loss_stats,
                labels,
                valid_mask,
                per_token_jsd,
                teacher_tags,
                prefix='raw_',
                emit_clamp_stats=False,
                sample_lengths=diag_sample_lengths,
            )
            self._add_localized_jsd_stats(
                loss_stats,
                labels,
                valid_mask,
                per_token_jsd,
                teacher_tags,
                prefix='raw_',
                sample_lengths=diag_sample_lengths,
            )

        # Apply loss modifiers on per-token JSD
        # 1. Entropy normalization
        if all_teacher_entropy is not None:
            teacher_entropy = torch.cat(all_teacher_entropy)  # [local_num_valid]
            if self.gkd_entropy_normalization:
                mean_entropy = teacher_entropy.mean()
                if args.context_parallel_size > 1:
                    entropy_stats = torch.stack([teacher_entropy.sum(), torch.tensor(
                        float(local_num_valid_int), device=mean_entropy.device)])
                    torch.distributed.all_reduce(
                        entropy_stats, op=torch.distributed.ReduceOp.SUM, group=mpu.get_context_parallel_group())
                    mean_entropy = entropy_stats[0] / entropy_stats[1]
                entropy_weights = (teacher_entropy / (mean_entropy + 1e-8)).clamp(min=0.1)
                per_token_jsd = per_token_jsd * entropy_weights
                del entropy_weights
        else:
            teacher_entropy = None

        # 2. Global Reweighting (batch-relative JSD reweighting)
        clamp_mask = None
        if self.gkd_jsd_global_reweight:
            per_token_jsd = self._apply_global_reweighting(per_token_jsd, loss_stats)

        # 3. Soft Clamp (dynamic compression)
        if self.gkd_jsd_clamp_factor is not None:
            valid_mask = mask if mask is not None else None
            per_token_jsd, clamp_mask = self._apply_soft_clamp(
                per_token_jsd,
                loss_stats,
                labels,
                valid_mask,
                local_num_valid_int,
                sample_lengths=diag_sample_lengths,
            )

        # 4. Hard Clip (fixed threshold, gradient zeroed)
        if self.gkd_jsd_hard_clip is not None:
            tau = self.gkd_jsd_hard_clip
            clamp_mask = per_token_jsd.detach() > tau
            per_token_jsd = torch.min(per_token_jsd, torch.tensor(tau, device=per_token_jsd.device))
            loss_stats['clamp_ratio'] = clamp_mask.float().mean().item()

        if labels is not None:
            valid_mask = mask if mask is not None else torch.ones(labels.shape, dtype=torch.bool, device=labels.device)
            self._add_teacher_contribution_stats(
                loss_stats,
                labels,
                valid_mask,
                per_token_jsd,
                teacher_tags,
                clamp_mask,
                sample_lengths=diag_sample_lengths,
            )
            self._add_localized_jsd_stats(
                loss_stats,
                labels,
                valid_mask,
                per_token_jsd,
                teacher_tags,
                sample_lengths=diag_sample_lengths,
            )
            self._maybe_store_token_diagnostics(
                labels,
                valid_mask,
                per_token_jsd,
                clamp_mask,
                raw_per_token_jsd=raw_per_token_jsd,
                teacher_entropy=teacher_entropy,
                diag_labels_list=diag_labels_list,
                diag_sample_lengths=diag_sample_lengths,
            )

        total_loss = self._reduce_jsd_values(per_token_jsd, token_weights_masked, labels, mask, num_valid)

        if teacher_entropy is not None:
            del teacher_entropy
        del per_token_jsd

        return total_loss, loss_stats

    def _vocab_parallel_topk(self, logits: torch.Tensor, k: int) -> tuple:
        """Select global top-k from vocab-parallel sharded logits.

        When TP == 1, this is a plain torch.topk.
        When TP > 1, each rank holds a partition. We select local top-k on each
        rank, all-gather them, pick the global top-k, and return global indices
        (in the full vocab space) with corresponding logits.

        Returns:
            (topk_values, topk_indices) with global vocab indices.
        """
        tp_size = mpu.get_tensor_model_parallel_world_size()
        if tp_size == 1:
            return torch.topk(logits, k=k, dim=-1)

        tp_rank = mpu.get_tensor_model_parallel_rank()
        tp_group = mpu.get_tensor_model_parallel_group()
        partition_vocab_size = logits.shape[-1]

        local_topk_vals, local_topk_ids = torch.topk(logits, k=k, dim=-1)
        # Convert local indices to global vocab space
        local_topk_ids = local_topk_ids + tp_rank * partition_vocab_size

        # All-gather across TP ranks: each rank contributes k candidates
        gathered_vals = [torch.empty_like(local_topk_vals) for _ in range(tp_size)]
        gathered_ids = [torch.empty_like(local_topk_ids) for _ in range(tp_size)]
        torch.distributed.all_gather(gathered_vals, local_topk_vals, group=tp_group)
        torch.distributed.all_gather(gathered_ids, local_topk_ids, group=tp_group)

        # Concatenate: [..., tp_size * k] then pick global top-k
        all_vals = torch.cat(gathered_vals, dim=-1)
        all_ids = torch.cat(gathered_ids, dim=-1)
        global_topk_vals, sel = torch.topk(all_vals, k=k, dim=-1)
        global_topk_ids = torch.gather(all_ids, dim=-1, index=sel)

        return global_topk_vals, global_topk_ids

    def _tp_gather_topk(self, logits: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        """Gather logits at top-k indices with TP-aware vocab partitioning.

        When TP > 1, indices are global vocab IDs. Each rank gathers within its
        local partition (filling out-of-range positions with -inf) and all-reduces
        via MAX so every rank gets the correct value.

        When TP == 1, this is a plain torch.gather.
        """
        tp_size = mpu.get_tensor_model_parallel_world_size()
        if tp_size == 1:
            return torch.gather(logits, dim=-1, index=indices)

        tp_rank = mpu.get_tensor_model_parallel_rank()
        partition_vocab_size = logits.shape[-1]
        vocab_start = tp_rank * partition_vocab_size

        in_range = (indices >= vocab_start) & (indices < vocab_start + partition_vocab_size)
        local_indices = (indices - vocab_start).clamp(0, partition_vocab_size - 1)
        gathered = torch.gather(logits, dim=-1, index=local_indices)
        gathered = gathered.masked_fill(~in_range, float('-inf'))

        gathered_for_reduce = gathered.detach()
        torch.distributed.all_reduce(
            gathered_for_reduce, op=torch.distributed.ReduceOp.MAX, group=mpu.get_tensor_model_parallel_group())
        return torch.where(in_range, gathered, gathered_for_reduce)

    def _build_teacher_student_union_support(
        self,
        student_logits: torch.Tensor,
        teacher_topk_logprobs: torch.Tensor,
        teacher_topk_indices: torch.Tensor,
        student_topk_indices: torch.Tensor,
        teacher_logprobs_on_student_topk: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Build a deduplicated fixed-width teacher-top-k union student-top-k support."""
        if teacher_topk_logprobs.shape != teacher_topk_indices.shape:
            raise RuntimeError('Teacher top-k logprobs and indices must have identical shapes.')
        if student_topk_indices.shape != teacher_logprobs_on_student_topk.shape:
            raise RuntimeError(
                'Student top-k indices and teacher probe logprobs must have identical shapes.')
        if teacher_topk_indices.shape[:-1] != student_topk_indices.shape[:-1]:
            raise RuntimeError(
                'Teacher and student top-k supports must align on batch and sequence dimensions.')

        teacher_valid = torch.isfinite(teacher_topk_logprobs)
        student_probe_valid = torch.isfinite(teacher_logprobs_on_student_topk)
        duplicate = (
            student_topk_indices.unsqueeze(-1) == teacher_topk_indices.unsqueeze(-2)
        ) & teacher_valid.unsqueeze(-2)
        student_extra_valid = student_probe_valid & ~duplicate.any(dim=-1)

        union_indices = torch.cat((teacher_topk_indices, student_topk_indices), dim=-1)
        union_teacher_logprobs = torch.cat(
            (teacher_topk_logprobs, teacher_logprobs_on_student_topk), dim=-1)
        union_valid = torch.cat((teacher_valid, student_extra_valid), dim=-1)
        union_student_logits = self._tp_gather_topk(student_logits, union_indices)
        union_student_logits = union_student_logits.masked_fill(~union_valid, float('-inf'))
        union_teacher_logprobs = union_teacher_logprobs.masked_fill(~union_valid, float('-inf'))

        diagnostics = {
            'teacher_valid': teacher_valid,
            'student_probe_valid': student_probe_valid,
            'student_extra_valid': student_extra_valid,
            'union_valid': union_valid,
        }
        return union_student_logits, union_teacher_logprobs, union_valid, diagnostics

    def _jsd_topk(
        self,
        student_logits,
        teacher_topk_logprobs,
        teacher_topk_indices,
        mask,
        beta,
        token_weights=None,
        labels=None,
        teacher_tags=None,
        num_valid=None,
        diag_labels_list: Optional[List[List[int]]] = None,
        diag_sample_lengths: Optional[List[int]] = None,
        support_injection_mask: Optional[torch.Tensor] = None,
        support_injection_logprobs: Optional[torch.Tensor] = None,
        support_injection_token_id: Optional[Union[int, torch.Tensor]] = None,
        support_injection_forward_token_id: Optional[int] = None,
        student_topk_indices: Optional[torch.Tensor] = None,
        teacher_logprobs_on_student_topk: Optional[torch.Tensor] = None,
    ):
        """Compute JSD on teacher's top-k distribution with loss modifier support.

        Returns (total_loss_sum, loss_stats_dict).
        """
        loss_stats = {}

        union_enabled = student_topk_indices is not None or teacher_logprobs_on_student_topk is not None
        union_valid = None
        union_diagnostics = None
        if union_enabled:
            if student_topk_indices is None or teacher_logprobs_on_student_topk is None:
                raise RuntimeError('Incomplete teacher/student union support inputs.')
            if support_injection_mask is not None:
                raise RuntimeError('Teacher/student union support cannot be combined with support injection.')
            (
                s_topk,
                teacher_topk_logprobs,
                union_valid,
                union_diagnostics,
            ) = self._build_teacher_student_union_support(
                student_logits,
                teacher_topk_logprobs,
                teacher_topk_indices,
                student_topk_indices,
                teacher_logprobs_on_student_topk,
            )
        elif support_injection_mask is not None:
            if support_injection_logprobs is None or support_injection_token_id is None:
                raise RuntimeError('Incomplete response-entry support injection inputs.')
            s_topk, teacher_topk_logprobs = self._gather_topk_with_support_injection(
                student_logits,
                teacher_topk_logprobs,
                teacher_topk_indices,
                support_injection_mask,
                support_injection_logprobs,
                support_injection_token_id,
                support_injection_forward_token_id,
            )
        else:
            s_topk = self._tp_gather_topk(student_logits, teacher_topk_indices)
        # NaN fix: float32 + clamp for numerical stability (9B models)
        s_topk = s_topk.float() / self.temperature
        t_topk = teacher_topk_logprobs.float() / self.temperature
        teacher_available = torch.isfinite(teacher_topk_logprobs).any(dim=-1)
        s_topk = s_topk.clamp(min=-30000, max=30000)
        t_topk = t_topk.clamp(min=-30000, max=30000)
        if union_valid is not None:
            s_topk = s_topk.masked_fill(~union_valid, -30000.0)
            t_topk = t_topk.masked_fill(~union_valid, -30000.0)

        s_topk_masked = s_topk[mask]
        t_topk_masked = t_topk[mask]
        teacher_available_masked = teacher_available[mask]
        token_weights_masked = token_weights[mask] if token_weights is not None else None

        if s_topk_masked.numel() == 0:
            return student_logits.new_zeros(()), loss_stats

        if union_diagnostics is not None:
            active = mask & teacher_available
            union_sizes = union_diagnostics['union_valid'].sum(dim=-1)[active].float()
            teacher_sizes = union_diagnostics['teacher_valid'].sum(dim=-1)[active].float()
            student_probe_sizes = union_diagnostics['student_probe_valid'].sum(dim=-1)[active].float()
            extra_sizes = union_diagnostics['student_extra_valid'].sum(dim=-1)[active].float()
            if union_sizes.numel() > 0:
                overlap_sizes = student_probe_sizes - extra_sizes
                union_teacher_mass = torch.exp(
                    teacher_topk_logprobs.masked_fill(~union_valid, float('-inf'))
                ).sum(dim=-1)[active]
                loss_stats.update({
                    'union_support_size_mean': union_sizes.mean().item(),
                    'union_support_size_p50': torch.quantile(union_sizes, 0.5).item(),
                    'union_support_size_p90': torch.quantile(union_sizes, 0.9).item(),
                    'union_teacher_support_size_mean': teacher_sizes.mean().item(),
                    'union_student_extra_count_mean': extra_sizes.mean().item(),
                    'union_student_overlap_count_mean': overlap_sizes.mean().item(),
                    'union_student_extra_rate': (
                        extra_sizes.sum() / student_probe_sizes.sum().clamp(min=1.0)
                    ).item(),
                    'union_teacher_mass_mean': union_teacher_mass.mean().item(),
                })

        t_log_p = F.log_softmax(t_topk_masked, dim=-1)
        s_log_p = F.log_softmax(s_topk_masked, dim=-1)
        t_p = torch.exp(t_log_p)
        teacher_entropy = -(t_p * t_log_p).sum(dim=-1)  # [num_valid]

        if beta == 0:
            jsd = (t_p * (t_log_p - s_log_p)).sum(dim=-1)
        elif beta == 1:
            s_p = torch.exp(s_log_p)
            jsd = (s_p * (s_log_p - t_log_p)).sum(dim=-1)
        else:
            s_p = torch.exp(s_log_p)
            m_p = beta * t_p + (1 - beta) * s_p
            m_log_p = torch.log(m_p.clamp(min=1e-30))
            jsd = beta * (t_p * (t_log_p - m_log_p)).sum(-1) + (1 - beta) * (s_p * (s_log_p - m_log_p)).sum(-1)

        if labels is not None:
            self._add_teacher_contribution_stats(
                loss_stats,
                labels,
                mask,
                jsd,
                teacher_tags,
                prefix='raw_',
                emit_clamp_stats=False,
                sample_lengths=diag_sample_lengths,
            )
            self._add_localized_jsd_stats(
                loss_stats,
                labels,
                mask,
                jsd,
                teacher_tags,
                prefix='raw_',
                sample_lengths=diag_sample_lengths,
            )
        raw_jsd = jsd.detach().clone() if labels is not None and self._should_store_diagnostics(labels) else None

        # Entropy normalization (top-k approximation)
        if self.gkd_entropy_normalization:
            mean_entropy = teacher_entropy.mean()
            entropy_weights = (teacher_entropy / (mean_entropy + 1e-8)).clamp(min=0.1)
            jsd = jsd * entropy_weights

        # Global Reweighting
        clamp_mask = None
        if self.gkd_jsd_global_reweight:
            jsd = self._apply_global_reweighting(jsd, loss_stats)

        # Soft Clamp
        if self.gkd_jsd_clamp_factor is not None:
            jsd, clamp_mask = self._apply_soft_clamp(
                jsd,
                loss_stats,
                labels,
                mask,
                int(jsd.numel()),
                sample_lengths=diag_sample_lengths,
            )

        # Hard Clip
        if self.gkd_jsd_hard_clip is not None:
            clamp_mask = jsd.detach() > self.gkd_jsd_hard_clip
            jsd = torch.min(jsd, torch.tensor(self.gkd_jsd_hard_clip, device=jsd.device))
            loss_stats['clamp_ratio'] = clamp_mask.float().mean().item()

        if labels is not None:
            self._add_teacher_contribution_stats(
                loss_stats,
                labels,
                mask,
                jsd,
                teacher_tags,
                clamp_mask,
                sample_lengths=diag_sample_lengths,
            )
            self._add_localized_jsd_stats(
                loss_stats,
                labels,
                mask,
                jsd,
                teacher_tags,
                sample_lengths=diag_sample_lengths,
            )
            self._maybe_store_token_diagnostics(
                labels,
                mask,
                jsd,
                clamp_mask,
                raw_per_token_jsd=raw_jsd,
                teacher_entropy=teacher_entropy,
                teacher_entropy_mask=teacher_available_masked,
                diag_labels_list=diag_labels_list,
                diag_sample_lengths=diag_sample_lengths,
            )

        total_loss = self._reduce_jsd_values(jsd, token_weights_masked, labels, mask, num_valid)

        return total_loss, loss_stats

    def loss_func(self,
                  output_tensor: torch.Tensor,
                  *,
                  labels: torch.Tensor,
                  teacher_output: TeacherOutput,
                  data_source: DataSource = DataSource.DATASET,
                  teacher_tags: Optional[List[str]] = None,
                  diag_labels_list: Optional[List[List[int]]] = None,
                  diag_sample_lengths: Optional[List[int]] = None):
        """Compute GKD loss (JSD + optional SFT loss) with loss optimization support."""
        student_logits = output_tensor
        teacher_output.validate()
        self._last_diag_per_token_jsd = None
        self._last_diag_per_token_clamped = None
        self._last_diag_sample_stats = None

        # Build token weights from teacher_loss_weights config
        token_weights = self._build_token_weights(labels, teacher_tags, sample_lengths=diag_sample_lengths)

        opsd_teacher_labels = teacher_output.opsd_teacher_labels
        if opsd_teacher_labels is not None:
            student_mask = labels != -100
            teacher_mask = opsd_teacher_labels != -100
            assert student_mask.sum() == teacher_mask.sum(), (
                f'OPSD label count mismatch: student={student_mask.sum().item()}, '
                f'teacher={teacher_mask.sum().item()}. '
                'Student and teacher must share the same response tokens.')
            s_logits = student_logits[student_mask][None]
            if teacher_output.is_topk_mode:
                t_logits = None
                topk_logprobs = teacher_output.topk_logprobs[teacher_mask][None]
                topk_indices = teacher_output.topk_indices[teacher_mask][None]
            else:
                t_logits = teacher_output.full_logits[teacher_mask][None]
                topk_logprobs = None
                topk_indices = None
            # OPSD mode: no per-token weights (mask already handles alignment)
            jsd_loss, jsd_stats = self.generalized_jsd_loss(
                student_logits=s_logits,
                teacher_logits=t_logits,
                beta=self.beta,
                teacher_topk_logprobs=topk_logprobs,
                teacher_topk_indices=topk_indices,
                teacher_probe_logprobs=teacher_output.probe_logprobs,
                teacher_probe_token_ids=teacher_output.probe_token_ids,
                teacher_placebo_logprobs=teacher_output.placebo_logprobs,
                teacher_placebo_token_ids=teacher_output.placebo_token_ids,
                student_topk_indices=teacher_output.student_topk_indices,
                teacher_logprobs_on_student_topk=teacher_output.teacher_logprobs_on_student_topk,
            )
        else:
            jsd_loss, jsd_stats = self.generalized_jsd_loss(
                student_logits=student_logits,
                teacher_logits=teacher_output.full_logits,
                labels=labels,
                beta=self.beta,
                teacher_topk_logprobs=teacher_output.topk_logprobs,
                teacher_topk_indices=teacher_output.topk_indices,
                teacher_probe_logprobs=teacher_output.probe_logprobs,
                teacher_probe_token_ids=teacher_output.probe_token_ids,
                teacher_placebo_logprobs=teacher_output.placebo_logprobs,
                teacher_placebo_token_ids=teacher_output.placebo_token_ids,
                student_topk_indices=teacher_output.student_topk_indices,
                teacher_logprobs_on_student_topk=teacher_output.teacher_logprobs_on_student_topk,
                token_weights=token_weights,
                teacher_tags=teacher_tags,
                diag_labels_list=diag_labels_list,
                diag_sample_lengths=diag_sample_lengths,
            )

        # Uncertainty weighting (Kendall multi-task)
        if self.gkd_uncertainty_weighting and teacher_tags is not None:
            tag_masks = self._build_tag_masks(labels, teacher_tags, sample_lengths=diag_sample_lengths)
            if tag_masks:
                loss = student_logits.new_zeros(())
                for tag in self._uncertainty_tags:
                    tag_mask = tag_masks.get(tag)
                    if tag_mask is None or not tag_mask.any():
                        continue
                    # Compute per-tag JSD (re-use the same method with masked labels)
                    tag_labels = labels.clone()
                    tag_labels[~tag_mask] = -100
                    tag_jsd, _ = self.generalized_jsd_loss(
                        student_logits=student_logits,
                        teacher_logits=teacher_output.full_logits,
                        labels=tag_labels,
                        beta=self.beta,
                        teacher_topk_logprobs=teacher_output.topk_logprobs,
                        teacher_topk_indices=teacher_output.topk_indices,
                        teacher_probe_logprobs=teacher_output.probe_logprobs,
                        teacher_probe_token_ids=teacher_output.probe_token_ids,
                        teacher_placebo_logprobs=teacher_output.placebo_logprobs,
                        teacher_placebo_token_ids=teacher_output.placebo_token_ids,
                        student_topk_indices=teacher_output.student_topk_indices,
                        teacher_logprobs_on_student_topk=teacher_output.teacher_logprobs_on_student_topk,
                    )
                    log_sigma = self._uncertainty_log_sigmas[tag]
                    sigma_sq = torch.exp(2 * log_sigma)
                    loss = loss + tag_jsd / (2 * sigma_sq) + log_sigma
                    jsd_stats[f'jsd_loss/{tag}'] = tag_jsd.detach().item()
                    jsd_stats[f'uncertainty_sigma/{tag}'] = torch.exp(log_sigma).detach().item()
            else:
                loss = jsd_loss
        else:
            loss = jsd_loss

        # Explicit deployment-independent suppression control. Reuse exactly
        # the all-position support mask, but do not add the teacher coordinate
        # to the truncated JSD support.
        tool_penalty_weight = getattr(
            self, 'gkd_response_all_position_tool_logit_penalty', None)
        if tool_penalty_weight is not None:
            if opsd_teacher_labels is not None:
                raise RuntimeError(
                    'gkd_response_all_position_tool_logit_penalty is not supported '
                    'with OPSD teacher-response replacement.')
            if not teacher_output.is_topk_mode:
                raise RuntimeError('Tool logit penalty requires teacher top-k outputs.')
            penalty_mask, _, _ = self._build_response_all_position_support_injection(
                labels,
                teacher_tags,
                teacher_output.topk_indices,
                teacher_output.probe_logprobs,
                teacher_output.probe_token_ids,
                sample_lengths=diag_sample_lengths,
            )
            penalty_loss, penalty_stats = self._response_tool_probability_penalty(
                student_logits,
                penalty_mask,
                float(tool_penalty_weight),
            )
            loss = loss + penalty_loss
            jsd_stats.update(penalty_stats)

        # Add SFT loss if enabled (skip for student-generated responses)
        sft_loss = None
        if self.sft_alpha > 0 and data_source != DataSource.STUDENT:
            args = self.args
            logits_sbv = student_logits.transpose(0, 1).contiguous()
            model = self.unwrapped_models[0]
            if hasattr(model, 'language_model'):
                model = model.language_model
            per_token_loss = model.compute_language_model_loss(labels, logits_sbv)
            loss_mask = labels != -100
            sft_loss_sum = (per_token_loss * loss_mask).sum()
            sft_loss_count = loss_mask.sum().float()

            if args.context_parallel_size > 1:
                sft_stats = torch.stack([sft_loss_sum, sft_loss_count])
                torch.distributed.all_reduce(
                    sft_stats, op=torch.distributed.ReduceOp.SUM, group=mpu.get_context_parallel_group())
                sft_loss_sum, sft_loss_count = sft_stats[0], sft_stats[1]

            sft_loss = sft_loss_sum / sft_loss_count
            loss = loss + self.sft_alpha * sft_loss

        metric = {'loss': loss.detach().clone()}
        if sft_loss is not None:
            metric['jsd_loss'] = jsd_loss.detach().clone()
            metric['sft_loss'] = sft_loss.detach().clone()
        # Add clamp/loss stats to metrics for logging
        for k, v in jsd_stats.items():
            metric[k] = torch.tensor(v, device=loss.device) if not isinstance(v, torch.Tensor) else v.detach().clone()
        metric = self._all_reduce_metric(metric)

        # Monitoring & diagnostics (after loss computation, with @torch.no_grad inside)
        if self.gkd_monitoring and opsd_teacher_labels is None:
            mask = labels != -100
            mon_metrics = self._compute_monitoring_metrics(
                student_logits, teacher_output.topk_logprobs, teacher_output.topk_indices, mask, data_source,
                labels=labels, teacher_tags=teacher_tags, sample_lengths=diag_sample_lengths)
            self._accumulate_monitoring_metrics(mon_metrics)

        if self.gkd_diag_steps > 0 and opsd_teacher_labels is None:
            self._collect_diagnostics(
                student_logits, teacher_output.topk_logprobs, teacher_output.topk_indices,
                labels, data_source, teacher_tags=teacher_tags,
                per_token_jsd=self._last_diag_per_token_jsd,
                per_token_clamped=self._last_diag_per_token_clamped,
                sample_stats=self._last_diag_sample_stats,
                diag_labels_list=diag_labels_list,
                diag_sample_lengths=diag_sample_lengths)

        loss = loss / mpu.get_context_parallel_world_size()

        return loss, metric

    def forward_step(self, data_iterator, model):
        unwrapped_model = model.module.module
        input_tensor = unwrapped_model.get_input_tensor()
        vp_stage = unwrapped_model.vp_stage

        data = next(data_iterator)
        data_source = data.pop('data_source', DataSource.DATASET)
        teacher_output = data.pop('teacher_output', TeacherOutput())
        teacher_tags = data.pop('_teacher_tags', None)
        data.pop('_gkd_input_ids_list', None)
        diag_labels_list = data.pop('_gkd_labels_list', None)
        diag_sample_lengths = data.pop('_gkd_sample_lengths', None)
        data.pop('_gkd_student_topk_indices', None)
        data.pop('opsd_teacher_batch', None)
        data = self._prepare_batch(data, vp_stage)

        data.pop('loss_scale', None)
        labels = data.pop('labels', None)

        if input_tensor is not None:
            unwrapped_model.set_input_tensor(input_tensor)
        student_output = model(**data)

        return student_output, partial(
            self.loss_func,
            labels=labels,
            teacher_output=teacher_output,
            data_source=data_source,
            teacher_tags=teacher_tags,
            diag_labels_list=diag_labels_list,
            diag_sample_lengths=diag_sample_lengths,
        )

    def train_step(self, train_data_iterator):
        """Override to add step profiling around forward_backward and optimizer."""
        from swift.rlhf_trainers.utils import step_profiling_context, flush_step_profiling
        from ..utils import logical_and_across_model_parallel_group, reduce_max_stat_across_model_parallel_group

        args = self.args
        forward_backward_func = get_forward_backward_func()
        for m in self.wrapped_models:
            m.zero_grad_buffer()
        self.optimizer.zero_grad()

        data_iterator = self._replace_data_iterator(train_data_iterator)
        self._monitoring_accumulator = {}

        with step_profiling_context(self, 'forward_backward'):
            metrics = forward_backward_func(
                forward_step_func=self.forward_step,
                data_iterator=data_iterator,
                model=self.wrapped_models,
                num_microbatches=args.num_microbatches,
                seq_length=args.seq_length,
                micro_batch_size=args.micro_batch_size,
                forward_only=False,
            )

        with step_profiling_context(self, 'optimizer_step'):
            update_successful, grad_norm, _ = self.optimizer.step()
            update_successful = logical_and_across_model_parallel_group(update_successful)
            grad_norm = reduce_max_stat_across_model_parallel_group(grad_norm)
            if update_successful:
                self.opt_param_scheduler.step(increment=args.global_batch_size)

            # Uncertainty weighting: update log_sigma parameters
            if self._uncertainty_optimizer is not None and update_successful:
                self._uncertainty_optimizer.step()
                self._uncertainty_optimizer.zero_grad()

        flush_step_profiling(self, step=self._step, output_dir=args.output_dir)
        self._flush_monitoring_metrics()

        # Reset diag counter for next step
        self._diag_sample_count = 0
        self._diag_tag_counts = {}
        self._diag_target_tags = None

        return metrics, grad_norm, update_successful

    def _log_callback(self, logs, n_steps):
        """Finalize derived GKD logging metrics after Megatron microbatch aggregation."""
        # Base aggregation averages scalar metrics over microbatches. Contribution
        # sums/counts are additive within a training step, so divide by logged
        # steps instead of microbatch count before converting tensors to floats.
        tag_pairs = self._metric_tag_pairs()
        tag_suffixes = [suffix for _, suffix in tag_pairs]
        additive_suffixes = []
        for suffix in tag_suffixes:
            additive_suffixes.extend([
                f'jsd_{suffix}_sum',
                f'grad_sq_sum_{suffix}',
                f'token_count_{suffix}',
                f'sample_count_{suffix}',
                f'clamp_count_{suffix}',
            ])
        localized_bases = ['mode_switch'] + [f'first{n}' for n in (1, 4, 8, 16, 32)]
        localized_tags = [''] + [f'_{suffix}' for suffix in tag_suffixes]
        for base in localized_bases:
            for tag_suffix in localized_tags:
                additive_suffixes.extend([
                    f'{base}{tag_suffix}_jsd_sum',
                    f'{base}{tag_suffix}_grad_sq_sum',
                    f'{base}{tag_suffix}_token_count',
                ])

        additive_keys = []
        for prefix in ('', 'raw_'):
            additive_keys.extend(f'{prefix}{suffix}' for suffix in additive_suffixes)

        decision_bases = [
            'decision_toolcall_prob',
            'decision_toolcall_logprob',
            'decision_other_logprob',
            'decision_response_start_logprob',
            'decision_toolcall_vs_other_margin',
            'decision_toolcall_vs_response_start_margin',
            'decision_toolcall_top1_rate',
            'signed_toolcall_pressure',
        ]
        for base in decision_bases:
            for suffix in ('', '_toolcall', '_response'):
                additive_keys.extend([f'{base}{suffix}_sum', f'{base}{suffix}_count'])
        additive_keys.extend([
            'support_injection_count',
            'support_injection_eligible_count',
            'placebo_injection_count',
            'placebo_injection_eligible_count',
            'identity_rerouted_gradient_count',
            'identity_rerouted_gradient_eligible_count',
            'tool_logit_penalty_active_count',
        ])

        for key in additive_keys:
            value = logs.get(key)
            if isinstance(value, torch.Tensor) and value.numel() == 2:
                logs[key] = torch.stack([value[0], value.new_tensor(float(max(n_steps, 1)))])

        super()._log_callback(logs, n_steps)

        eps = 1e-8
        injection_count = logs.get('support_injection_count')
        injection_eligible_count = logs.get('support_injection_eligible_count')
        if injection_count is not None and injection_eligible_count is not None:
            logs['support_injection_rate'] = (
                float(injection_count) / (float(injection_eligible_count) + eps))
        placebo_count = logs.get('placebo_injection_count')
        placebo_eligible_count = logs.get('placebo_injection_eligible_count')
        if placebo_count is not None and placebo_eligible_count is not None:
            logs['placebo_injection_rate'] = (
                float(placebo_count) / (float(placebo_eligible_count) + eps))
        identity_count = logs.get('identity_rerouted_gradient_count')
        identity_eligible_count = logs.get('identity_rerouted_gradient_eligible_count')
        if identity_count is not None and identity_eligible_count is not None:
            logs['identity_rerouted_gradient_rate'] = (
                float(identity_count) / (float(identity_eligible_count) + eps))

        for prefix in ('', 'raw_'):
            for suffix in tag_suffixes:
                grad_sq = logs.get(f'{prefix}grad_sq_sum_{suffix}')
                clamp_count = logs.get(f'{prefix}clamp_count_{suffix}')
                token_count = logs.get(f'{prefix}token_count_{suffix}')
                if grad_sq is not None:
                    logs[f'{prefix}grad_norm_{suffix}'] = math.sqrt(max(float(grad_sq), 0.0) + eps)
                if clamp_count is not None and token_count is not None:
                    logs[f'{prefix}clamp_ratio_{suffix}'] = float(clamp_count) / (float(token_count) + eps)

            if len(tag_suffixes) == 2:
                left, right = tag_suffixes
                left_sum = logs.get(f'{prefix}jsd_{left}_sum')
                right_sum = logs.get(f'{prefix}jsd_{right}_sum')
                if left_sum is not None and right_sum is not None:
                    ratio = float(left_sum) / (float(right_sum) + eps)
                    logs[f'{prefix}teacher_contribution_ratio_{left}_to_{right}'] = ratio
                    if (left, right) == ('toolcall', 'response'):
                        logs[f'{prefix}teacher_contribution_ratio'] = ratio

        for prefix in ('', 'raw_'):
            for base in localized_bases:
                for tag_suffix in localized_tags:
                    key_base = f'{prefix}{base}{tag_suffix}'
                    jsd_sum = logs.get(f'{key_base}_jsd_sum')
                    grad_sq = logs.get(f'{key_base}_grad_sq_sum')
                    count = logs.get(f'{key_base}_token_count')
                    if jsd_sum is not None and count is not None:
                        logs[f'{key_base}_jsd_mean'] = float(jsd_sum) / (float(count) + eps)
                    if grad_sq is not None:
                        logs[f'{key_base}_grad_norm'] = math.sqrt(max(float(grad_sq), 0.0) + eps)

                if len(tag_suffixes) == 2:
                    left, right = tag_suffixes
                    left_mean = logs.get(f'{prefix}{base}_{left}_jsd_mean')
                    right_mean = logs.get(f'{prefix}{base}_{right}_jsd_mean')
                    if left_mean is not None and right_mean is not None:
                        logs[f'{prefix}{base}_jsd_mean_ratio_{left}_{right}'] = (
                            float(left_mean) / (float(right_mean) + eps))

            total_jsd = logs.get(f'{prefix}jsd_toolcall_sum')
            mode_jsd = logs.get(f'{prefix}mode_switch_toolcall_jsd_sum')
            if total_jsd is not None and mode_jsd is not None:
                logs[f'{prefix}mode_switch_jsd_share_toolcall'] = float(mode_jsd) / (float(total_jsd) + eps)
            total_grad = logs.get(f'{prefix}grad_sq_sum_toolcall')
            mode_grad = logs.get(f'{prefix}mode_switch_toolcall_grad_sq_sum')
            if total_grad is not None and mode_grad is not None:
                logs[f'{prefix}mode_switch_grad_share_toolcall'] = math.sqrt(max(float(mode_grad), 0.0) + eps) / (
                    math.sqrt(max(float(total_grad), 0.0) + eps) + eps)

        for base in decision_bases:
            for suffix in ('', '_toolcall', '_response'):
                sum_key = f'{base}{suffix}_sum'
                count_key = f'{base}{suffix}_count'
                if sum_key in logs and count_key in logs:
                    logs[f'{base}{suffix}_mean'] = float(logs[sum_key]) / (float(logs[count_key]) + eps)

        self._add_cumulative_exposure_logs(logs)

    def _add_cumulative_exposure_logs(self, logs: Dict[str, float]) -> None:
        """Append cumulative exposure metrics based on already-aggregated step logs."""
        eps = 1e-8

        def _as_float(key: str) -> float:
            value = logs.get(key, 0.0)
            if isinstance(value, torch.Tensor):
                value = value.detach().float().item()
            try:
                value = float(value)
            except (TypeError, ValueError):
                value = 0.0
            return value if math.isfinite(value) else 0.0

        tag_suffixes = [suffix for _, suffix in self._metric_tag_pairs()]
        for suffix in tag_suffixes:
            sample_key = f'samples_{suffix}'
            token_key = f'tokens_{suffix}'
            self._cum_exposure_stats[sample_key] = (
                self._cum_exposure_stats.get(sample_key, 0.0) + _as_float(f'sample_count_{suffix}'))
            self._cum_exposure_stats[token_key] = (
                self._cum_exposure_stats.get(token_key, 0.0) + _as_float(f'token_count_{suffix}'))
            logs[f'cum_samples_{suffix}'] = self._cum_exposure_stats[sample_key]
            logs[f'cum_tokens_{suffix}'] = self._cum_exposure_stats[token_key]
            logs[f'cum_loss_tokens_{suffix}'] = self._cum_exposure_stats[token_key]

        if len(tag_suffixes) == 2:
            left, right = tag_suffixes
            logs[f'cum_sample_ratio_{left}_to_{right}'] = (
                self._cum_exposure_stats[f'samples_{left}']
                / (self._cum_exposure_stats[f'samples_{right}'] + eps))
            logs[f'cum_token_ratio_{left}_to_{right}'] = (
                self._cum_exposure_stats[f'tokens_{left}']
                / (self._cum_exposure_stats[f'tokens_{right}'] + eps))

        if not {'toolcall', 'response'}.issubset(tag_suffixes):
            return

        for suffix in ('toolcall', 'response'):
            for stat in ('sum', 'count'):
                key = f'signed_pressure_{suffix}_{stat}'
                self._cum_exposure_stats[key] = (
                    self._cum_exposure_stats.get(key, 0.0)
                    + _as_float(f'signed_toolcall_pressure_{suffix}_{stat}'))

        signed_tool_sum = self._cum_exposure_stats['signed_pressure_toolcall_sum']
        signed_resp_sum = self._cum_exposure_stats['signed_pressure_response_sum']
        signed_tool_count = self._cum_exposure_stats['signed_pressure_toolcall_count']
        signed_resp_count = self._cum_exposure_stats['signed_pressure_response_count']
        signed_net_sum = signed_tool_sum + signed_resp_sum
        signed_net_count = signed_tool_count + signed_resp_count

        logs['cum_signed_toolcall_pressure_toolcall'] = signed_tool_sum
        logs['cum_signed_toolcall_pressure_response'] = signed_resp_sum
        logs['cum_signed_toolcall_pressure_net'] = signed_net_sum
        logs['cum_signed_toolcall_pressure_mean_toolcall'] = signed_tool_sum / (signed_tool_count + eps)
        logs['cum_signed_toolcall_pressure_mean_response'] = signed_resp_sum / (signed_resp_count + eps)
        logs['cum_signed_toolcall_pressure_net_mean'] = signed_net_sum / (signed_net_count + eps)

    # ──────────────────────────────────────────────────────────────────────────
    # Monitoring & Diagnostics
    # ──────────────────────────────────────────────────────────────────────────

    def _compute_monitoring_metrics(
        self,
        student_logits: torch.Tensor,
        teacher_topk_logprobs: Optional[torch.Tensor],
        teacher_topk_indices: Optional[torch.Tensor],
        mask: torch.Tensor,
        data_source: DataSource,
        labels: Optional[torch.Tensor] = None,
        teacher_tags: Optional[List[str]] = None,
        sample_lengths: Optional[List[int]] = None,
    ) -> Dict[str, float]:
        """Compute distribution alignment monitoring metrics.

        Returns dict of metrics to write to monitoring_metrics.jsonl.
        """
        if not self.gkd_monitoring:
            return {}

        k = self.gkd_diag_topk
        metrics = {'step': int(self._step), 'data_source': data_source.value}

        with torch.no_grad():
            # Get student top-k at masked positions
            s_masked = student_logits[mask]  # [N, vocab_local]
            if s_masked.numel() == 0:
                return metrics
            metrics['_num_tokens'] = int(s_masked.shape[0])

            # Student top-k (global vocab)
            s_topk_vals, s_topk_ids = self._vocab_parallel_topk(s_masked.unsqueeze(0), k=k)
            s_topk_vals = s_topk_vals.squeeze(0)  # [N, k]
            s_topk_ids = s_topk_ids.squeeze(0)  # [N, k]

            if teacher_topk_indices is not None:
                t_topk_ids = teacher_topk_indices[mask][:, :k]  # [N, k]
                t_topk_lp = teacher_topk_logprobs[mask][:, :k]  # [N, k]
            else:
                return metrics
            t_topk_finite = torch.isfinite(t_topk_lp)
            valid_teacher_rows = t_topk_finite.any(dim=-1)
            valid_count = int(valid_teacher_rows.sum().item())
            metrics['_valid_teacher_tokens'] = valid_count

            if valid_count == 0:
                return metrics

            s_topk_ids = s_topk_ids[valid_teacher_rows]
            s_topk_vals = s_topk_vals[valid_teacher_rows]
            t_topk_ids = t_topk_ids[valid_teacher_rows]
            t_topk_lp = t_topk_lp[valid_teacher_rows]
            t_topk_finite = t_topk_finite[valid_teacher_rows]

            # Compare student and teacher distribution statistics on the same
            # token subset. Teacher top-k can be unavailable on padded or
            # unqueried positions, so including those positions only for the
            # student makes the entropy gap incomparable.
            s_log_p = F.log_softmax(s_topk_vals, dim=-1)
            s_p = torch.exp(s_log_p)
            student_entropy_values = -(s_p * s_log_p).sum(dim=-1)
            student_entropy = student_entropy_values.mean().item()
            metrics['student_entropy'] = student_entropy

            # Overlap ratio at multiple granularities. Ignore padded teacher top-k slots.
            N = s_topk_ids.shape[0]
            full_overlap_ratio = None
            for frac, name in [(1, 'overlap_ratio'), (2, 'overlap_ratio_1_2_top_k'),
                               (4, 'overlap_ratio_1_4_top_k')]:
                sub_k = max(k // frac, 1)
                s_set = s_topk_ids[:, :sub_k]
                t_set = t_topk_ids[:, :sub_k]
                t_finite = t_topk_finite[:, :sub_k]
                overlap = torch.zeros(N, device=s_set.device)
                for j in range(sub_k):
                    match = (s_set == t_set[:, j:j + 1]).any(dim=-1)
                    overlap += (match & t_finite[:, j]).float()
                denom = t_finite.float().sum(dim=-1).clamp(min=1.0)
                overlap_ratio_values = overlap / denom
                metrics[name] = overlap_ratio_values.mean().item()
                if frac == 1:
                    full_overlap_ratio = overlap_ratio_values

            # Teacher entropy (from top-k renormalized). Replace -inf padding with
            # a large negative finite value so entropy math cannot produce NaN.
            finite_min = torch.finfo(t_topk_lp.dtype).min
            t_topk_lp_sanitized = torch.where(t_topk_finite, t_topk_lp, torch.full_like(t_topk_lp, finite_min))
            t_log_p = F.log_softmax(t_topk_lp_sanitized, dim=-1)
            t_p = torch.exp(t_log_p)
            teacher_entropy_values = -(t_p * t_log_p).sum(dim=-1)
            teacher_entropy = teacher_entropy_values.mean().item()
            metrics['teacher_entropy'] = teacher_entropy
            metrics['entropy_gap'] = abs(teacher_entropy - student_entropy)

            # Overlap mass
            # For each position, sum student probs on tokens that appear in both top-k sets
            s_probs_full = F.softmax(s_topk_vals, dim=-1)
            t_probs_full = F.softmax(t_topk_lp_sanitized, dim=-1)
            # Approximate overlap mass using top-k intersection
            overlap_mass_s = torch.zeros(N, device=s_topk_ids.device)
            overlap_mass_t = torch.zeros(N, device=s_topk_ids.device)
            for j in range(min(k, t_topk_ids.shape[1])):
                valid_slot = t_topk_finite[:, j]
                match = (s_topk_ids == t_topk_ids[:, j:j + 1]) & valid_slot[:, None]  # [N, k]
                overlap_mass_s += (s_probs_full * match.float()).sum(dim=-1)
                overlap_mass_t += t_probs_full[:, j] * match.any(dim=-1).float()
            metrics['student_overlap_mass'] = overlap_mass_s.mean().item()
            metrics['teacher_overlap_mass'] = overlap_mass_t.mean().item()

            # Optional tag-level monitoring. The overall metrics above are kept
            # unchanged; tag-level fields are additive extensions for analysis.
            if labels is not None and teacher_tags is not None and labels.dim() == 2:
                for tag, suffix in self._metric_tag_pairs(teacher_tags):
                    tag_flat_mask = self._tag_token_mask(
                        labels, mask, teacher_tags, tag, sample_lengths=sample_lengths)
                    if tag_flat_mask is None or tag_flat_mask.numel() != valid_teacher_rows.numel():
                        continue
                    tag_valid_mask = tag_flat_mask.to(valid_teacher_rows.device)[valid_teacher_rows]
                    tag_count = int(tag_valid_mask.sum().item())
                    metrics[f'_valid_teacher_tokens_{suffix}'] = tag_count
                    if tag_count <= 0:
                        continue
                    metrics[f'student_entropy_{suffix}'] = student_entropy_values[tag_valid_mask].mean().item()
                    metrics[f'teacher_entropy_{suffix}'] = teacher_entropy_values[tag_valid_mask].mean().item()
                    metrics[f'entropy_gap_{suffix}'] = abs(
                        metrics[f'teacher_entropy_{suffix}'] - metrics[f'student_entropy_{suffix}'])
                    if full_overlap_ratio is not None:
                        metrics[f'overlap_ratio_{suffix}'] = full_overlap_ratio[tag_valid_mask].mean().item()
                    metrics[f'student_overlap_mass_{suffix}'] = overlap_mass_s[tag_valid_mask].mean().item()
                    metrics[f'teacher_overlap_mass_{suffix}'] = overlap_mass_t[tag_valid_mask].mean().item()

        return metrics

    def _accumulate_monitoring_metrics(self, metrics: Dict[str, float]):
        """Accumulate micro-batch monitoring metrics and write one aggregate row per step."""
        if not metrics or not is_last_rank():
            return

        step = int(metrics.get('step', getattr(self, '_step', 0)))
        data_source = metrics.get('data_source', 'unknown')
        key = (step, data_source)
        acc = self._monitoring_accumulator.setdefault(key, {
            'step': step,
            'data_source': data_source,
            '_microbatches': 0,
            '_num_tokens': 0,
            '_valid_teacher_tokens': 0,
            '_metrics': {},
        })
        acc['_microbatches'] += 1
        num_tokens = int(metrics.get('_num_tokens', 0) or 0)
        teacher_tokens = int(metrics.get('_valid_teacher_tokens', 0) or 0)
        tag_token_prefix = '_valid_teacher_tokens_'
        tag_teacher_tokens = {
            name[len(tag_token_prefix):]: int(value or 0)
            for name, value in metrics.items()
            if name.startswith(tag_token_prefix)
        }
        acc['_num_tokens'] += num_tokens
        acc['_valid_teacher_tokens'] += teacher_tokens
        for suffix, count in tag_teacher_tokens.items():
            key_name = f'{tag_token_prefix}{suffix}'
            acc[key_name] = acc.get(key_name, 0) + count

        teacher_weighted = {
            'overlap_ratio',
            'overlap_ratio_1_2_top_k',
            'overlap_ratio_1_4_top_k',
            'student_entropy',
            'teacher_entropy',
            'entropy_gap',
            'student_overlap_mass',
            'teacher_overlap_mass',
        }
        for name, value in metrics.items():
            if name in {'step', 'data_source'} or name.startswith('_'):
                continue
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                continue
            matching_suffix = next(
                (suffix for suffix in tag_teacher_tokens if name.endswith(f'_{suffix}')), None)
            weight = (
                tag_teacher_tokens[matching_suffix]
                if matching_suffix is not None
                else teacher_tokens if name in teacher_weighted else num_tokens
            )
            if weight <= 0:
                continue
            slot = acc['_metrics'].setdefault(name, {'sum': 0.0, 'weight': 0})
            slot['sum'] += float(value) * weight
            slot['weight'] += weight

    def _flush_monitoring_metrics(self):
        if not self._monitoring_accumulator:
            return
        if is_last_rank():
            for acc in sorted(self._monitoring_accumulator.values(), key=lambda x: (x['step'], x['data_source'])):
                record = {
                    'step': acc['step'],
                    'data_source': acc['data_source'],
                    'monitoring_microbatches': acc['_microbatches'],
                    'monitoring_tokens': acc['_num_tokens'],
                    'monitoring_teacher_tokens': acc['_valid_teacher_tokens'],
                }
                tag_token_prefix = '_valid_teacher_tokens_'
                tag_suffixes = sorted(
                    key[len(tag_token_prefix):] for key in acc if key.startswith(tag_token_prefix))
                for suffix in tag_suffixes:
                    count = acc.get(f'{tag_token_prefix}{suffix}', 0)
                    if count > 0:
                        record[f'teacher_entropy_token_count_{suffix}'] = count
                for name, stat in sorted(acc['_metrics'].items()):
                    if stat['weight'] > 0:
                        record[name] = stat['sum'] / stat['weight']
                if 'student_entropy' in record and 'teacher_entropy' in record:
                    record['entropy_gap'] = abs(record['teacher_entropy'] - record['student_entropy'])
                for suffix in tag_suffixes:
                    student_key = f'student_entropy_{suffix}'
                    teacher_key = f'teacher_entropy_{suffix}'
                    if student_key in record and teacher_key in record:
                        record[f'entropy_gap_{suffix}'] = abs(record[teacher_key] - record[student_key])
                self._write_monitoring_metrics(record)
        self._monitoring_accumulator = {}

    def _write_monitoring_metrics(self, metrics: Dict[str, float]):
        """Write monitoring metrics to monitoring_metrics.jsonl."""
        import json
        from datetime import datetime

        if not metrics or not is_last_rank():
            return

        metrics['timestamp'] = datetime.now().isoformat()
        output_dir = self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, 'monitoring_metrics.jsonl')
        with open(path, 'a') as f:
            row = {k: round(v, 6) if isinstance(v, float) else v for k, v in metrics.items()}
            f.write(json.dumps(row, allow_nan=False) + '\n')

    def _collect_diagnostics(
        self,
        student_logits: torch.Tensor,
        teacher_topk_logprobs: Optional[torch.Tensor],
        teacher_topk_indices: Optional[torch.Tensor],
        labels: torch.Tensor,
        data_source: DataSource,
        teacher_tags: Optional[List[str]] = None,
        per_token_jsd: Optional[List[List[float]]] = None,
        per_token_clamped: Optional[List[List[bool]]] = None,
        sample_stats: Optional[List[Dict[str, object]]] = None,
        diag_labels_list: Optional[List[List[int]]] = None,
        diag_sample_lengths: Optional[List[int]] = None,
    ):
        """Collect and write per-sample diagnostics to diagnostics.jsonl."""
        import fcntl
        import json

        if self.gkd_diag_steps <= 0 or int(self._step) % self.gkd_diag_steps != 0:
            return
        if self._diag_sample_count >= self.gkd_diag_samples:
            return

        write_diagnostics = is_last_rank()
        diag_path = None
        if write_diagnostics:
            output_dir = self.args.output_dir
            os.makedirs(output_dir, exist_ok=True)
            diag_path = os.path.join(output_dir, 'diagnostics.jsonl')
        topk = self.gkd_diag_topk

        def _round_or_none(value: float) -> Optional[float]:
            value = float(value)
            return round(value, 6) if math.isfinite(value) else None

        def _rounded_rows(tensor: torch.Tensor) -> List[List[Optional[float]]]:
            return [[_round_or_none(v) for v in row] for row in tensor.detach().float().cpu().tolist()]

        def _append_jsonl_record(path: str, record: Dict[str, object]) -> None:
            payload = (json.dumps(record, allow_nan=False) + '\n').encode('utf-8')
            fd = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o644)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                os.write(fd, payload)
            finally:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                finally:
                    os.close(fd)

        with torch.no_grad():
            valid_mask = labels != -100
            entries = self._diagnostic_sample_entries(labels, valid_mask, diag_labels_list, diag_sample_lengths)
            for entry_idx, (sample_idx, row_idx, valid_positions) in enumerate(entries):
                if self._diag_sample_count >= self.gkd_diag_samples:
                    break

                if valid_positions.numel() == 0:
                    continue

                teacher_tag = teacher_tags[sample_idx] if teacher_tags and sample_idx < len(teacher_tags) else None
                if not self._should_write_diag_sample(teacher_tag, teacher_tags):
                    continue

                # All TP ranks must participate in global top-k collection.
                s_logits = student_logits[row_idx, valid_positions]  # [n_valid, vocab]
                s_log_probs = vocab_parallel_log_softmax(s_logits.float())
                s_topk_vals, s_topk_ids = self._vocab_parallel_topk(s_log_probs, k=topk)

                decision_record = None
                tool_id, response_ids = self._get_decision_token_ids()
                if tool_id is not None and s_log_probs.shape[0] > 0:
                    first_log_probs = s_log_probs[:1]
                    tool_lp = self._gather_vocab_parallel_logprobs(first_log_probs, [tool_id])
                    response_lp = self._gather_vocab_parallel_logprobs(first_log_probs, response_ids)
                    if tool_lp is not None:
                        tool_lp_scalar = float(tool_lp.squeeze().detach().cpu().item())
                        tool_prob = math.exp(tool_lp_scalar) if math.isfinite(tool_lp_scalar) else 0.0
                        tool_prob = min(max(tool_prob, 0.0), 1.0 - 1e-7)
                        other_lp = math.log1p(-tool_prob)
                        decision_record = {
                            'target_first_token_id': int(labels[row_idx, valid_positions[0]].item()),
                            'toolcall_token_id': int(tool_id),
                            'toolcall_logprob': _round_or_none(tool_lp_scalar),
                            'toolcall_prob': _round_or_none(tool_prob),
                            'other_logprob': _round_or_none(other_lp),
                            'toolcall_vs_other_margin': _round_or_none(tool_lp_scalar - other_lp),
                            'top1_token_id': int(s_topk_ids[0, 0].detach().cpu().item()),
                            'toolcall_top1': bool(int(s_topk_ids[0, 0].detach().cpu().item()) == int(tool_id)),
                        }
                        if response_lp is not None:
                            response_start_lp = torch.logsumexp(response_lp.squeeze(0), dim=-1)
                            response_start_scalar = float(response_start_lp.detach().cpu().item())
                            decision_record['response_start_logprob'] = _round_or_none(response_start_scalar)
                            decision_record['toolcall_vs_response_start_margin'] = _round_or_none(
                                tool_lp_scalar - response_start_scalar)

                if write_diagnostics:
                    record = {
                        'step': int(self._step),
                        'sample_idx': self._diag_sample_count,
                        'data_source': data_source.value,
                        'teacher_tag': teacher_tag,
                    }
                    if (
                        sample_stats is not None
                        and entry_idx < len(sample_stats)
                        and sample_stats[entry_idx] is not None
                    ):
                        record.update(sample_stats[entry_idx])
                    if decision_record is not None:
                        record['decision_first_token'] = decision_record

                    # Response tokens
                    response_token_ids = labels[row_idx, valid_positions].tolist()
                    record['response_token_ids'] = response_token_ids

                    # Student global top-k at valid positions
                    record['student'] = {
                        'topk_token_ids': s_topk_ids.detach().cpu().tolist(),
                        'topk_logprobs': _rounded_rows(s_topk_vals),
                    }

                    # Teacher top-k at valid positions
                    if teacher_topk_logprobs is not None and teacher_topk_indices is not None:
                        t_lp = teacher_topk_logprobs[row_idx, valid_positions, :topk]
                        t_ids = teacher_topk_indices[row_idx, valid_positions, :topk]
                        record['teacher_topk_available'] = torch.isfinite(t_lp).any(dim=-1).cpu().tolist()
                        record['teacher'] = {
                            'topk_token_ids': t_ids.detach().cpu().tolist(),
                            'topk_logprobs': _rounded_rows(t_lp),
                        }

                    # Per-token JSD and clamp info
                    if per_token_jsd is not None:
                        record['per_token_jsd'] = per_token_jsd[entry_idx] if entry_idx < len(per_token_jsd) else None

                    if per_token_clamped is not None:
                        record['per_token_clamped'] = (
                            per_token_clamped[entry_idx] if entry_idx < len(per_token_clamped) else None)

                    # Decision positions: model-sequence positions for each logged
                    # response token. In padding-free mode these are packed
                    # sequence positions, not response-local offsets.
                    if valid_positions.numel() > 0:
                        record['decision_position_idx'] = valid_positions.detach().cpu().tolist()
                        record['decision_start_idx'] = int(valid_positions[0].item())

                    _append_jsonl_record(diag_path, record)

                self._mark_diag_sample_written(teacher_tag)
