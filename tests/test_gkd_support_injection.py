import io
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from swift.megatron.arguments import MegatronArguments
from swift.megatron.trainers.gkd_trainer import MegatronGKDTrainer
from swift.rlhf_trainers.gkd_trainer import TeacherOutput


TOOL_ID = 4


def _trainer() -> MegatronGKDTrainer:
    trainer = MegatronGKDTrainer.__new__(MegatronGKDTrainer)
    trainer.args = SimpleNamespace(context_parallel_size=1)
    trainer._decision_token_id_cache = (TOOL_ID, [])
    trainer._tp_gather_topk = lambda logits, indices: torch.gather(logits, dim=-1, index=indices)
    return trainer


def _loss_trainer() -> MegatronGKDTrainer:
    trainer = _trainer()
    trainer.temperature = 1.0
    trainer.gkd_entropy_normalization = False
    trainer.gkd_jsd_global_reweight = False
    trainer.gkd_jsd_clamp_factor = None
    trainer.gkd_jsd_hard_clip = None
    trainer.gkd_per_sample_norm = False
    return trainer


def _reference_jsd(student_scores, teacher_scores, beta):
    student_log_probs = torch.log_softmax(student_scores, dim=-1)
    teacher_log_probs = torch.log_softmax(teacher_scores, dim=-1)
    student_probs = student_log_probs.exp()
    teacher_probs = teacher_log_probs.exp()
    mixture = beta * teacher_probs + (1.0 - beta) * student_probs
    mixture_log_probs = mixture.log()
    return (
        beta * (teacher_probs * (teacher_log_probs - mixture_log_probs)).sum(dim=-1)
        + (1.0 - beta)
        * (student_probs * (student_log_probs - mixture_log_probs)).sum(dim=-1)
    )


def test_argument_defaults_to_disabled():
    entry_field = MegatronArguments.__dataclass_fields__['gkd_response_entry_tool_support_injection']
    all_position_field = MegatronArguments.__dataclass_fields__[
        'gkd_response_all_position_tool_support_injection'
    ]
    assert entry_field.default is False
    assert all_position_field.default is False
    assert MegatronArguments.__dataclass_fields__[
        'gkd_response_all_position_probability_matched_placebo'
    ].default is False
    assert MegatronArguments.__dataclass_fields__[
        'gkd_response_all_position_identity_rerouted_gradient'
    ].default is False
    assert MegatronArguments.__dataclass_fields__[
        'gkd_response_all_position_tool_logit_penalty'
    ].default is None
    assert MegatronArguments.__dataclass_fields__['gkd_support_mode'].default == 'teacher_topk'
    assert MegatronArguments.__dataclass_fields__['gkd_student_logits_topk'].default is None
    assert MegatronArguments.__dataclass_fields__['gkd_tool_entry_prefix'].default is None


class _DecisionTokenizer:

    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        if text.startswith('{"name"'):
            return [5018, 609, 1]
        if text.startswith('<tool_call>'):
            return [128005]
        return [1000 + len(text)]


def _decision_trainer(prefix):
    trainer = MegatronGKDTrainer.__new__(MegatronGKDTrainer)
    trainer.template = SimpleNamespace(tokenizer=_DecisionTokenizer())
    trainer.gkd_tool_entry_prefix = prefix
    trainer._decision_token_id_cache = None
    trainer._mode_switch_token_id_cache = None
    return trainer


def test_llama_json_entry_prefix_resolves_first_protocol_token():
    trainer = _decision_trainer('{"name"')

    tool_id, response_ids = trainer._get_decision_token_ids()

    assert tool_id == 5018
    assert tool_id not in response_ids
    assert trainer._get_mode_switch_token_ids() == [5018]


def test_default_tool_entry_keeps_qwen_backward_compatibility():
    trainer = _decision_trainer(None)

    tool_id, _ = trainer._get_decision_token_ids()

    assert tool_id == 128005


def test_union_argument_validation_accepts_exact_hf_configuration():
    args = MegatronArguments.__new__(MegatronArguments)
    args.gkd_support_mode = 'teacher_student_union'
    args.gkd_student_logits_topk = 32
    args.gkd_logits_topk = 32
    args.teacher_api_type = 'hf'
    args.teacher_model_server = None
    args.teacher_model_servers = '{"tool_call": "http://tool", "response": "http://response"}'
    args.pipeline_model_parallel_size = 1
    args.context_parallel_size = 1
    args.gkd_uncertainty_weighting = False

    args._validate_gkd_support_mode()


def test_union_student_topk_defaults_to_teacher_topk():
    args = MegatronArguments.__new__(MegatronArguments)
    args.gkd_support_mode = 'teacher_student_union'
    args.gkd_student_logits_topk = None
    args.gkd_logits_topk = 32
    args.teacher_api_type = 'hf'
    args.teacher_model_server = 'http://teacher'
    args.teacher_model_servers = None
    args.pipeline_model_parallel_size = 1
    args.context_parallel_size = 1
    args.gkd_uncertainty_weighting = False

    args._validate_gkd_support_mode()

    assert args.gkd_student_logits_topk == 32


@pytest.mark.parametrize(
    ('student_topk', 'api_type', 'pp_size', 'message'),
    [
        (0, 'hf', 1, 'gkd_student_logits_topk must be positive'),
        (32, 'vllm', 1, 'teacher_api_type="hf"'),
        (32, 'hf', 2, 'pipeline_model_parallel_size=1'),
    ],
)
def test_union_argument_validation_rejects_unsupported_configuration(
    student_topk, api_type, pp_size, message
):
    args = MegatronArguments.__new__(MegatronArguments)
    args.gkd_support_mode = 'teacher_student_union'
    args.gkd_student_logits_topk = student_topk
    args.gkd_logits_topk = 32
    args.teacher_api_type = api_type
    args.teacher_model_server = 'http://teacher'
    args.teacher_model_servers = None
    args.pipeline_model_parallel_size = pp_size
    args.context_parallel_size = 1
    args.gkd_uncertainty_weighting = False

    with pytest.raises(ValueError, match=message):
        args._validate_gkd_support_mode()


def test_argument_validation_rejects_enabling_both_injection_modes():
    args = MegatronArguments.__new__(MegatronArguments)
    args.gkd_response_entry_tool_support_injection = True
    args.gkd_response_all_position_tool_support_injection = True

    with pytest.raises(ValueError, match='mutually exclusive'):
        args._validate_gkd_response_entry_tool_support_injection()


def test_argument_validation_rejects_union_with_tool_support_injection():
    args = MegatronArguments.__new__(MegatronArguments)
    args.gkd_support_mode = 'teacher_student_union'
    args.gkd_response_entry_tool_support_injection = True
    args.gkd_response_all_position_tool_support_injection = False
    args.gkd_response_all_position_probability_matched_placebo = False
    args.gkd_response_all_position_tool_logit_penalty = None

    with pytest.raises(ValueError, match='mutually exclusive'):
        args._validate_gkd_response_entry_tool_support_injection()


@pytest.mark.parametrize('control', ['placebo', 'identity', 'penalty'])
def test_argument_validation_rejects_mixing_new_controls_with_support_injection(control):
    args = MegatronArguments.__new__(MegatronArguments)
    args.gkd_response_entry_tool_support_injection = False
    args.gkd_response_all_position_tool_support_injection = True
    args.gkd_response_all_position_probability_matched_placebo = control == 'placebo'
    args.gkd_response_all_position_identity_rerouted_gradient = control == 'identity'
    args.gkd_response_all_position_tool_logit_penalty = 0.5 if control == 'penalty' else None

    with pytest.raises(ValueError, match='mutually exclusive'):
        args._validate_gkd_response_entry_tool_support_injection()


def test_argument_validation_rejects_nonpositive_tool_penalty():
    args = MegatronArguments.__new__(MegatronArguments)
    args.gkd_response_entry_tool_support_injection = False
    args.gkd_response_all_position_tool_support_injection = False
    args.gkd_response_all_position_probability_matched_placebo = False
    args.gkd_response_all_position_tool_logit_penalty = 0.0

    with pytest.raises(ValueError, match='must be positive'):
        args._validate_gkd_response_entry_tool_support_injection()


@pytest.mark.parametrize(
    ('placebo', 'identity', 'penalty'),
    [(True, False, None), (False, True, None), (False, False, 0.25)],
)
def test_argument_validation_accepts_new_controls(placebo, identity, penalty):
    args = MegatronArguments.__new__(MegatronArguments)
    args.gkd_response_entry_tool_support_injection = False
    args.gkd_response_all_position_tool_support_injection = False
    args.gkd_response_all_position_probability_matched_placebo = placebo
    args.gkd_response_all_position_identity_rerouted_gradient = identity
    args.gkd_response_all_position_tool_logit_penalty = penalty
    args.teacher_api_type = 'hf'
    args.gkd_logits_topk = 32
    args.context_parallel_size = 1
    args.teacher_model_servers = '{"tool_call": "http://tool", "response": "http://response"}'
    args.gkd_uncertainty_weighting = False

    args._validate_gkd_response_entry_tool_support_injection()


@pytest.mark.parametrize(
    ('teacher_api_type', 'topk', 'context_parallel_size', 'message'),
    [
        ('vllm', 32, 1, 'teacher_api_type="hf"'),
        ('hf', None, 1, 'gkd_logits_topk'),
        ('hf', 32, 2, 'context_parallel_size=1'),
    ],
)
def test_argument_validation_rejects_unsupported_configs(
    teacher_api_type, topk, context_parallel_size, message
):
    args = MegatronArguments.__new__(MegatronArguments)
    args.gkd_response_entry_tool_support_injection = True
    args.teacher_api_type = teacher_api_type
    args.gkd_logits_topk = topk
    args.context_parallel_size = context_parallel_size
    with pytest.raises(ValueError, match=message):
        args._validate_gkd_response_entry_tool_support_injection()


def test_argument_validation_accepts_canonical_hf_topk_config():
    args = MegatronArguments.__new__(MegatronArguments)
    args.gkd_response_entry_tool_support_injection = True
    args.teacher_api_type = 'hf'
    args.gkd_logits_topk = 32
    args.context_parallel_size = 1
    args.teacher_model_server = None
    args.teacher_model_servers = '{"tool_call": "http://tool", "response": "http://response"}'
    args.gkd_uncertainty_weighting = False
    args._validate_gkd_response_entry_tool_support_injection()


def test_argument_validation_accepts_all_position_hf_topk_config():
    args = MegatronArguments.__new__(MegatronArguments)
    args.gkd_response_entry_tool_support_injection = False
    args.gkd_response_all_position_tool_support_injection = True
    args.teacher_api_type = 'hf'
    args.gkd_logits_topk = 32
    args.context_parallel_size = 1
    args.teacher_model_server = None
    args.teacher_model_servers = '{"tool_call": "http://tool", "response": "http://response"}'
    args.gkd_uncertainty_weighting = False
    args._validate_gkd_response_entry_tool_support_injection()


@pytest.mark.parametrize(
    ('teacher_model_servers', 'uncertainty', 'message'),
    [
        (None, False, 'teacher_model_servers'),
        ('{"tool_call": "http://tool", "response": "http://response"}', True, 'gkd_uncertainty_weighting'),
    ],
)
def test_argument_validation_requires_routed_non_uncertainty_training(
    teacher_model_servers, uncertainty, message
):
    args = MegatronArguments.__new__(MegatronArguments)
    args.gkd_response_entry_tool_support_injection = True
    args.teacher_api_type = 'hf'
    args.gkd_logits_topk = 32
    args.context_parallel_size = 1
    args.teacher_model_server = 'http://single'
    args.teacher_model_servers = teacher_model_servers
    args.gkd_uncertainty_weighting = uncertainty
    with pytest.raises(ValueError, match=message):
        args._validate_gkd_response_entry_tool_support_injection()


def test_packed_mask_selects_only_response_first_position():
    trainer = _trainer()
    labels = torch.tensor([[-100, 10, 11, -100, 20, 21]])
    teacher_ids = torch.tensor([[[0, 1]] * labels.shape[1]])
    probe_logprobs = torch.full((*labels.shape, 1), -12.0)

    active, probe, tool_id = trainer._build_response_entry_support_injection(
        labels,
        ['tool_call', 'response'],
        teacher_ids,
        probe_logprobs,
        torch.tensor([TOOL_ID]),
        sample_lengths=[3, 3],
    )

    assert active.tolist() == [[False, False, False, False, True, False]]
    assert probe.shape == labels.shape
    assert tool_id == TOOL_ID


def test_packed_all_position_mask_selects_every_response_position():
    trainer = _trainer()
    labels = torch.tensor([[-100, 10, 11, -100, 20, 21]])
    teacher_ids = torch.tensor([[[0, 1]] * labels.shape[1]])
    probe_logprobs = torch.full((*labels.shape, 1), -12.0)

    active, probe, tool_id = trainer._build_response_all_position_support_injection(
        labels,
        ['tool_call', 'response'],
        teacher_ids,
        probe_logprobs,
        torch.tensor([TOOL_ID]),
        sample_lengths=[3, 3],
    )

    assert active.tolist() == [[False, False, False, False, True, True]]
    assert probe.shape == labels.shape
    assert tool_id == TOOL_ID


def test_all_position_mask_skips_existing_support_and_nonfinite_probe():
    trainer = _trainer()
    labels = torch.tensor([[-100, 10, 11, 12]])
    teacher_ids = torch.tensor([[[0, 1], [0, 1], [TOOL_ID, 1], [0, 1]]])
    probe_logprobs = torch.full((*labels.shape, 1), -12.0)
    probe_logprobs[0, 3, 0] = float('-inf')

    active, _, _ = trainer._build_response_all_position_support_injection(
        labels,
        ['response'],
        teacher_ids,
        probe_logprobs,
        torch.tensor([TOOL_ID]),
        sample_lengths=[4],
    )

    assert active.tolist() == [[False, True, False, False]]


def test_non_packed_mask_matches_row_semantics():
    trainer = _trainer()
    labels = torch.tensor([[-100, 10, 11], [-100, 20, 21]])
    teacher_ids = torch.tensor([[[0, 1]] * 3, [[0, 1]] * 3])
    probe_logprobs = torch.full((*labels.shape, 1), -12.0)

    active, _, _ = trainer._build_response_entry_support_injection(
        labels,
        ['tool_call', 'response'],
        teacher_ids,
        probe_logprobs,
        torch.tensor([TOOL_ID]),
        sample_lengths=[3, 3],
    )

    assert active.tolist() == [[False, False, False], [False, True, False]]


def test_mask_skips_existing_tool_support_and_nonfinite_probe():
    trainer = _trainer()
    labels = torch.tensor([[-100, 10], [-100, 20]])
    teacher_ids = torch.tensor([[[0, 1], [TOOL_ID, 1]], [[0, 1], [0, 1]]])
    probe_logprobs = torch.full((*labels.shape, 1), -12.0)
    probe_logprobs[1, 1, 0] = float('-inf')

    active, _, _ = trainer._build_response_entry_support_injection(
        labels,
        ['response', 'response'],
        teacher_ids,
        probe_logprobs,
        torch.tensor([TOOL_ID]),
        sample_lengths=[2, 2],
    )

    assert not active.any()


def test_appended_support_is_inert_off_scope_and_pushes_tool_down_on_scope():
    trainer = _trainer()
    student_logits = torch.tensor(
        [[[0.0, 1.0, -1.0, 0.5, 2.5], [0.0, 1.0, -1.0, 0.5, 2.5]]],
        requires_grad=True,
    )
    teacher_ids = torch.tensor([[[0, 1], [0, 1]]])
    teacher_logprobs = torch.log(torch.tensor([[[0.7, 0.3], [0.7, 0.3]]]))
    active = torch.tensor([[False, True]])
    probe = torch.full((1, 2), -12.0)

    student_support, teacher_support = trainer._gather_topk_with_support_injection(
        student_logits,
        teacher_logprobs,
        teacher_ids,
        active,
        probe,
        TOOL_ID,
    )

    assert student_support.shape[-1] == 3
    assert teacher_support.shape[-1] == 3
    assert torch.isneginf(student_support[0, 0, -1])
    assert torch.isneginf(teacher_support[0, 0, -1])

    s_log = torch.log_softmax(student_support.float().clamp(min=-30000), dim=-1)
    t_log = torch.log_softmax(teacher_support.float().clamp(min=-30000), dim=-1)
    s_prob, t_prob = s_log.exp(), t_log.exp()
    mixture = 0.5 * s_prob + 0.5 * t_prob
    loss = 0.5 * (s_prob * (s_log - mixture.log())).sum() + 0.5 * (
        t_prob * (t_log - mixture.log())
    ).sum()
    loss.backward()

    assert student_logits.grad[0, 0, TOOL_ID].item() == 0.0
    assert student_logits.grad[0, 1, TOOL_ID].item() > 0.0


def test_identity_rerouting_preserves_forward_support_and_moves_only_selected_gradient():
    trainer = _trainer()
    teacher_ids = torch.tensor([[[0, 1]]])
    teacher_logprobs = torch.log(torch.tensor([[[0.7, 0.3]]]))
    active = torch.ones(1, 1, dtype=torch.bool)
    tool_probe = torch.full((1, 1), -12.0)
    candidate_ids = torch.tensor([[2]])

    exact_logits = torch.tensor(
        [[[0.0, 1.0, -1.0, 0.5, 2.5]]], requires_grad=True)
    exact_student, exact_teacher = trainer._gather_topk_with_support_injection(
        exact_logits,
        teacher_logprobs,
        teacher_ids,
        active,
        tool_probe,
        TOOL_ID,
    )
    exact_loss = _reference_jsd(exact_student.float(), exact_teacher.float(), 0.5).sum()
    exact_loss.backward()

    rerouted_logits = exact_logits.detach().clone().requires_grad_(True)
    rerouted_student, rerouted_teacher = trainer._gather_topk_with_support_injection(
        rerouted_logits,
        teacher_logprobs,
        teacher_ids,
        active,
        tool_probe,
        candidate_ids,
        injection_forward_token_id=TOOL_ID,
    )
    rerouted_loss = _reference_jsd(
        rerouted_student.float(), rerouted_teacher.float(), 0.5).sum()
    rerouted_loss.backward()

    assert torch.equal(rerouted_student, exact_student)
    assert torch.equal(rerouted_teacher, exact_teacher)
    assert rerouted_loss.item() == exact_loss.item()
    assert torch.equal(rerouted_logits.grad[..., :2], exact_logits.grad[..., :2])
    assert rerouted_logits.grad[0, 0, 2].item() == exact_logits.grad[0, 0, TOOL_ID].item()
    assert rerouted_logits.grad[0, 0, TOOL_ID].item() == 0.0
    assert exact_logits.grad[0, 0, 2].item() == 0.0
    assert torch.linalg.vector_norm(rerouted_logits.grad) == torch.linalg.vector_norm(
        exact_logits.grad)


def test_dynamic_placebo_ids_are_gathered_position_by_position():
    trainer = _trainer()
    student_logits = torch.tensor(
        [[[0.0, 1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0, 0.0]]]
    )
    teacher_ids = torch.tensor([[[0, 1], [0, 1]]])
    teacher_logprobs = torch.zeros(1, 2, 2)
    placebo_ids = torch.tensor([[2, 3]])
    active = torch.tensor([[True, True]])

    student_support, teacher_support = trainer._gather_topk_with_support_injection(
        student_logits,
        teacher_logprobs,
        teacher_ids,
        active,
        torch.tensor([[-8.0, -9.0]]),
        placebo_ids,
    )

    assert student_support[0, :, -1].tolist() == [2.0, 1.0]
    assert teacher_support[0, :, -1].tolist() == [-8.0, -9.0]


def test_dynamic_placebo_sanitizes_inactive_protocol_sentinel():
    trainer = _trainer()
    student_support, teacher_support = trainer._gather_topk_with_support_injection(
        torch.zeros(1, 2, 5),
        torch.zeros(1, 2, 2),
        torch.tensor([[[0, 1], [0, 1]]]),
        torch.tensor([[False, True]]),
        torch.tensor([[float('-inf'), -8.0]]),
        torch.tensor([[-1, 2]]),
    )

    assert torch.isneginf(student_support[0, 0, -1])
    assert torch.isneginf(teacher_support[0, 0, -1])


def test_identity_rerouting_sanitizes_inactive_sentinel_without_gradient_leakage():
    trainer = _trainer()
    logits = torch.tensor(
        [[[0.0, 1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0, 0.0]]],
        requires_grad=True,
    )
    student_support, teacher_support = trainer._gather_topk_with_support_injection(
        logits,
        torch.zeros(1, 2, 2),
        torch.tensor([[[0, 1], [0, 1]]]),
        torch.tensor([[False, True]]),
        torch.tensor([[float('-inf'), -8.0]]),
        torch.tensor([[-1, 2]]),
        injection_forward_token_id=TOOL_ID,
    )

    assert torch.isneginf(student_support[0, 0, -1])
    assert torch.isneginf(teacher_support[0, 0, -1])
    student_support[0, 1, -1].backward()
    assert logits.grad[0, 0].abs().sum().item() == 0.0
    assert logits.grad[0, 1, 2].item() == 1.0
    assert logits.grad[0, 1, TOOL_ID].item() == 0.0


def test_placebo_builder_reuses_all_position_mask_and_filters_invalid_choices():
    trainer = _trainer()
    labels = torch.tensor([[-100, 10, 11, 12]])
    teacher_ids = torch.tensor([[[0, 1], [0, 1], [0, 1], [0, 1]]])
    tool_probe = torch.full((*labels.shape, 1), -8.0)
    placebo_logprobs = torch.tensor([[-7.9, -8.1, float('-inf'), -8.2]])
    placebo_ids = torch.tensor([[2, 2, 3, TOOL_ID]])

    active, returned_lp, returned_ids, returned_anchor = (
        trainer._build_response_all_position_probability_matched_placebo(
            labels,
            ['response'],
            teacher_ids,
            tool_probe,
            torch.tensor([TOOL_ID]),
            placebo_logprobs,
            placebo_ids,
            sample_lengths=[4],
        )
    )

    assert active.tolist() == [[False, True, False, False]]
    assert torch.equal(returned_lp, placebo_logprobs)
    assert torch.equal(returned_ids, placebo_ids)
    assert returned_anchor[0, 1].item() == pytest.approx(-8.0)


@pytest.mark.parametrize(
    ('placebo', 'identity', 'expected'),
    [(False, False, False), (True, False, True), (False, True, True)],
)
def test_candidate_protocol_is_requested_for_natural_or_rerouted_control(
    placebo, identity, expected
):
    trainer = _trainer()
    trainer.gkd_response_all_position_probability_matched_placebo = placebo
    trainer.gkd_response_all_position_identity_rerouted_gradient = identity

    assert trainer._uses_probability_matched_candidate_protocol() is expected


def test_identity_candidate_policy_excludes_structural_and_padded_output_ids():
    trainer = _trainer()

    class FakeTokenizer:
        all_special_ids = [5]

        def __len__(self):
            return 6

        def encode(self, text, add_special_tokens=False):
            return []

        def convert_ids_to_tokens(self, token_ids):
            pieces = ['alpha', 'toolName', '!', 'beta', '<x', 'gamma']
            return [pieces[token_id] for token_id in token_ids]

    trainer.template = SimpleNamespace(
        tokenizer=FakeTokenizer(),
        config=SimpleNamespace(vocab_size=8),
    )
    trainer._mode_switch_token_id_cache = []

    assert trainer._get_identity_rerouted_banned_token_ids() == [1, 2, 4, 5, 6, 7]


def test_tool_probability_penalty_matches_formula_and_masks_gradient(monkeypatch):
    trainer = _trainer()
    monkeypatch.setattr(
        'swift.megatron.trainers.gkd_trainer.vocab_parallel_log_softmax',
        lambda logits: torch.log_softmax(logits, dim=-1),
    )
    student_logits = torch.tensor(
        [[[0.0, 0.2, -0.1, 0.3, 1.2], [0.0, 0.2, -0.1, 0.3, 2.0]]],
        requires_grad=True,
    )
    active = torch.tensor([[True, False]])
    weight = 0.4

    loss, stats = trainer._response_tool_probability_penalty(
        student_logits, active, weight
    )
    expected_p = torch.softmax(student_logits.detach()[0, 0], dim=-1)[TOOL_ID]
    expected_loss = weight * (-torch.log1p(-expected_p))
    assert loss.item() == pytest.approx(expected_loss.item())
    assert stats['tool_logit_penalty_active_count'] == 1.0
    assert stats['tool_logit_penalty_mean_probability'] == pytest.approx(expected_p.item())

    loss.backward()
    assert student_logits.grad[0, 0, TOOL_ID].item() > 0.0
    assert student_logits.grad[0, 1].abs().sum().item() == 0.0


def test_tool_probability_penalty_empty_mask_is_connected_zero(monkeypatch):
    trainer = _trainer()
    monkeypatch.setattr(
        'swift.megatron.trainers.gkd_trainer.vocab_parallel_log_softmax',
        lambda logits: torch.log_softmax(logits, dim=-1),
    )
    student_logits = torch.zeros(1, 2, 5, requires_grad=True)
    loss, stats = trainer._response_tool_probability_penalty(
        student_logits, torch.zeros(1, 2, dtype=torch.bool), 0.5
    )
    loss.backward()

    assert loss.item() == 0.0
    assert stats['tool_logit_penalty_active_count'] == 0.0
    assert student_logits.grad.abs().sum().item() == 0.0


def test_loss_func_adds_tool_probability_penalty(monkeypatch):
    trainer = _trainer()
    trainer.gkd_response_all_position_tool_logit_penalty = 0.4
    trainer.beta = 0.5
    trainer.gkd_uncertainty_weighting = False
    trainer._build_token_weights = lambda *args, **kwargs: None
    trainer.generalized_jsd_loss = lambda student_logits, **kwargs: (
        student_logits.sum() * 0.0,
        {},
    )
    trainer.sft_alpha = 0.0
    trainer._all_reduce_metric = lambda metric: metric
    trainer.gkd_monitoring = False
    trainer.gkd_diag_steps = 0
    monkeypatch.setattr(
        'swift.megatron.trainers.gkd_trainer.vocab_parallel_log_softmax',
        lambda logits: torch.log_softmax(logits, dim=-1),
    )
    monkeypatch.setattr(
        'swift.megatron.trainers.gkd_trainer.mpu.get_context_parallel_world_size',
        lambda: 1,
    )
    labels = torch.tensor([[-100, 10]])
    logits = torch.tensor(
        [[[0.0, 0.2, -0.1, 0.3, 1.2], [0.0, 0.2, -0.1, 0.3, 1.2]]],
        requires_grad=True,
    )
    teacher_output = TeacherOutput(
        topk_logprobs=torch.zeros(1, 2, 2),
        topk_indices=torch.tensor([[[0, 1], [0, 1]]]),
        probe_logprobs=torch.full((1, 2, 1), -8.0),
        probe_token_ids=torch.tensor([TOOL_ID]),
    )

    loss, metric = trainer.loss_func(
        logits,
        labels=labels,
        teacher_output=teacher_output,
        teacher_tags=['response'],
        diag_sample_lengths=[2],
    )
    loss.backward()

    assert loss.item() > 0.0
    assert metric['tool_logit_penalty_active_count'].item() == 1.0
    assert logits.grad[0, 1, TOOL_ID].item() > 0.0
    assert logits.grad[0, 0].abs().sum().item() == 0.0


def test_jsd_topk_integration_changes_actual_tool_logit_gradient():
    trainer = _loss_trainer()
    teacher_ids = torch.tensor([[[0, 1]]])
    teacher_logprobs = torch.log(torch.tensor([[[0.7, 0.3]]]))
    mask = torch.ones(1, 1, dtype=torch.bool)

    original_logits = torch.tensor([[[0.0, 1.0, -1.0, 0.5, 2.5]]], requires_grad=True)
    original_loss, _ = trainer._jsd_topk(
        original_logits,
        teacher_logprobs,
        teacher_ids,
        mask,
        beta=0.5,
        num_valid=torch.tensor(1.0),
    )
    original_loss.backward()

    injected_logits = original_logits.detach().clone().requires_grad_(True)
    injected_loss, _ = trainer._jsd_topk(
        injected_logits,
        teacher_logprobs,
        teacher_ids,
        mask,
        beta=0.5,
        num_valid=torch.tensor(1.0),
        support_injection_mask=mask,
        support_injection_logprobs=torch.full((1, 1), -12.0),
        support_injection_token_id=TOOL_ID,
    )
    injected_loss.backward()

    assert original_logits.grad[0, 0, TOOL_ID].item() == 0.0
    assert injected_logits.grad[0, 0, TOOL_ID].item() > 0.0
    assert injected_loss.item() > original_loss.item()


def test_jsd_topk_identity_reroute_matches_exact_loss_and_logit_gradient_norm():
    trainer = _loss_trainer()
    teacher_ids = torch.tensor([[[0, 1]]])
    teacher_logprobs = torch.log(torch.tensor([[[0.7, 0.3]]]))
    mask = torch.ones(1, 1, dtype=torch.bool)
    tool_probe = torch.full((1, 1), -12.0)

    exact_logits = torch.tensor(
        [[[0.0, 1.0, -1.0, 0.5, 2.5]]], requires_grad=True)
    exact_loss, _ = trainer._jsd_topk(
        exact_logits,
        teacher_logprobs,
        teacher_ids,
        mask,
        beta=0.5,
        num_valid=torch.tensor(1.0),
        support_injection_mask=mask,
        support_injection_logprobs=tool_probe,
        support_injection_token_id=TOOL_ID,
    )
    exact_loss.backward()

    rerouted_logits = exact_logits.detach().clone().requires_grad_(True)
    rerouted_loss, _ = trainer._jsd_topk(
        rerouted_logits,
        teacher_logprobs,
        teacher_ids,
        mask,
        beta=0.5,
        num_valid=torch.tensor(1.0),
        support_injection_mask=mask,
        support_injection_logprobs=tool_probe,
        support_injection_token_id=torch.tensor([[2]]),
        support_injection_forward_token_id=TOOL_ID,
    )
    rerouted_loss.backward()

    assert rerouted_loss.item() == exact_loss.item()
    assert torch.equal(rerouted_logits.grad[..., :2], exact_logits.grad[..., :2])
    assert rerouted_logits.grad[0, 0, 2].item() == exact_logits.grad[0, 0, TOOL_ID].item()
    assert rerouted_logits.grad[0, 0, TOOL_ID].item() == 0.0
    assert exact_logits.grad[0, 0, 2].item() == 0.0
    assert torch.linalg.vector_norm(rerouted_logits.grad) == torch.linalg.vector_norm(
        exact_logits.grad)


def test_generalized_loss_wires_injection_and_reports_counts(monkeypatch):
    trainer = _trainer()
    trainer.gkd_response_entry_tool_support_injection = True
    trainer.gkd_response_all_position_tool_support_injection = False
    trainer._add_decision_boundary_stats = lambda *args, **kwargs: None
    trainer._add_signed_toolcall_pressure_stats = lambda *args, **kwargs: None
    captured = {}

    def fake_jsd_topk(*args, **kwargs):
        captured.update(kwargs)
        return torch.tensor(0.0), {}

    trainer._jsd_topk = fake_jsd_topk
    labels = torch.tensor([[-100, 10, 11], [-100, 20, 21]])
    student_logits = torch.zeros(2, 3, 5)
    teacher_ids = torch.tensor([[[0, 1]] * 3, [[0, 1]] * 3])
    teacher_logprobs = torch.log(torch.tensor([[[0.7, 0.3]] * 3, [[0.7, 0.3]] * 3]))
    probe_logprobs = torch.full((*labels.shape, 1), -12.0)

    _, stats = trainer.generalized_jsd_loss(
        student_logits,
        teacher_logits=None,
        labels=labels,
        teacher_topk_logprobs=teacher_logprobs,
        teacher_topk_indices=teacher_ids,
        teacher_probe_logprobs=probe_logprobs,
        teacher_probe_token_ids=torch.tensor([TOOL_ID]),
        teacher_tags=['tool_call', 'response'],
        diag_sample_lengths=[3, 3],
    )

    assert captured['support_injection_mask'].tolist() == [
        [False, False, False],
        [False, True, False],
    ]
    assert captured['support_injection_token_id'] == TOOL_ID
    assert stats['support_injection_count'] == 1.0
    assert stats['support_injection_eligible_count'] == 1.0
    assert stats['support_injection_rate'] == 1.0


def test_generalized_loss_wires_all_position_injection():
    trainer = _trainer()
    trainer.gkd_response_entry_tool_support_injection = False
    trainer.gkd_response_all_position_tool_support_injection = True
    trainer._add_decision_boundary_stats = lambda *args, **kwargs: None
    trainer._add_signed_toolcall_pressure_stats = lambda *args, **kwargs: None
    captured = {}

    def fake_jsd_topk(*args, **kwargs):
        captured.update(kwargs)
        return torch.tensor(0.0), {}

    trainer._jsd_topk = fake_jsd_topk
    labels = torch.tensor([[-100, 10, 11], [-100, 20, 21]])
    teacher_ids = torch.tensor([[[0, 1]] * 3, [[0, 1]] * 3])
    teacher_logprobs = torch.log(torch.tensor([[[0.7, 0.3]] * 3, [[0.7, 0.3]] * 3]))
    probe_logprobs = torch.full((*labels.shape, 1), -12.0)

    _, stats = trainer.generalized_jsd_loss(
        torch.zeros(2, 3, 5),
        teacher_logits=None,
        labels=labels,
        teacher_topk_logprobs=teacher_logprobs,
        teacher_topk_indices=teacher_ids,
        teacher_probe_logprobs=probe_logprobs,
        teacher_probe_token_ids=torch.tensor([TOOL_ID]),
        teacher_tags=['tool_call', 'response'],
        diag_sample_lengths=[3, 3],
    )

    assert captured['support_injection_mask'].tolist() == [
        [False, False, False],
        [False, True, True],
    ]
    assert stats['support_injection_count'] == 2.0
    assert stats['support_injection_eligible_count'] == 2.0
    assert stats['support_injection_rate'] == 1.0


def test_generalized_loss_wires_probability_matched_placebo():
    trainer = _trainer()
    trainer.gkd_response_entry_tool_support_injection = False
    trainer.gkd_response_all_position_tool_support_injection = False
    trainer.gkd_response_all_position_probability_matched_placebo = True
    trainer._add_decision_boundary_stats = lambda *args, **kwargs: None
    trainer._add_signed_toolcall_pressure_stats = lambda *args, **kwargs: None
    captured = {}

    def fake_jsd_topk(*args, **kwargs):
        captured.update(kwargs)
        return torch.tensor(0.0), {}

    trainer._jsd_topk = fake_jsd_topk
    labels = torch.tensor([[-100, 10, 11]])
    teacher_ids = torch.tensor([[[0, 1], [0, 1], [0, 1]]])
    teacher_logprobs = torch.log(torch.tensor([[[0.7, 0.3]] * 3]))
    tool_probe = torch.full((*labels.shape, 1), -12.0)
    placebo_logprobs = torch.tensor([[-11.9, -12.1, -11.8]])
    placebo_ids = torch.tensor([[2, 2, 3]])

    _, stats = trainer.generalized_jsd_loss(
        torch.zeros(1, 3, 5),
        teacher_logits=None,
        labels=labels,
        teacher_topk_logprobs=teacher_logprobs,
        teacher_topk_indices=teacher_ids,
        teacher_probe_logprobs=tool_probe,
        teacher_probe_token_ids=torch.tensor([TOOL_ID]),
        teacher_placebo_logprobs=placebo_logprobs,
        teacher_placebo_token_ids=placebo_ids,
        teacher_tags=['response'],
        diag_sample_lengths=[3],
    )

    assert captured['support_injection_mask'].tolist() == [[False, True, True]]
    assert torch.equal(captured['support_injection_token_id'], placebo_ids)
    assert stats['placebo_injection_count'] == 2.0
    assert stats['placebo_injection_eligible_count'] == 2.0
    assert stats['placebo_injection_rate'] == 1.0
    assert stats['placebo_unique_token_count'] == 2.0
    assert stats['placebo_teacher_logprob_abs_delta'] == pytest.approx(0.15)


def test_generalized_loss_wires_identity_rerouted_gradient_control():
    trainer = _trainer()
    trainer.gkd_response_entry_tool_support_injection = False
    trainer.gkd_response_all_position_tool_support_injection = False
    trainer.gkd_response_all_position_probability_matched_placebo = False
    trainer.gkd_response_all_position_identity_rerouted_gradient = True
    trainer._add_decision_boundary_stats = lambda *args, **kwargs: None
    trainer._add_signed_toolcall_pressure_stats = lambda *args, **kwargs: None
    captured = {}

    def fake_jsd_topk(*args, **kwargs):
        captured.update(kwargs)
        return torch.tensor(0.0), {}

    trainer._jsd_topk = fake_jsd_topk
    labels = torch.tensor([[-100, 10, 11]])
    teacher_ids = torch.tensor([[[0, 1], [0, 1], [0, 1]]])
    teacher_logprobs = torch.log(torch.tensor([[[0.7, 0.3]] * 3]))
    tool_probe = torch.full((*labels.shape, 1), -12.0)
    candidate_logprobs = torch.tensor([[-11.9, -12.1, -11.8]])
    candidate_ids = torch.tensor([[2, 2, 3]])

    _, stats = trainer.generalized_jsd_loss(
        torch.zeros(1, 3, 5),
        teacher_logits=None,
        labels=labels,
        teacher_topk_logprobs=teacher_logprobs,
        teacher_topk_indices=teacher_ids,
        teacher_probe_logprobs=tool_probe,
        teacher_probe_token_ids=torch.tensor([TOOL_ID]),
        teacher_placebo_logprobs=candidate_logprobs,
        teacher_placebo_token_ids=candidate_ids,
        teacher_tags=['response'],
        diag_sample_lengths=[3],
    )

    assert captured['support_injection_mask'].tolist() == [[False, True, True]]
    assert torch.equal(captured['support_injection_token_id'], candidate_ids)
    assert torch.equal(captured['support_injection_logprobs'], tool_probe[..., 0])
    assert captured['support_injection_forward_token_id'] == TOOL_ID
    assert stats['identity_rerouted_gradient_count'] == 2.0
    assert stats['identity_rerouted_gradient_eligible_count'] == 2.0
    assert stats['identity_rerouted_gradient_rate'] == 1.0
    assert stats['identity_rerouted_gradient_unique_token_count'] == 2.0
    assert stats['identity_rerouted_gradient_teacher_logprob_abs_delta'] == pytest.approx(0.15)


def test_generalized_loss_keeps_injection_inputs_absent_when_disabled():
    trainer = _trainer()
    trainer.gkd_response_entry_tool_support_injection = False
    trainer.gkd_response_all_position_tool_support_injection = False
    trainer._add_decision_boundary_stats = lambda *args, **kwargs: None
    trainer._add_signed_toolcall_pressure_stats = lambda *args, **kwargs: None
    captured = {}

    def fake_jsd_topk(*args, **kwargs):
        captured.update(kwargs)
        return torch.tensor(0.0), {}

    trainer._jsd_topk = fake_jsd_topk
    labels = torch.tensor([[-100, 10]])
    trainer.generalized_jsd_loss(
        torch.zeros(1, 2, 5),
        teacher_logits=None,
        labels=labels,
        teacher_topk_logprobs=torch.zeros(1, 2, 2),
        teacher_topk_indices=torch.zeros(1, 2, 2, dtype=torch.long),
        teacher_tags=['response'],
        diag_sample_lengths=[2],
    )

    assert captured['support_injection_mask'] is None
    assert captured['support_injection_logprobs'] is None
    assert captured['support_injection_token_id'] is None
    assert captured['support_injection_forward_token_id'] is None


def test_log_callback_sums_injection_counts_and_recomputes_rate(monkeypatch):
    trainer = _trainer()
    trainer.teacher_model_servers = {
        'tool_call': 'http://tool',
        'response': 'http://response',
    }
    trainer._cum_exposure_stats = {}

    def fake_base_log_callback(self, logs, n_steps):
        for key, value in list(logs.items()):
            if isinstance(value, torch.Tensor) and value.numel() == 2:
                logs[key] = (value[0] / value[1]).item()

    monkeypatch.setattr(
        'swift.megatron.trainers.rlhf_mixin.MegatronRLHFTrainer._log_callback',
        fake_base_log_callback,
    )
    logs = {
        # [micro-batch sum, micro-batch count], as produced by Megatron aggregation.
        'support_injection_count': torch.tensor([6.0, 3.0]),
        'support_injection_eligible_count': torch.tensor([12.0, 3.0]),
        'support_injection_rate': torch.tensor([2.5, 3.0]),
        'identity_rerouted_gradient_count': torch.tensor([9.0, 3.0]),
        'identity_rerouted_gradient_eligible_count': torch.tensor([15.0, 3.0]),
        'identity_rerouted_gradient_rate': torch.tensor([2.0, 3.0]),
    }

    trainer._log_callback(logs, n_steps=1)

    assert logs['support_injection_count'] == pytest.approx(6.0)
    assert logs['support_injection_eligible_count'] == pytest.approx(12.0)
    assert logs['support_injection_rate'] == pytest.approx(0.5)
    assert logs['identity_rerouted_gradient_count'] == pytest.approx(9.0)
    assert logs['identity_rerouted_gradient_eligible_count'] == pytest.approx(15.0)
    assert logs['identity_rerouted_gradient_rate'] == pytest.approx(0.6)


def test_position_probe_alignment_for_packed_response_tails():
    student_ids = torch.arange(8 * 2).reshape(1, 8, 2)
    probes = MegatronGKDTrainer._build_position_probe_token_ids_batch(
        student_ids,
        input_ids_list=[[10, 11, 12], [20, 21, 22, 23, 24]],
        labels=[[-100, 11, 12], [-100, -100, 22, 23, 24]],
        sample_lengths=[3, 5],
    )

    # Existing HF alignment is start = seq_len - 1 - number_of_response_tokens.
    assert probes[0] == student_ids[0, 0:2].tolist()
    assert probes[1] == student_ids[0, 4:7].tolist()


def test_position_probe_alignment_for_padded_batch():
    student_ids = torch.arange(2 * 6 * 2).reshape(2, 6, 2)
    labels = torch.tensor([
        [-100, -100, -100, 3, 4, -100],
        [-100, -100, 2, 3, 4, 5],
    ])
    probes = MegatronGKDTrainer._build_position_probe_token_ids_batch(
        student_ids,
        input_ids_list=[[1, 2, 3, 4, 5, 0], [1, 2, 3, 4, 5, 6]],
        labels=labels,
    )

    assert probes[0] == student_ids[0, 3:5].tolist()
    assert probes[1] == student_ids[1, 1:5].tolist()


def test_union_support_deduplicates_student_tokens_and_gathers_exact_logits():
    trainer = _trainer()
    student_logits = torch.tensor([[[0.0, 1.0, 2.0, 3.0, 4.0]]])
    teacher_ids = torch.tensor([[[0, 2]]])
    teacher_lp = torch.log(torch.tensor([[[0.6, 0.3]]]))
    student_ids = torch.tensor([[[2, 4]]])
    teacher_on_student_lp = torch.log(torch.tensor([[[0.3, 0.05]]]))

    s_support, t_support, valid, diagnostics = trainer._build_teacher_student_union_support(
        student_logits, teacher_lp, teacher_ids, student_ids, teacher_on_student_lp
    )

    assert valid.tolist() == [[[True, True, False, True]]]
    assert s_support[0, 0, [0, 1, 3]].tolist() == [0.0, 2.0, 4.0]
    assert torch.isneginf(s_support[0, 0, 2])
    assert torch.isneginf(t_support[0, 0, 2])
    assert diagnostics['student_extra_valid'].tolist() == [[[False, True]]]


def test_union_complete_overlap_matches_vanilla_loss_and_gradient_exactly():
    trainer = _loss_trainer()
    teacher_ids = torch.tensor([[[1, 3]]])
    teacher_lp = torch.log(torch.tensor([[[0.7, 0.2]]]))
    mask = torch.ones(1, 1, dtype=torch.bool)

    vanilla_logits = torch.tensor([[[0.1, 1.2, -0.4, 0.7, 0.3]]], requires_grad=True)
    vanilla_loss, _ = trainer._jsd_topk(
        vanilla_logits,
        teacher_lp,
        teacher_ids,
        mask,
        beta=0.5,
        num_valid=torch.tensor(1.0),
    )
    vanilla_loss.backward()

    union_logits = vanilla_logits.detach().clone().requires_grad_(True)
    union_loss, stats = trainer._jsd_topk(
        union_logits,
        teacher_lp,
        teacher_ids,
        mask,
        beta=0.5,
        num_valid=torch.tensor(1.0),
        student_topk_indices=teacher_ids.clone(),
        teacher_logprobs_on_student_topk=teacher_lp.clone(),
    )
    union_loss.backward()

    assert union_loss.item() == vanilla_loss.item()
    assert torch.equal(union_logits.grad, vanilla_logits.grad)
    assert stats['union_student_extra_count_mean'] == 0.0
    assert stats['union_support_size_mean'] == 2.0


def test_union_adds_direct_gradient_on_student_only_coordinate():
    trainer = _loss_trainer()
    teacher_ids = torch.tensor([[[0, 1]]])
    teacher_lp = torch.log(torch.tensor([[[0.65, 0.25]]]))
    student_ids = torch.tensor([[[4, 3]]])
    teacher_on_student_lp = torch.log(torch.tensor([[[0.01, 0.02]]]))
    logits = torch.tensor([[[0.0, 0.5, -1.0, 1.5, 2.5]]], requires_grad=True)

    loss, stats = trainer._jsd_topk(
        logits,
        teacher_lp,
        teacher_ids,
        torch.ones(1, 1, dtype=torch.bool),
        beta=0.5,
        num_valid=torch.tensor(1.0),
        student_topk_indices=student_ids,
        teacher_logprobs_on_student_topk=teacher_on_student_lp,
    )
    loss.backward()

    assert logits.grad[0, 0, 4].item() > 0.0
    assert stats['union_student_extra_count_mean'] == 2.0
    assert stats['union_support_size_mean'] == 4.0


def test_default_teacher_topk_loss_matches_independent_reference_and_gradient():
    torch.manual_seed(123)
    trainer = _loss_trainer()
    trainer.temperature = 0.9
    beta = 0.3
    student_logits = torch.randn(2, 3, 11, requires_grad=True)
    teacher_full_logprobs = torch.log_softmax(torch.randn(2, 3, 11), dim=-1)
    teacher_ids = torch.tensor([1, 4, 7, 9]).view(1, 1, 4).expand(2, 3, 4)
    teacher_lp = torch.gather(teacher_full_logprobs, -1, teacher_ids)
    mask = torch.tensor([[True, False, True], [True, True, False]])

    actual_loss, _ = trainer._jsd_topk(
        student_logits,
        teacher_lp,
        teacher_ids,
        mask,
        beta=beta,
        num_valid=mask.sum().float(),
    )
    actual_loss.backward()
    actual_gradient = student_logits.grad.detach().clone()

    reference_logits = student_logits.detach().clone().requires_grad_(True)
    reference_student_scores = torch.gather(reference_logits, -1, teacher_ids)[mask] / trainer.temperature
    reference_teacher_scores = teacher_lp[mask] / trainer.temperature
    reference_loss = _reference_jsd(
        reference_student_scores,
        reference_teacher_scores,
        beta,
    ).mean()
    reference_loss.backward()

    assert actual_loss.item() == pytest.approx(reference_loss.item(), abs=1e-7)
    assert torch.allclose(actual_gradient, reference_logits.grad, atol=1e-7, rtol=1e-6)


def test_union_loss_matches_explicit_unique_union_reference_and_gradient():
    torch.manual_seed(456)
    trainer = _loss_trainer()
    trainer.temperature = 0.9
    beta = 0.5
    student_logits = torch.randn(2, 3, 13, requires_grad=True)
    teacher_full_logprobs = torch.log_softmax(torch.randn(2, 3, 13), dim=-1)
    teacher_lp, teacher_ids = torch.topk(teacher_full_logprobs, k=3, dim=-1)
    student_ids = torch.topk(student_logits.detach(), k=4, dim=-1).indices
    teacher_on_student_lp = torch.gather(teacher_full_logprobs, -1, student_ids)
    mask = torch.tensor([[True, True, False], [False, True, True]])

    actual_loss, _ = trainer._jsd_topk(
        student_logits,
        teacher_lp,
        teacher_ids,
        mask,
        beta=beta,
        num_valid=mask.sum().float(),
        student_topk_indices=student_ids,
        teacher_logprobs_on_student_topk=teacher_on_student_lp,
    )
    actual_loss.backward()
    actual_gradient = student_logits.grad.detach().clone()

    reference_logits = student_logits.detach().clone().requires_grad_(True)
    reference_losses = []
    for batch_idx, seq_idx in mask.nonzero().tolist():
        teacher_support = teacher_ids[batch_idx, seq_idx].tolist()
        union_ids = teacher_support + [
            token_id
            for token_id in student_ids[batch_idx, seq_idx].tolist()
            if token_id not in teacher_support
        ]
        union_ids_tensor = torch.tensor(union_ids, dtype=torch.long)
        reference_losses.append(_reference_jsd(
            reference_logits[batch_idx, seq_idx, union_ids_tensor] / trainer.temperature,
            teacher_full_logprobs[batch_idx, seq_idx, union_ids_tensor] / trainer.temperature,
            beta,
        ))
    reference_loss = torch.stack(reference_losses).mean()
    reference_loss.backward()

    assert actual_loss.item() == pytest.approx(reference_loss.item(), abs=1e-7)
    assert torch.allclose(actual_gradient, reference_logits.grad, atol=1e-7, rtol=1e-6)


def test_teacher_output_rejects_half_union_payload():
    output = TeacherOutput(
        topk_logprobs=torch.zeros(1, 1, 2),
        topk_indices=torch.zeros(1, 1, 2, dtype=torch.long),
        student_topk_indices=torch.zeros(1, 1, 2, dtype=torch.long),
    )
    with pytest.raises(ValueError, match='must be provided together'):
        output.validate()


def test_teacher_output_preserves_pre_union_positional_field_order():
    opsd_labels = torch.tensor([[1, 2]])
    output = TeacherOutput(None, None, None, None, None, None, None, opsd_labels)

    assert output.opsd_teacher_labels is opsd_labels
    assert output.student_topk_indices is None
    assert output.teacher_logprobs_on_student_topk is None


def test_hf_client_sends_and_aligns_position_probes(monkeypatch):
    trainer = _trainer()
    trainer.teacher_model_servers = {'response': 'http://teacher'}
    trainer.teacher_model_server = None
    captured = {}

    class FakeResponse:
        def __init__(self, content):
            self.content = content

        def raise_for_status(self):
            return None

    def fake_post(url, json, timeout):
        captured.update({'url': url, 'payload': json, 'timeout': timeout})
        buf = io.BytesIO()
        np.savez(
            buf,
            logprobs_0=np.zeros((3, 2), dtype=np.float32),
            indices_0=np.array([[0, 1], [0, 1], [0, 1]], dtype=np.int64),
            probe_logprobs_0=np.empty((3, 0), dtype=np.float32),
            position_probe_logprobs_0=np.array(
                [[-1.0, -2.0], [-3.0, -4.0], [-5.0, -6.0]], dtype=np.float32),
            placebo_logprobs_0=np.full((3,), -np.inf, dtype=np.float32),
            placebo_token_ids_0=np.full((3,), -1, dtype=np.int64),
            lengths=np.array([3], dtype=np.int64),
            success=np.array([True]),
            n_seqs=np.array(1, dtype=np.int64),
        )
        return FakeResponse(buf.getvalue())

    monkeypatch.setattr('requests.post', fake_post)
    requested_ids = [[[4, 3], [4, 2], [1, 0]]]
    outputs = trainer._fetch_teacher_logprobs_hf(
        input_ids_list=[[10, 11, 12, 13, 14]],
        teacher_tags=['response'],
        topk=2,
        max_workers=1,
        labels=[[-100, -100, 12, 13, 14]],
        position_probe_token_ids_batch=requested_ids,
    )
    position_probe_logprobs = outputs[5]

    assert len(outputs) == 8
    assert captured['payload']['position_probe_token_ids_batch'] == requested_ids
    assert captured['payload']['logits_to_keep_list'] == [4]
    assert torch.isneginf(position_probe_logprobs[0, 0]).all()
    assert position_probe_logprobs[0, 1:4].tolist() == [
        [-1.0, -2.0],
        [-3.0, -4.0],
        [-5.0, -6.0],
    ]


def test_hf_client_old_request_and_response_remain_valid(monkeypatch):
    trainer = _trainer()
    trainer.teacher_model_servers = {'response': 'http://teacher'}
    trainer.teacher_model_server = None
    captured_payload = {}

    class FakeResponse:
        def __init__(self, content):
            self.content = content

        def raise_for_status(self):
            return None

    def fake_post(url, json, timeout):
        captured_payload.update(json)
        buf = io.BytesIO()
        np.savez(
            buf,
            logprobs_0=np.zeros((2, 2), dtype=np.float32),
            indices_0=np.array([[0, 1], [0, 1]], dtype=np.int64),
            probe_logprobs_0=np.empty((2, 0), dtype=np.float32),
            placebo_logprobs_0=np.full((2,), -np.inf, dtype=np.float32),
            placebo_token_ids_0=np.full((2,), -1, dtype=np.int64),
            lengths=np.array([2], dtype=np.int64),
            success=np.array([True]),
            n_seqs=np.array(1, dtype=np.int64),
        )
        return FakeResponse(buf.getvalue())

    monkeypatch.setattr('requests.post', fake_post)
    outputs = trainer._fetch_teacher_logprobs_hf(
        input_ids_list=[[10, 11, 12]],
        teacher_tags=['response'],
        topk=2,
        max_workers=1,
        labels=[[-100, 11, 12]],
    )

    assert 'position_probe_token_ids_batch' not in captured_payload
    assert len(outputs) == 7
    assert outputs[5] is None


def test_union_hooks_are_strict_noops_when_support_mode_is_default():
    trainer = MegatronGKDTrainer.__new__(MegatronGKDTrainer)
    trainer.gkd_support_mode = 'teacher_topk'
    trainer._union_protocol_checked = False
    encoded_batch = {'sentinel': object()}

    trainer._validate_teacher_student_union_protocol()
    trainer._compute_student_topk_for_teacher_union([encoded_batch])

    assert set(encoded_batch) == {'sentinel'}
    assert trainer._union_protocol_checked is False


def test_identity_protocol_preflight_is_noop_when_control_is_disabled():
    trainer = MegatronGKDTrainer.__new__(MegatronGKDTrainer)
    trainer.gkd_response_all_position_identity_rerouted_gradient = False
    trainer._identity_rerouted_protocol_checked = False

    trainer._validate_identity_rerouted_protocol()

    assert trainer._identity_rerouted_protocol_checked is False


def test_union_student_prepass_keeps_only_detached_global_topk_ids(monkeypatch):
    trainer = MegatronGKDTrainer.__new__(MegatronGKDTrainer)
    trainer.gkd_support_mode = 'teacher_student_union'
    trainer.gkd_student_logits_topk = 2
    trainer.unwrapped_models = [object()]
    trainer._preserve_union_prepass_rng_state = lambda: nullcontext()
    trainer._prepare_batch = lambda batch: batch
    trainer._vocab_parallel_topk = lambda logits, k: torch.topk(logits, k=k, dim=-1)
    logits = torch.tensor([[[0.1, 1.5, -0.2, 0.7]]], requires_grad=True)

    def fake_forward_step_helper(model, data):
        assert model is trainer.unwrapped_models[0]
        assert 'labels' not in data
        assert 'loss_scale' not in data
        return logits

    monkeypatch.setattr(
        'swift.megatron.trainers.gkd_trainer.forward_step_helper',
        fake_forward_step_helper,
    )
    encoded_batch = {
        'input_ids': torch.tensor([[1]]),
        'labels': torch.tensor([[2]]),
        'loss_scale': torch.ones(1, 1),
        'num_samples': 1,
    }

    trainer._compute_student_topk_for_teacher_union([encoded_batch])

    selected = encoded_batch['_gkd_student_topk_indices']
    assert selected.tolist() == [[[1, 3]]]
    assert selected.requires_grad is False
    assert 'teacher_output' not in encoded_batch


def test_union_prepass_restores_cpu_cuda_and_megatron_rng_states(monkeypatch):
    trainer = MegatronGKDTrainer.__new__(MegatronGKDTrainer)
    trainer.device = 0
    initial_cpu_state = torch.get_rng_state().clone()
    initial_cuda_state = torch.tensor([1, 2, 3], dtype=torch.uint8)
    restored_cuda_states = []

    class FakeTracker:
        def __init__(self):
            self.states = {'model-parallel-rng': torch.tensor([4, 5], dtype=torch.uint8)}

        def get_states(self):
            return self.states

        def set_states(self, states):
            self.states = states

    tracker = FakeTracker()
    monkeypatch.setattr(torch.cuda, 'get_rng_state', lambda device: initial_cuda_state.clone())
    monkeypatch.setattr(
        torch.cuda,
        'set_rng_state',
        lambda state, device: restored_cuda_states.append(state.clone()),
    )
    monkeypatch.setattr(
        'swift.megatron.trainers.gkd_trainer.tensor_parallel.get_cuda_rng_tracker',
        lambda: tracker,
    )

    with trainer._preserve_union_prepass_rng_state():
        torch.rand(3)
        tracker.states['model-parallel-rng'].fill_(9)

    assert torch.equal(torch.get_rng_state(), initial_cpu_state)
    assert torch.equal(restored_cuda_states[0], initial_cuda_state)
    assert tracker.states['model-parallel-rng'].tolist() == [4, 5]


def test_union_protocol_preflight_checks_feature_vocab_and_model_family(monkeypatch):
    trainer = MegatronGKDTrainer.__new__(MegatronGKDTrainer)
    trainer.gkd_support_mode = 'teacher_student_union'
    trainer._union_protocol_checked = False
    trainer.device = 'cpu'
    trainer.teacher_model_servers = {'tool_call': 'http://tool', 'response': 'http://response'}
    trainer.teacher_model_server = None
    trainer.template = SimpleNamespace(
        config=SimpleNamespace(
            model_type='qwen3_5',
            vocab_size=None,
            text_config=SimpleNamespace(model_type='qwen3_5_text', vocab_size=248320),
        )
    )
    trainer._get_rollout_group = lambda: 'group'

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                'protocol_features': ['position_probe_token_ids_v1'],
                'vocab_size': 248320,
                'model_type': 'qwen3_5_text',
            }

    monkeypatch.setattr('requests.get', lambda *args, **kwargs: FakeResponse())
    monkeypatch.setattr(torch.distributed, 'get_rank', lambda group=None: 0)
    monkeypatch.setattr(torch.distributed, 'get_global_rank', lambda group, rank: 0)
    monkeypatch.setattr(torch.distributed, 'broadcast', lambda tensor, src, group: tensor)

    trainer._validate_teacher_student_union_protocol()

    assert trainer._union_protocol_checked is True


def test_union_protocol_preflight_rejects_model_family_mismatch(monkeypatch):
    trainer = MegatronGKDTrainer.__new__(MegatronGKDTrainer)
    trainer.gkd_support_mode = 'teacher_student_union'
    trainer._union_protocol_checked = False
    trainer.device = 'cpu'
    trainer.teacher_model_servers = None
    trainer.teacher_model_server = 'http://teacher'
    trainer.template = SimpleNamespace(
        config=SimpleNamespace(model_type='qwen3_5', vocab_size=248320)
    )
    trainer._get_rollout_group = lambda: 'group'

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                'protocol_features': ['position_probe_token_ids_v1'],
                'vocab_size': 248320,
                'model_type': 'llama',
            }

    monkeypatch.setattr('requests.get', lambda *args, **kwargs: FakeResponse())
    monkeypatch.setattr(torch.distributed, 'get_rank', lambda group=None: 0)
    monkeypatch.setattr(torch.distributed, 'get_global_rank', lambda group, rank: 0)
    monkeypatch.setattr(torch.distributed, 'broadcast', lambda tensor, src, group: tensor)

    with pytest.raises(RuntimeError, match='protocol preflight failed'):
        trainer._validate_teacher_student_union_protocol()


@pytest.mark.parametrize('features,passes', [
    (['probe_token_ids', 'probability_matched_placebo_v1'], True),
    (['probe_token_ids'], False),
])
def test_identity_protocol_preflight_requires_probe_and_placebo_features(
    monkeypatch, features, passes
):
    trainer = MegatronGKDTrainer.__new__(MegatronGKDTrainer)
    trainer.gkd_response_all_position_identity_rerouted_gradient = True
    trainer._identity_rerouted_protocol_checked = False
    trainer.device = 'cpu'
    trainer.teacher_model_servers = {
        'tool_call': 'http://tool',
        'response': 'http://response',
    }
    trainer._get_rollout_group = lambda: 'group'
    requested = []

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {'protocol_features': features}

    def fake_get(url, timeout):
        requested.append(url)
        return FakeResponse()

    monkeypatch.setattr('requests.get', fake_get)
    monkeypatch.setattr(torch.distributed, 'get_rank', lambda group=None: 0)
    monkeypatch.setattr(torch.distributed, 'get_global_rank', lambda group, rank: 0)
    monkeypatch.setattr(torch.distributed, 'broadcast', lambda tensor, src, group: tensor)

    if passes:
        trainer._validate_identity_rerouted_protocol()
        assert trainer._identity_rerouted_protocol_checked is True
    else:
        with pytest.raises(RuntimeError, match='protocol preflight failed'):
            trainer._validate_identity_rerouted_protocol()
    assert requested == ['http://response/health']
