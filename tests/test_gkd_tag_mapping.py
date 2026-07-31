from types import SimpleNamespace

import pytest
import torch

from swift.megatron.trainers.gkd_trainer import DataSource, MegatronGKDTrainer


def _trainer() -> MegatronGKDTrainer:
    trainer = MegatronGKDTrainer.__new__(MegatronGKDTrainer)
    trainer.args = SimpleNamespace(context_parallel_size=1)
    trainer.teacher_loss_weights = {'math': 1.0, 'code': 0.0}
    trainer.teacher_model_servers = {'math': 'http://math', 'code': 'http://code'}
    trainer._step = 0
    trainer._cum_exposure_stats = {}
    trainer._monitoring_accumulator = {}
    trainer._get_mode_switch_token_ids = lambda: []
    return trainer


def test_packed_teacher_weights_follow_sample_boundaries():
    trainer = _trainer()
    labels = torch.tensor([[-100, 10, 11, -100, 20, 21, 22]])

    weights = trainer._build_token_weights(
        labels,
        ['math', 'code'],
        sample_lengths=[3, 4],
    )

    assert weights.tolist() == [[1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]]


def test_packed_tag_mask_selects_tokens_from_every_real_sample():
    trainer = _trainer()
    labels = torch.tensor([[-100, 10, 11, -100, 20, 21, 22]])
    valid_mask = labels != -100

    math_mask = trainer._tag_token_mask(
        labels,
        valid_mask,
        ['math', 'code'],
        'math',
        sample_lengths=[3, 4],
    )
    code_mask = trainer._tag_token_mask(
        labels,
        valid_mask,
        ['math', 'code'],
        'code',
        sample_lengths=[3, 4],
    )

    assert math_mask.tolist() == [True, True, False, False, False]
    assert code_mask.tolist() == [False, False, True, True, True]


def test_packed_contribution_stats_count_real_samples_and_tokens():
    trainer = _trainer()
    labels = torch.tensor([[-100, 10, 11, -100, 20, 21, 22]])
    valid_mask = labels != -100
    per_token_jsd = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    stats = {}

    trainer._add_teacher_contribution_stats(
        stats,
        labels,
        valid_mask,
        per_token_jsd,
        ['tool_call', 'response'],
        sample_lengths=[3, 4],
    )

    assert stats['sample_count_toolcall'] == 1.0
    assert stats['sample_count_response'] == 1.0
    assert stats['token_count_toolcall'] == 2.0
    assert stats['token_count_response'] == 3.0
    assert stats['jsd_toolcall_sum'] == 3.0
    assert stats['jsd_response_sum'] == 12.0


def test_packed_contribution_stats_support_math_code_tags():
    trainer = _trainer()
    labels = torch.tensor([[-100, 10, 11, -100, 20, 21, 22]])
    valid_mask = labels != -100
    per_token_jsd = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    stats = {}

    trainer._add_teacher_contribution_stats(
        stats,
        labels,
        valid_mask,
        per_token_jsd,
        ['math', 'code'],
        sample_lengths=[3, 4],
    )

    assert stats['sample_count_math'] == 1.0
    assert stats['sample_count_code'] == 1.0
    assert stats['token_count_math'] == 2.0
    assert stats['token_count_code'] == 3.0
    assert stats['jsd_math_sum'] == 3.0
    assert stats['jsd_code_sum'] == 12.0
    assert stats['teacher_contribution_ratio_math_to_code'] == 0.25


def test_packed_first_token_stats_restart_for_each_sample():
    trainer = _trainer()
    labels = torch.tensor([[-100, 10, 11, -100, 20, 21, 22]])
    valid_mask = labels != -100
    per_token_jsd = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    stats = {}

    trainer._add_localized_jsd_stats(
        stats,
        labels,
        valid_mask,
        per_token_jsd,
        ['tool_call', 'response'],
        sample_lengths=[3, 4],
    )

    assert stats['first1_token_count'] == 2.0
    assert stats['first1_jsd_sum'] == 4.0
    assert stats['first1_toolcall_token_count'] == 1.0
    assert stats['first1_response_token_count'] == 1.0


def test_packed_first_token_stats_support_math_code_tags():
    trainer = _trainer()
    labels = torch.tensor([[-100, 10, 11, -100, 20, 21, 22]])
    valid_mask = labels != -100
    per_token_jsd = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    stats = {}

    trainer._add_localized_jsd_stats(
        stats,
        labels,
        valid_mask,
        per_token_jsd,
        ['math', 'code'],
        sample_lengths=[3, 4],
    )

    assert stats['first1_math_token_count'] == 1.0
    assert stats['first1_code_token_count'] == 1.0
    assert stats['first1_math_jsd_sum'] == 1.0
    assert stats['first1_code_jsd_sum'] == 3.0


def test_cumulative_exposure_supports_math_code_tags():
    trainer = _trainer()
    first = {
        'sample_count_math': 2.0,
        'sample_count_code': 1.0,
        'token_count_math': 10.0,
        'token_count_code': 5.0,
    }
    trainer._add_cumulative_exposure_logs(first)
    assert first['cum_samples_math'] == 2.0
    assert first['cum_samples_code'] == 1.0
    assert first['cum_tokens_math'] == 10.0
    assert first['cum_tokens_code'] == 5.0
    assert first['cum_sample_ratio_math_to_code'] == pytest.approx(2.0)
    assert first['cum_token_ratio_math_to_code'] == pytest.approx(2.0)

    second = {
        'sample_count_math': 1.0,
        'sample_count_code': 3.0,
        'token_count_math': 4.0,
        'token_count_code': 7.0,
    }
    trainer._add_cumulative_exposure_logs(second)
    assert second['cum_samples_math'] == 3.0
    assert second['cum_samples_code'] == 4.0
    assert second['cum_tokens_math'] == 14.0
    assert second['cum_tokens_code'] == 12.0


def test_log_callback_keeps_step_and_cumulative_math_code_exposure(monkeypatch):
    trainer = _trainer()
    monkeypatch.setattr(
        'swift.megatron.trainers.rlhf_mixin.MegatronRLHFTrainer._log_callback',
        lambda self, logs, n_steps: None,
    )
    logs = {
        'sample_count_math': 2.0,
        'sample_count_code': 1.0,
        'token_count_math': 10.0,
        'token_count_code': 5.0,
        'jsd_math_sum': 4.0,
        'jsd_code_sum': 3.0,
    }

    trainer._log_callback(logs, n_steps=1)

    assert logs['sample_count_math'] == 2.0
    assert logs['sample_count_code'] == 1.0
    assert logs['cum_samples_math'] == 2.0
    assert logs['cum_samples_code'] == 1.0
    assert logs['cum_tokens_math'] == 10.0
    assert logs['cum_tokens_code'] == 5.0
    assert logs['teacher_contribution_ratio_math_to_code'] == pytest.approx(4 / 3)


def test_cumulative_exposure_preserves_legacy_toolcall_keys():
    trainer = _trainer()
    trainer.teacher_model_servers = {
        'tool_call': 'http://tool',
        'response': 'http://response',
    }
    logs = {
        'sample_count_toolcall': 3.0,
        'sample_count_response': 2.0,
        'token_count_toolcall': 6.0,
        'token_count_response': 12.0,
    }

    trainer._add_cumulative_exposure_logs(logs)

    assert logs['cum_samples_toolcall'] == 3.0
    assert logs['cum_samples_response'] == 2.0
    assert logs['cum_tokens_toolcall'] == 6.0
    assert logs['cum_tokens_response'] == 12.0
    assert logs['cum_sample_ratio_toolcall_to_response'] == pytest.approx(1.5)
    assert logs['cum_token_ratio_toolcall_to_response'] == pytest.approx(0.5)


def test_monitoring_accumulator_weights_dynamic_tag_metrics(monkeypatch):
    trainer = _trainer()
    monkeypatch.setattr(
        'swift.megatron.trainers.gkd_trainer.is_last_rank', lambda: True
    )
    trainer._accumulate_monitoring_metrics({
        'step': 3,
        'data_source': 'student',
        '_num_tokens': 5,
        '_valid_teacher_tokens': 5,
        '_valid_teacher_tokens_math': 2,
        '_valid_teacher_tokens_code': 3,
        'student_entropy_math': 1.0,
        'student_entropy_code': 4.0,
    })

    accumulator = trainer._monitoring_accumulator[(3, 'student')]
    assert accumulator['_valid_teacher_tokens_math'] == 2
    assert accumulator['_valid_teacher_tokens_code'] == 3
    assert accumulator['_metrics']['student_entropy_math'] == {'sum': 2.0, 'weight': 2}
    assert accumulator['_metrics']['student_entropy_code'] == {'sum': 12.0, 'weight': 3}


def test_monitoring_metrics_emit_dynamic_math_code_fields():
    trainer = _trainer()
    trainer.gkd_monitoring = True
    trainer.gkd_diag_topk = 2
    trainer._vocab_parallel_topk = lambda logits, k: torch.topk(logits, k=k, dim=-1)
    labels = torch.tensor([[-100, 10, 11, -100, 20, 21, 22]])
    mask = labels != -100
    student_logits = torch.tensor([[[0.1, 0.2, 0.3, 0.4]] * labels.shape[1]])
    teacher_indices = torch.tensor([[[3, 2]] * labels.shape[1]])
    teacher_logprobs = torch.tensor([[[-0.2, -1.0]] * labels.shape[1]])

    metrics = trainer._compute_monitoring_metrics(
        student_logits,
        teacher_logprobs,
        teacher_indices,
        mask,
        DataSource.STUDENT,
        labels=labels,
        teacher_tags=['math', 'code'],
        sample_lengths=[3, 4],
    )

    assert metrics['_valid_teacher_tokens_math'] == 2
    assert metrics['_valid_teacher_tokens_code'] == 3
    assert 'student_entropy_math' in metrics
    assert 'student_entropy_code' in metrics
    assert 'student_entropy_toolcall' not in metrics


def test_metric_suffix_preserves_legacy_toolcall_name():
    trainer = _trainer()
    assert trainer._metric_tag_suffix('tool_call') == 'toolcall'
    assert trainer._metric_tag_suffix('response') == 'response'
    assert trainer._metric_tag_suffix('Math Expert') == 'math_expert'


def test_packed_entries_preserve_four_real_samples():
    trainer = _trainer()
    labels = torch.tensor([[-100, 10, -100, 20, -100, 30, -100, 40]])
    valid_mask = labels != -100

    entries = trainer._sample_entries(
        labels,
        valid_mask,
        sample_lengths=[2, 2, 2, 2],
    )

    assert [sample_idx for sample_idx, _, _ in entries] == [0, 1, 2, 3]
    assert [positions.tolist() for _, _, positions in entries] == [[1], [3], [5], [7]]


def test_non_packed_tag_mapping_keeps_row_semantics():
    trainer = _trainer()
    labels = torch.tensor([[-100, 10, 11], [-100, 20, 21]])
    valid_mask = labels != -100

    tool_mask = trainer._tag_token_mask(
        labels,
        valid_mask,
        ['tool_call', 'response'],
        'tool_call',
        sample_lengths=[3, 3],
    )

    assert tool_mask.tolist() == [True, True, False, False]
