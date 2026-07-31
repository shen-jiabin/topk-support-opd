from types import SimpleNamespace

import torch

from swift.megatron.trainers.gkd_trainer import MegatronGKDTrainer


def _trainer(scope: str, k: int = 2) -> MegatronGKDTrainer:
    trainer = MegatronGKDTrainer.__new__(MegatronGKDTrainer)
    trainer.args = SimpleNamespace(context_parallel_size=1)
    trainer.gkd_jsd_clamp_factor = 1.0
    trainer.gkd_jsd_clamp_scope = scope
    trainer.gkd_jsd_clamp_k = k
    return trainer


def test_entry_k_scope_selects_first_k_loss_tokens_per_sample():
    trainer = _trainer('entry_k', 2)
    labels = torch.tensor([[-100, 5, 6, 7, -100], [8, -100, 9, 10, 11]])
    mask = labels != -100

    scope_mask = trainer._build_jsd_clamp_scope_mask(labels, mask)

    assert scope_mask.tolist() == [True, True, False, True, True, False, False]


def test_random_k_scope_is_count_matched_per_sample():
    trainer = _trainer('random_k', 2)
    labels = torch.tensor([[-100, 5, 6, 7, -100], [8, -100, 9, 10, 11]])
    mask = labels != -100

    scope_mask = trainer._build_jsd_clamp_scope_mask(labels, mask)

    assert scope_mask.shape == (7, )
    assert int(scope_mask.sum()) == 4


def test_random_k_scope_does_not_degenerate_to_entry_k():
    trainer = _trainer('random_k', 4)
    labels = torch.arange(150).reshape(3, 50)
    mask = labels != -100

    scope_mask = trainer._build_jsd_clamp_scope_mask(labels, mask).reshape_as(labels)

    assert scope_mask.sum(dim=1).tolist() == [4, 4, 4]
    assert scope_mask[:, :4].sum().item() < 12
    assert scope_mask[:, 10:].sum().item() > 0


def test_entry_k_scope_resets_at_packed_sample_boundaries():
    trainer = _trainer('entry_k', 2)
    labels = torch.tensor([[-100, 5, 6, 7, -100, 8, -100, 9, 10]])
    mask = labels != -100

    scope_mask = trainer._build_jsd_clamp_scope_mask(
        labels,
        mask,
        sample_lengths=[4, 5],
    )

    assert scope_mask.tolist() == [True, True, False, True, True, False]


def test_random_k_scope_is_count_matched_for_packed_samples():
    trainer = _trainer('random_k', 2)
    labels = torch.tensor([[-100, 5, 6, 7, -100, 8, -100, 9, 10]])
    mask = labels != -100

    scope_mask = trainer._build_jsd_clamp_scope_mask(
        labels,
        mask,
        sample_lengths=[4, 5],
    )

    assert int(scope_mask[:3].sum()) == 2
    assert int(scope_mask[3:].sum()) == 2


def test_random_k_scope_is_equivalent_across_packed_and_non_packed_layouts():
    trainer = _trainer('random_k', 2)
    packed_labels = torch.tensor([[-100, 5, 6, 7, -100, 8, -100, 9, 10]])
    non_packed_labels = torch.tensor([
        [-100, 5, 6, 7, -100],
        [-100, 8, -100, 9, 10],
    ])

    packed_scope = trainer._build_jsd_clamp_scope_mask(
        packed_labels,
        packed_labels != -100,
        sample_lengths=[4, 5],
    )
    non_packed_scope = trainer._build_jsd_clamp_scope_mask(
        non_packed_labels,
        non_packed_labels != -100,
        sample_lengths=[4, 5],
    )

    assert packed_scope.tolist() == non_packed_scope.tolist()


def test_targeted_scope_uses_all_tokens_in_samples_shorter_than_k():
    trainer = _trainer('entry_k', 3)
    labels = torch.tensor([[-100, 5, -100, 6, 7, 8]])
    mask = labels != -100

    scope_mask = trainer._build_jsd_clamp_scope_mask(
        labels,
        mask,
        sample_lengths=[2, 4],
    )

    assert scope_mask.tolist() == [True, True, True, True]


def test_targeted_soft_clamp_only_compresses_eligible_tokens():
    trainer = _trainer('entry_k', 2)
    labels = torch.tensor([[-100, 1, 2, 3], [4, 5, 6, -100]])
    mask = labels != -100
    jsd = torch.tensor([20.0, 20.0, 1.0, 20.0, 20.0, 1.0])
    stats = {}

    adjusted, clamp_mask = trainer._apply_soft_clamp(jsd, stats, labels, mask, int(jsd.numel()))

    assert clamp_mask.tolist() == [True, True, False, True, True, False]
    assert adjusted[2].item() == 1.0
    assert adjusted[5].item() == 1.0
    assert abs(stats['clamp_scope_ratio'] - 4 / 6) < 1e-6
    assert abs(stats['clamp_ratio_in_scope'] - 1.0) < 1e-6
    assert stats['clamp_scope_eligible_count'] == 4.0
    assert stats['clamp_scope_sample_count'] == 2.0


def test_full_soft_clamp_ignores_sample_boundaries():
    trainer = _trainer('all', 2)
    labels = torch.tensor([[-100, 1, 2, -100, 3, 4]])
    mask = labels != -100
    jsd = torch.tensor([20.0, 1.0, 20.0, 1.0])
    stats = {}

    adjusted, clamp_mask = trainer._apply_soft_clamp(
        jsd,
        stats,
        labels,
        mask,
        int(jsd.numel()),
        sample_lengths=[3, 3],
    )

    assert clamp_mask.tolist() == [True, False, True, False]
    assert adjusted.tolist() == [10.5, 1.0, 10.5, 1.0]
    assert stats['clamp_scope_ratio'] == 1.0
    assert 'clamp_scope_sample_count' not in stats


def test_targeted_soft_clamp_reports_packed_sample_budget():
    trainer = _trainer('entry_k', 2)
    labels = torch.tensor([[-100, 1, 2, 3, -100, 4, 5, 6]])
    mask = labels != -100
    jsd = torch.tensor([20.0, 20.0, 1.0, 20.0, 20.0, 1.0])
    stats = {}

    _, clamp_mask = trainer._apply_soft_clamp(
        jsd,
        stats,
        labels,
        mask,
        int(jsd.numel()),
        sample_lengths=[4, 4],
    )

    assert clamp_mask.tolist() == [True, True, False, True, True, False]
    assert stats['clamp_scope_eligible_count'] == 4.0
    assert stats['clamp_scope_sample_count'] == 2.0


def test_diagnostic_entries_split_padding_free_packed_samples():
    trainer = _trainer('all')
    labels = torch.tensor([[-100, 5, 6, -100, 7, -100, 8]])
    mask = labels != -100
    diag_labels_list = [[-100, 5, 6], [-100, 7, -100, 8]]
    diag_sample_lengths = [3, 4]

    entries = trainer._diagnostic_sample_entries(labels, mask, diag_labels_list, diag_sample_lengths)

    assert [(sample_idx, row_idx, positions.tolist()) for sample_idx, row_idx, positions in entries] == [
        (0, 0, [1, 2]),
        (1, 0, [4, 6]),
    ]
