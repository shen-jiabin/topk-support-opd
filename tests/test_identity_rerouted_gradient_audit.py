import importlib.util
from pathlib import Path

import pytest
import torch


ANALYSIS_DIR = Path(__file__).resolve().parents[1] / "analysis_scripts"
if not ANALYSIS_DIR.is_dir():
    ANALYSIS_DIR = Path(__file__).resolve().parents[1] / "analysis"
SCRIPT = ANALYSIS_DIR / "identity_rerouted_gradient_audit.py"
SPEC = importlib.util.spec_from_file_location("identity_rerouted_gradient_audit", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_rerouted_control_exactly_preserves_logit_gradient_coefficients():
    teacher_logits = torch.tensor(
        [8.0, 7.0, 1.0, 0.0, -1.0, -2.0, -5.0, -7.0, -7.0, -8.0]
    )
    student_logits = torch.tensor(
        [1.0, 1.0, 0.0, 0.0, -1.0, -2.0, -3.0, 4.0, 5.0, -4.0]
    )
    allowed = torch.zeros(10, dtype=torch.bool)
    allowed[7] = True
    allowed[9] = True
    output_weight = torch.randn(10, 6)

    result = MODULE.score_identity_rerouting(
        student_logits,
        teacher_logits,
        tool_token_id=8,
        target_token_id=9,
        allowed_candidate_mask=allowed,
        output_weight=output_weight,
        topk=2,
        beta=0.5,
        temperature=0.9,
    )

    assert result["candidate"]["token_id"] == 7
    assert result["eligible_for_rerouting"] is True
    assert result["passes_equivalence_gate"] is True
    assert result["exact_loss"] == result["rerouted_loss"]
    assert result["exact_tool_descent"] == result["rerouted_candidate_descent"]
    assert result["support_gradient_max_abs_error"] == 0.0
    assert result["rerouted_tool_gradient_abs"] == 0.0
    assert result["exact_candidate_gradient_abs"] == 0.0
    assert result["logit_gradient_l1_relative_error"] == 0.0
    assert result["logit_gradient_l2_relative_error"] == 0.0


def test_candidate_selection_excludes_topk_tool_and_target():
    teacher_logits = torch.tensor([9.0, 8.0, 1.0, -4.0, -6.0, -6.0, -6.1])
    teacher_logprobs = torch.log_softmax(teacher_logits, dim=-1)
    allowed = torch.ones(7, dtype=torch.bool)

    selected = MODULE._select_probability_matched_candidate(
        teacher_logprobs,
        torch.tensor([0, 1]),
        allowed,
        tool_token_id=4,
        target_token_id=5,
    )

    assert selected == 6


def test_tool_already_in_topk_is_ineligible_without_synthetic_rerouting():
    teacher_logits = torch.tensor([9.0, 8.0, 7.0, 0.0, -1.0])
    student_logits = torch.tensor([1.0, 1.0, 5.0, 0.0, -1.0])

    result = MODULE.score_identity_rerouting(
        student_logits,
        teacher_logits,
        tool_token_id=2,
        target_token_id=3,
        allowed_candidate_mask=torch.ones(5, dtype=torch.bool),
        topk=3,
    )

    assert result["tool_in_teacher_topk"] is True
    assert result["eligible_for_rerouting"] is False
    assert result["primary_pair"] is False
    assert "candidate" not in result


def test_jsd_rejects_invalid_hyperparameters():
    support = torch.tensor([1.0, 0.0])
    with pytest.raises(ValueError):
        MODULE._jsd_loss(support, support, beta=0.0, temperature=0.9)
    with pytest.raises(ValueError):
        MODULE._jsd_loss(support, support, beta=0.5, temperature=0.0)
