import importlib.util
from pathlib import Path

import pytest
import torch


ANALYSIS_DIR = Path(__file__).resolve().parents[1] / "analysis_scripts"
if not ANALYSIS_DIR.is_dir():
    ANALYSIS_DIR = Path(__file__).resolve().parents[1] / "analysis"
SCRIPT = ANALYSIS_DIR / "gradient_matched_placebo_audit.py"
SPEC = importlib.util.spec_from_file_location("gradient_matched_placebo_audit", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_vectorized_candidate_descents_match_scalar_support_computation():
    torch.manual_seed(31)
    student_logits = torch.randn(41)
    teacher_logits = torch.randn(41)
    teacher_logprobs = torch.log_softmax(teacher_logits, dim=-1)
    support_ids = torch.topk(teacher_logits, k=7).indices

    actual = MODULE._candidate_descents(
        student_logits,
        teacher_logprobs,
        support_ids,
        beta=0.5,
        temperature=0.9,
        chunk_size=11,
    )
    for candidate in (0, 8, 19, 40):
        ids = torch.cat([support_ids, torch.tensor([candidate])])
        _, expected = MODULE._jsd_and_tool_descent(
            student_logits[ids],
            teacher_logprobs[ids],
            len(ids) - 1,
            beta=0.5,
            temperature=0.9,
        )
        assert actual[candidate].item() == pytest.approx(expected, abs=1e-8)


def test_joint_selector_recovers_exact_synthetic_non_tool_match():
    teacher_logits = torch.tensor([8.0, 7.0, 1.0, 0.0, -7.0, -7.0, -9.0])
    student_logits = torch.tensor([1.0, 1.0, 0.0, 0.0, 5.0, 5.0, -2.0])
    allowed = torch.zeros(7, dtype=torch.bool)
    allowed[5] = True
    allowed[6] = True

    result = MODULE.score_matchability(
        student_logits,
        teacher_logits,
        tool_token_id=4,
        target_token_id=3,
        allowed_candidate_mask=allowed,
        topk=2,
        beta=0.5,
        temperature=0.9,
        chunk_size=3,
    )

    selected = result["selected"]["joint_probability_descent"]
    assert result["primary_matchability_pair"] is True
    assert selected["token_id"] == 5
    assert selected["teacher_logprob_abs_delta"] == pytest.approx(0.0)
    assert selected["student_logprob_abs_delta"] == pytest.approx(0.0)
    assert selected["descent_relative_error"] == pytest.approx(0.0, abs=3e-6)
    assert selected["within_strict_caliper"] is True


def test_target_and_teacher_topk_are_never_selected():
    teacher_logits = torch.tensor([8.0, 7.0, 1.0, 0.0, -7.0, -7.2, -7.4])
    student_logits = torch.tensor([1.0, 1.0, 0.0, 5.0, 5.0, 4.8, 4.7])
    allowed = torch.ones(7, dtype=torch.bool)

    result = MODULE.score_matchability(
        student_logits,
        teacher_logits,
        tool_token_id=4,
        target_token_id=3,
        allowed_candidate_mask=allowed,
        topk=2,
        temperature=0.9,
        chunk_size=4,
    )

    for selector in result["selected"].values():
        assert selector["token_id"] not in {0, 1, 3, 4}


def test_candidate_mask_excludes_padded_model_output_coordinates():
    class FakeTokenizer:
        all_special_ids = []

        def __len__(self):
            return 4

        def encode(self, text, add_special_tokens=False):
            return []

        def convert_ids_to_tokens(self, token_ids):
            pieces = ["alpha", "beta", "tool_name", "!"]
            return [pieces[token_id] for token_id in token_ids]

    mask, policy = MODULE.build_allowed_candidate_mask(FakeTokenizer(), 6)

    assert mask.tolist() == [True, True, False, False, False, False]
    assert policy["tokenizer_size"] == 4
    assert policy["padded_output_count"] == 2
