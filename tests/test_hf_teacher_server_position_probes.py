import importlib.util
import inspect
import io
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch


SERVER_PATH = Path(__file__).resolve().parents[1] / 'code' / 'teacher_server' / 'hf_teacher_server.py'
pytestmark = pytest.mark.skipif(
    not SERVER_PATH.is_file(),
    reason='project-local HF teacher server is not available',
)


def _load_server_module():
    spec = importlib.util.spec_from_file_location('hf_teacher_server_for_union_test', SERVER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_position_probe_gather_matches_full_logsoftmax_exactly():
    server = _load_server_module()
    logits = torch.tensor([
        [0.1, 0.5, -0.2, 1.2, 0.3],
        [1.1, -0.4, 0.8, 0.0, 0.2],
    ])
    log_probs = torch.log_softmax(logits, dim=-1)
    probe_ids = [[3, 1, 4], [0, 2, 3]]

    actual = server._gather_position_probe_logprobs(log_probs, probe_ids)
    expected = torch.stack((
        log_probs[0, torch.tensor(probe_ids[0])],
        log_probs[1, torch.tensor(probe_ids[1])],
    ))

    assert torch.equal(actual, expected)


def test_existing_server_helper_positional_arguments_keep_their_order():
    server = _load_server_module()

    for function_name in ('_batch_forward', '_process_adaptive', '_process_request'):
        names = list(inspect.signature(getattr(server, function_name)).parameters)
        assert names[:6] == [
            'input_ids_list' if function_name != '_process_request' else 'input_ids_batch',
            'topk',
            'logits_to_keep_list',
            'probe_token_ids',
            'placebo_anchor_token_id',
            'placebo_banned_token_ids',
        ]
        assert names[6] == 'position_probe_token_ids_batch'


def test_position_probe_gather_rejects_vocab_mismatch():
    server = _load_server_module()
    with pytest.raises(ValueError, match='outside teacher vocabulary'):
        server._gather_position_probe_logprobs(
            torch.log_softmax(torch.zeros(1, 4), dim=-1),
            [[4]],
        )


def test_old_serialized_response_has_no_position_probe_field():
    server = _load_server_module()
    result = [(
        np.zeros((2, 2), dtype=np.float32),
        np.zeros((2, 2), dtype=np.int64),
        np.zeros((2, 0), dtype=np.float32),
        np.zeros((2,), dtype=np.float32),
        np.full((2,), -1, dtype=np.int64),
        2,
        True,
    )]

    data = np.load(io.BytesIO(server._serialize_results(result)), allow_pickle=False)

    assert 'position_probe_logprobs_0' not in data.files
    assert set(data.files) == {
        'logprobs_0',
        'indices_0',
        'probe_logprobs_0',
        'placebo_logprobs_0',
        'placebo_token_ids_0',
        'lengths',
        'success',
        'n_seqs',
    }


def test_new_serialized_response_contains_position_probe_field():
    server = _load_server_module()
    position_probe_lp = np.array([[-1.0, -2.0], [-3.0, -4.0]], dtype=np.float32)
    result = [(
        np.zeros((2, 2), dtype=np.float32),
        np.zeros((2, 2), dtype=np.int64),
        np.zeros((2, 0), dtype=np.float32),
        position_probe_lp,
        np.zeros((2,), dtype=np.float32),
        np.full((2,), -1, dtype=np.int64),
        2,
        True,
    )]

    data = np.load(io.BytesIO(server._serialize_results(result)), allow_pickle=False)

    assert np.array_equal(data['position_probe_logprobs_0'], position_probe_lp)


def test_optional_position_probes_do_not_change_existing_teacher_outputs(monkeypatch):
    server = _load_server_module()
    server.device = torch.device('cpu')
    server.model_dtype = torch.float32

    class FakeModel:
        def __call__(self, input_ids, **kwargs):
            batch_size, seq_len = input_ids.shape
            vocab_axis = torch.arange(6, dtype=torch.float32).view(1, 1, 6)
            position_axis = torch.arange(seq_len, dtype=torch.float32).view(1, seq_len, 1)
            logits = vocab_axis + position_axis + input_ids.float().unsqueeze(-1) * 0.01
            logits = logits.expand(batch_size, -1, -1)
            keep = kwargs.get('logits_to_keep')
            if keep:
                logits = logits[:, -keep:]
            return SimpleNamespace(logits=logits)

    class FakeCalibrator:
        def update(self, *args, **kwargs):
            return None

    server.model = FakeModel()
    server.calibrator = FakeCalibrator()
    monkeypatch.setattr(server.torch.cuda, 'reset_peak_memory_stats', lambda device: None)
    monkeypatch.setattr(server.torch.cuda, 'memory_allocated', lambda device: 0)
    monkeypatch.setattr(server.torch.cuda, 'max_memory_allocated', lambda device: 0)
    monkeypatch.setattr(server.torch.cuda, 'empty_cache', lambda: None)
    monkeypatch.setattr(server.torch.amp, 'autocast', lambda *args, **kwargs: nullcontext())

    legacy = server._batch_forward(
        [[1, 2, 3]],
        topk=2,
        logits_to_keep_list=[3],
        probe_token_ids=[4],
    )[0]
    with_union_probe = server._batch_forward(
        [[1, 2, 3]],
        topk=2,
        logits_to_keep_list=[3],
        probe_token_ids=[4],
        position_probe_token_ids_batch=[[[0, 3], [1, 4]]],
    )[0]

    assert np.array_equal(legacy[0], with_union_probe[0])
    assert np.array_equal(legacy[1], with_union_probe[1])
    assert np.array_equal(legacy[2], with_union_probe[2])
    assert legacy[3] is None
    base_log_probs = torch.log_softmax(torch.arange(6, dtype=torch.float32), dim=-1).numpy()
    expected_position_lp = np.array([
        [base_log_probs[0], base_log_probs[3]],
        [base_log_probs[1], base_log_probs[4]],
    ])
    assert with_union_probe[3].shape == (2, 2)
    assert np.allclose(with_union_probe[3], expected_position_lp)
