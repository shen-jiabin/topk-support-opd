"""
Lightweight HF-based teacher logprobs server for GKD training.

Replaces vLLM for teacher forward pass. Key advantages:
- No KV cache allocation/management overhead
- No chunked prefill scheduling bottleneck
- Binary (numpy) responses instead of JSON (~6x smaller)
- Batch forward for better GPU utilization
- logits_to_keep to skip prompt logits computation

Usage:
    CUDA_VISIBLE_DEVICES=4,5,6,7 python hf_teacher_server.py \
        --model /path/to/teacher --port 8000 --dtype bfloat16 --device-map auto
"""

import argparse
import asyncio
import gc
import io
import logging
import time
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, Response
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
logger = logging.getLogger('hf_teacher_server')

app = FastAPI(title='HF Teacher Logprobs Server')

model = None
model_dtype = None
model_name = None
device = None
calibrator = None
gpu_lock = None
server_max_model_len = None


# ============================================================
# Memory Calibrator
# ============================================================

class MemoryCalibrator:
    """Adaptive memory management via warmup calibration + runtime refinement.

    Startup: dummy forward to measure bytes_per_token → initial estimated_bs.
    Runtime: actual forwards continuously update the estimate.
    OOM auto-split is the fallback when estimation is off.
    """

    def __init__(self):
        self.bytes_per_token = None
        self.estimated_bs = 1
        self._device = None

    def warmup(self, model, dev, warmup_len=1024):
        self._device = dev
        torch.cuda.reset_peak_memory_stats(dev)
        base = torch.cuda.memory_allocated(dev)

        dummy = torch.zeros(1, warmup_len, dtype=torch.long, device=dev)
        attention_mask = torch.ones(1, warmup_len, dtype=torch.long, device=dev)
        with torch.no_grad():
            model(dummy, attention_mask=attention_mask, use_cache=False)

        peak = torch.cuda.max_memory_allocated(dev)
        self.bytes_per_token = (peak - base) / warmup_len

        del dummy, attention_mask
        torch.cuda.empty_cache()

        free, _ = torch.cuda.mem_get_info(dev)
        self.estimated_bs = max(1, int(free * 0.85 / (self.bytes_per_token * warmup_len)))

        logger.info(
            f'Warmup done: bytes_per_token={self.bytes_per_token:.0f}, '
            f'initial estimated_bs={self.estimated_bs} '
            f'(free={free/1024**3:.1f}GB, warmup_len={warmup_len})')

    def estimate_max_batch(self, seq_lens):
        if self.bytes_per_token is None:
            return 1
        free, _ = torch.cuda.mem_get_info(self._device)
        max_len = max(seq_lens)
        per_seq = self.bytes_per_token * max_len
        return max(1, int(free * 0.85 / per_seq))

    def update(self, batch_size, max_seq_len, peak_allocated, base_allocated):
        total_tokens = batch_size * max_seq_len
        if total_tokens == 0:
            return
        measured = (peak_allocated - base_allocated) / total_tokens
        if self.bytes_per_token is None:
            self.bytes_per_token = measured
        else:
            self.bytes_per_token = max(self.bytes_per_token, measured)

        free, _ = torch.cuda.mem_get_info(self._device)
        new_est = max(1, int(free * 0.85 / (self.bytes_per_token * max_seq_len)))
        if new_est != self.estimated_bs:
            logger.info(f'Calibrator update: estimated_bs {self.estimated_bs} → {new_est} '
                        f'(bytes_per_token={self.bytes_per_token:.0f})')
            self.estimated_bs = new_est


# ============================================================
# Request / Response Models
# ============================================================

class BatchLogprobsRequest(BaseModel):
    input_ids_batch: List[List[int]]
    topk: int = 64
    logits_to_keep_list: Optional[List[int]] = None
    probe_token_ids: Optional[List[int]] = None
    # Optional per-sequence, per-output-position token ids.  This is used by
    # exact teacher-top-k union student-top-k distillation.  Omitting the field
    # preserves the original request and response protocol.
    position_probe_token_ids_batch: Optional[List[List[List[int]]]] = None
    placebo_anchor_token_id: Optional[int] = None
    placebo_banned_token_ids: Optional[List[int]] = None


# ============================================================
# Core Forward Logic
# ============================================================

def _gather_position_probe_logprobs(log_probs, position_probe_token_ids):
    """Gather exact log-probabilities for position-specific token ids."""
    if position_probe_token_ids is None:
        return None
    probe_ids = torch.as_tensor(
        position_probe_token_ids, dtype=torch.long, device=log_probs.device)
    if probe_ids.dim() != 2 or probe_ids.shape[0] != log_probs.shape[0]:
        raise ValueError(
            'Each position_probe_token_ids entry must have shape '
            f'[out_len, k], got {tuple(probe_ids.shape)} for out_len={log_probs.shape[0]}.')
    if probe_ids.shape[1] == 0:
        raise ValueError('position_probe_token_ids must contain at least one token per position.')
    vocab_size = log_probs.shape[-1]
    if ((probe_ids < 0) | (probe_ids >= vocab_size)).any():
        bad_id = int(probe_ids[((probe_ids < 0) | (probe_ids >= vocab_size))][0].item())
        raise ValueError(
            f'position probe token id {bad_id} is outside teacher vocabulary size {vocab_size}. '
            'Teacher and student must use the same tokenizer/vocabulary.')
    return torch.gather(log_probs, dim=-1, index=probe_ids)

def _nearest_probability_tail_token(
    log_probs,
    topk_indices,
    anchor_token_id,
    banned_token_ids=None,
    position_banned_token_ids=None,
    vocab_chunk_size=4096,
):
    """Choose a non-top-k token with teacher log-probability nearest to an anchor.

    The search is chunked over the vocabulary to avoid allocating another full
    ``[positions, vocab]`` tensor. Ties keep the lower token id because chunks
    are visited in ascending order and updates use a strict comparison.
    """
    n_positions, vocab_size = log_probs.shape
    if not 0 <= int(anchor_token_id) < vocab_size:
        raise ValueError(
            f'placebo_anchor_token_id={anchor_token_id} outside vocabulary size {vocab_size}')
    if n_positions == 0:
        return (
            torch.empty(0, dtype=log_probs.dtype, device=log_probs.device),
            torch.empty(0, dtype=torch.long, device=log_probs.device),
        )

    banned = {
        int(token_id)
        for token_id in (banned_token_ids or [])
        if 0 <= int(token_id) < vocab_size
    }
    banned.add(int(anchor_token_id))
    if position_banned_token_ids is not None:
        position_banned_token_ids = torch.as_tensor(
            position_banned_token_ids, dtype=torch.long, device=log_probs.device)
        if position_banned_token_ids.shape != (n_positions,):
            raise ValueError(
                'position_banned_token_ids must contain one id per output position, '
                f'got {tuple(position_banned_token_ids.shape)} for {n_positions} positions.')
    anchor_logprobs = log_probs[:, int(anchor_token_id)]
    best_delta = torch.full_like(anchor_logprobs, float('inf'))
    best_logprobs = torch.full_like(anchor_logprobs, float('-inf'))
    best_token_ids = torch.full(
        (n_positions,), -1, dtype=torch.long, device=log_probs.device)
    row_ids = torch.arange(n_positions, device=log_probs.device)

    for start in range(0, vocab_size, vocab_chunk_size):
        end = min(start + vocab_chunk_size, vocab_size)
        chunk = log_probs[:, start:end]
        delta = (chunk - anchor_logprobs.unsqueeze(-1)).abs()

        banned_in_chunk = [token_id - start for token_id in banned if start <= token_id < end]
        if banned_in_chunk:
            delta[:, banned_in_chunk] = float('inf')

        topk_local = topk_indices - start
        topk_in_chunk = (topk_local >= 0) & (topk_local < end - start)
        if topk_in_chunk.any():
            topk_rows = row_ids.unsqueeze(-1).expand_as(topk_local)
            delta[topk_rows[topk_in_chunk], topk_local[topk_in_chunk]] = float('inf')

        if position_banned_token_ids is not None:
            local_banned = position_banned_token_ids - start
            position_banned_in_chunk = (local_banned >= 0) & (local_banned < end - start)
            if position_banned_in_chunk.any():
                delta[
                    row_ids[position_banned_in_chunk],
                    local_banned[position_banned_in_chunk],
                ] = float('inf')

        chunk_delta, chunk_local_ids = delta.min(dim=-1)
        improve = chunk_delta < best_delta
        if improve.any():
            global_ids = chunk_local_ids + start
            best_delta = torch.where(improve, chunk_delta, best_delta)
            best_token_ids = torch.where(improve, global_ids, best_token_ids)
            selected_logprobs = chunk[row_ids, chunk_local_ids]
            best_logprobs = torch.where(improve, selected_logprobs, best_logprobs)
        del delta

    if (best_token_ids < 0).any() or not torch.isfinite(best_logprobs).all():
        raise RuntimeError('Could not find a finite probability-matched placebo token.')
    return best_logprobs, best_token_ids


def _batch_forward(
    input_ids_list,
    topk,
    logits_to_keep_list,
    probe_token_ids=None,
    placebo_anchor_token_id=None,
    placebo_banned_token_ids=None,
    position_probe_token_ids_batch=None,
):
    """Pad + batch forward + per-sequence topk extraction.

    When logits_to_keep is used, sequences are LEFT-padded so that all real
    content ends at position max_len-1. This ensures logits_to_keep returns
    logits for actual tokens (not padding) for all sequences in the batch.

    Returns list of
    ``(logprobs, indices, probe_logprobs, position_probe_logprobs,
    placebo_logprobs, placebo_token_ids, seq_out_len)`` tuples.  The
    position-specific array is ``None`` when it was not requested.
    """
    n = len(input_ids_list)
    seq_lens = [len(ids) for ids in input_ids_list]
    max_len = max(seq_lens)

    keeps = logits_to_keep_list if logits_to_keep_list else [0] * n
    for seq_len, keep in zip(seq_lens, keeps):
        if keep < 0 or keep > seq_len:
            raise ValueError(f'logits_to_keep must be in [0, {seq_len}], got {keep}')

    # A zero keep requests the full sequence. If it is mixed with positive
    # keeps, retain enough trailing logits to serve both request types.
    mixed_full_and_tail = any(keep == 0 for keep in keeps) and any(keep > 0 for keep in keeps)
    effective_keeps = [seq_len if keep == 0 and mixed_full_and_tail else keep
                       for seq_len, keep in zip(seq_lens, keeps)]
    max_keep = max(effective_keeps)
    use_left_pad = max_keep > 0

    padded = torch.zeros(n, max_len, dtype=torch.long, device=device)
    attention_mask = torch.zeros(n, max_len, dtype=torch.long, device=device)
    for i, ids in enumerate(input_ids_list):
        sl = len(ids)
        if use_left_pad:
            offset = max_len - sl
            padded[i, offset:] = torch.tensor(ids, dtype=torch.long, device=device)
            attention_mask[i, offset:] = 1
        else:
            padded[i, :sl] = torch.tensor(ids, dtype=torch.long, device=device)
            attention_mask[i, :sl] = 1

    # Qwen2/Qwen2.5 does not derive padding-aware position IDs inside forward.
    # Reset every real sequence to position zero so a sample has the same
    # logits alone and in a mixed-length left-padded batch.
    position_ids = attention_mask.cumsum(dim=-1) - 1
    position_ids.masked_fill_(attention_mask == 0, 0)

    torch.cuda.reset_peak_memory_stats(device)
    base_allocated = torch.cuda.memory_allocated(device)

    with torch.no_grad(), torch.amp.autocast('cuda', dtype=model_dtype):
        kwargs = dict(attention_mask=attention_mask, position_ids=position_ids, use_cache=False)
        if max_keep > 0:
            kwargs['logits_to_keep'] = max_keep
        out = model(padded, **kwargs)

    peak_allocated = torch.cuda.max_memory_allocated(device)
    calibrator.update(n, max_len, peak_allocated, base_allocated)

    results = []
    for i in range(n):
        seq_len = seq_lens[i]
        keep = keeps[i]

        if keep > 0:
            # With left-padding + logits_to_keep=max_keep:
            # out.logits shape: [batch, max_keep, vocab]
            # The last max_keep positions of the padded tensor are [max_len-max_keep, max_len-1]
            # With left-padding, sequence i's real content ends at max_len-1,
            # so the last max_keep positions are all real tokens (if max_keep <= seq_len).
            # For this sequence's `keep` positions, they are at [max_keep-keep, max_keep-1].
            # Drop the last position (predicts beyond input).
            out_len = keep - 1
            logits_i = out.logits[i, max_keep - keep:max_keep - 1]
        elif use_left_pad:
            out_len = seq_len - 1
            logits_i = out.logits[i, max_keep - seq_len:max_keep - 1]
        else:
            out_len = seq_len - 1
            logits_i = out.logits[i, :seq_len - 1]

        log_probs = F.log_softmax(logits_i.float(), dim=-1)
        topk_lp, topk_idx = torch.topk(log_probs, k=topk, dim=-1)
        if probe_token_ids:
            probe_lp = torch.full(
                (out_len, len(probe_token_ids)),
                float('-inf'),
                dtype=log_probs.dtype,
                device=log_probs.device,
            )
            for probe_col, token_id in enumerate(probe_token_ids):
                token_id = int(token_id)
                if 0 <= token_id < log_probs.shape[-1]:
                    probe_lp[:, probe_col] = log_probs[:, token_id]
        else:
            probe_lp = torch.empty(out_len, 0, dtype=log_probs.dtype, device=log_probs.device)
        position_probe_lp = _gather_position_probe_logprobs(
            log_probs,
            position_probe_token_ids_batch[i]
            if position_probe_token_ids_batch is not None else None,
        )
        if placebo_anchor_token_id is not None:
            if keep > 0:
                # logits_i starts at autoregressive position ``seq_len - keep``;
                # each position predicts the following input token.
                target_ids = input_ids_list[i][seq_len - keep + 1:]
            else:
                target_ids = input_ids_list[i][1:]
            placebo_lp, placebo_idx = _nearest_probability_tail_token(
                log_probs,
                topk_idx,
                placebo_anchor_token_id,
                placebo_banned_token_ids,
                target_ids,
            )
        else:
            placebo_lp = torch.full(
                (out_len,), float('-inf'), dtype=log_probs.dtype, device=log_probs.device)
            placebo_idx = torch.full(
                (out_len,), -1, dtype=torch.long, device=log_probs.device)
        results.append((
            topk_lp.cpu().numpy(),
            topk_idx.cpu().numpy(),
            probe_lp.cpu().numpy(),
            position_probe_lp.cpu().numpy() if position_probe_lp is not None else None,
            placebo_lp.cpu().numpy(),
            placebo_idx.cpu().numpy(),
            out_len,
        ))

    del out, padded, attention_mask, position_ids
    torch.cuda.empty_cache()
    return results


def _process_adaptive(
    input_ids_list,
    topk,
    logits_to_keep_list,
    probe_token_ids=None,
    placebo_anchor_token_id=None,
    placebo_banned_token_ids=None,
    position_probe_token_ids_batch=None,
):
    """Try batch forward; on OOM, auto-split and retry.

    Returns list of (logprobs_np, indices_np, probe_logprobs_np, out_len, success) tuples.
    """
    n = len(input_ids_list)

    try:
        results = _batch_forward(
            input_ids_list,
            topk,
            logits_to_keep_list,
            probe_token_ids,
            placebo_anchor_token_id,
            placebo_banned_token_ids,
            position_probe_token_ids_batch,
        )
        return [(*result, True) for result in results]
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        gc.collect()

        if n == 1:
            seq_len = len(input_ids_list[0])
            keep = logits_to_keep_list[0] if logits_to_keep_list else 0
            out_len = (keep - 1) if keep > 0 else (seq_len - 1)
            logger.error(f'OOM on single sequence (len={seq_len}), marking as failed')
            dummy_lp = np.full((out_len, topk), float('-inf'), dtype=np.float32)
            dummy_idx = np.zeros((out_len, topk), dtype=np.int64)
            n_probe = len(probe_token_ids) if probe_token_ids else 0
            dummy_probe_lp = np.full((out_len, n_probe), float('-inf'), dtype=np.float32)
            dummy_position_probe_lp = None
            if position_probe_token_ids_batch is not None:
                position_probe_ids = np.asarray(position_probe_token_ids_batch[0])
                n_position_probe = position_probe_ids.shape[1] if position_probe_ids.ndim == 2 else 0
                dummy_position_probe_lp = np.full(
                    (out_len, n_position_probe), float('-inf'), dtype=np.float32)
            dummy_placebo_lp = np.full((out_len,), float('-inf'), dtype=np.float32)
            dummy_placebo_idx = np.full((out_len,), -1, dtype=np.int64)
            return [(
                dummy_lp,
                dummy_idx,
                dummy_probe_lp,
                dummy_position_probe_lp,
                dummy_placebo_lp,
                dummy_placebo_idx,
                out_len,
                False,
            )]

        mid = n // 2
        logger.warning(f'OOM with batch_size={n}, splitting into {mid}+{n-mid}')
        r1 = _process_adaptive(
            input_ids_list[:mid],
            topk,
            logits_to_keep_list[:mid],
            probe_token_ids,
            placebo_anchor_token_id,
            placebo_banned_token_ids,
            position_probe_token_ids_batch[:mid] if position_probe_token_ids_batch is not None else None,
        )
        r2 = _process_adaptive(
            input_ids_list[mid:],
            topk,
            logits_to_keep_list[mid:],
            probe_token_ids,
            placebo_anchor_token_id,
            placebo_banned_token_ids,
            position_probe_token_ids_batch[mid:] if position_probe_token_ids_batch is not None else None,
        )
        return r1 + r2


def _process_request(
    input_ids_batch,
    topk,
    logits_to_keep_list,
    probe_token_ids=None,
    placebo_anchor_token_id=None,
    placebo_banned_token_ids=None,
    position_probe_token_ids_batch=None,
):
    """Top-level request handler with length-sorted grouping.

    Sorts sequences by length so that similar-length sequences are batched
    together. This prevents one outlier-long sequence from dragging down
    the batch size estimate for all other (shorter) sequences.
    """
    n = len(input_ids_batch)
    keeps = logits_to_keep_list if logits_to_keep_list else [0] * n

    order = sorted(range(n), key=lambda i: len(input_ids_batch[i]))
    sorted_batch = [input_ids_batch[i] for i in order]
    sorted_keeps = [keeps[i] for i in order]
    sorted_position_probes = (
        [position_probe_token_ids_batch[i] for i in order]
        if position_probe_token_ids_batch is not None else None
    )

    sorted_results = []
    start = 0
    while start < n:
        best_end = start + 1
        for end in range(start + 2, n + 1):
            group_max_len = len(sorted_batch[end - 1])
            est_bs = calibrator.estimate_max_batch([group_max_len])
            if end - start <= est_bs:
                best_end = end
            else:
                break

        chunk_results = _process_adaptive(
            sorted_batch[start:best_end],
            topk,
            sorted_keeps[start:best_end],
            probe_token_ids,
            placebo_anchor_token_id,
            placebo_banned_token_ids,
            sorted_position_probes[start:best_end] if sorted_position_probes is not None else None,
        )
        sorted_results.extend(chunk_results)
        start = best_end

    results = [None] * n
    for i, orig_idx in enumerate(order):
        results[orig_idx] = sorted_results[i]

    return _serialize_results(results)


def _serialize_results(results):
    """Serialize batch results to binary numpy format."""
    save_dict = {}
    n = len(results)
    lengths = np.zeros(n, dtype=np.int64)
    success = np.zeros(n, dtype=bool)

    for i, result in enumerate(results):
        if len(result) == 7:
            # Legacy internal tuple shape, retained for callers that use this
            # helper directly rather than through the HTTP endpoint.
            lp, idx, probe_lp, placebo_lp, placebo_idx, out_len, ok = result
            position_probe_lp = None
        elif len(result) == 8:
            (
                lp,
                idx,
                probe_lp,
                position_probe_lp,
                placebo_lp,
                placebo_idx,
                out_len,
                ok,
            ) = result
        else:
            raise ValueError(f'Unexpected teacher result tuple length: {len(result)}')
        save_dict[f'logprobs_{i}'] = lp.astype(np.float32)
        save_dict[f'indices_{i}'] = idx.astype(np.int64)
        save_dict[f'probe_logprobs_{i}'] = probe_lp.astype(np.float32)
        if position_probe_lp is not None:
            save_dict[f'position_probe_logprobs_{i}'] = position_probe_lp.astype(np.float32)
        save_dict[f'placebo_logprobs_{i}'] = placebo_lp.astype(np.float32)
        save_dict[f'placebo_token_ids_{i}'] = placebo_idx.astype(np.int64)
        lengths[i] = out_len
        success[i] = ok

    save_dict['lengths'] = lengths
    save_dict['success'] = success
    save_dict['n_seqs'] = np.array(n, dtype=np.int64)

    buf = io.BytesIO()
    np.savez(buf, **save_dict)
    return buf.getvalue()


# ============================================================
# API Endpoints
# ============================================================

@app.post('/v1/logprobs/batch')
async def get_logprobs_batch(req: BatchLogprobsRequest):
    n = len(req.input_ids_batch)
    if n == 0:
        return Response(content=_serialize_results([]), media_type='application/octet-stream')

    keeps = req.logits_to_keep_list if req.logits_to_keep_list else [0] * n
    if len(keeps) != n:
        return Response(
            status_code=400,
            content=f'logits_to_keep_list length ({len(keeps)}) != input_ids_batch length ({n})')
    if req.position_probe_token_ids_batch is not None:
        if len(req.position_probe_token_ids_batch) != n:
            return Response(
                status_code=400,
                content=(
                    'position_probe_token_ids_batch length '
                    f'({len(req.position_probe_token_ids_batch)}) != input_ids_batch length ({n})'))
        probe_width = None
        for i, (ids, keep, position_probes) in enumerate(zip(
            req.input_ids_batch, keeps, req.position_probe_token_ids_batch
        )):
            expected_out_len = keep - 1 if keep > 0 else len(ids) - 1
            if len(position_probes) != expected_out_len:
                return Response(
                    status_code=400,
                    content=(
                        f'position_probe_token_ids_batch[{i}] has {len(position_probes)} positions; '
                        f'expected {expected_out_len}.'))
            widths = {len(row) for row in position_probes}
            if expected_out_len > 0 and (len(widths) != 1 or 0 in widths):
                return Response(
                    status_code=400,
                    content=f'position_probe_token_ids_batch[{i}] must be a non-empty rectangular matrix.')
            current_width = next(iter(widths), probe_width)
            if probe_width is None:
                probe_width = current_width
            elif current_width is not None and current_width != probe_width:
                return Response(
                    status_code=400,
                    content='All position probe matrices must use the same token width.')

    t0 = time.perf_counter()
    async with gpu_lock:
        loop = asyncio.get_event_loop()
        result_bytes = await loop.run_in_executor(
            None,
            _process_request,
            req.input_ids_batch,
            req.topk,
            keeps,
            req.probe_token_ids,
            req.placebo_anchor_token_id,
            req.placebo_banned_token_ids,
            req.position_probe_token_ids_batch,
        )
    elapsed = time.perf_counter() - t0

    seq_lens = [len(ids) for ids in req.input_ids_batch]
    total_tokens = sum(seq_lens)
    logger.info(f'Batch processed: {n} seqs, {total_tokens} tokens, '
                f'{elapsed:.2f}s, {len(result_bytes)/1024/1024:.1f}MB response')

    return Response(content=result_bytes, media_type='application/octet-stream')


@app.get('/v1/models')
async def list_models():
    return {'data': [{'id': model_name}]}


@app.get('/health')
async def health():
    free, total = torch.cuda.mem_get_info(device)
    text_config = getattr(model.config, 'text_config', None)
    vocab_size = (
        getattr(model.config, 'vocab_size', None)
        or getattr(text_config, 'vocab_size', None)
    )
    model_type = (
        getattr(model.config, 'model_type', None)
        or getattr(text_config, 'model_type', None)
    )
    return {
        'status': 'ok',
        'model': model_name,
        'device': str(device),
        'gpu_free_gb': round(free / 1024**3, 2),
        'gpu_total_gb': round(total / 1024**3, 2),
        'estimated_bs': calibrator.estimated_bs,
        'bytes_per_token': calibrator.bytes_per_token,
        'max_model_len': server_max_model_len,
        'vocab_size': vocab_size,
        'model_type': model_type,
        'protocol_features': [
            'probe_token_ids',
            'probability_matched_placebo_v1',
            'position_probe_token_ids_v1',
        ],
    }


# ============================================================
# Server Startup
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(description='HF Teacher Logprobs Server')
    parser.add_argument('--model', required=True, help='Model path or HuggingFace model ID')
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--dtype', default='bfloat16', choices=['float16', 'bfloat16', 'float32'])
    parser.add_argument('--device-map', default='auto',
                        help='Device map for model placement (auto, cuda:0, etc.)')
    parser.add_argument('--warmup-len', type=int, default=1024,
                        help='Sequence length for warmup calibration')
    parser.add_argument('--max-model-len', type=int, default=None,
                        help='Reject sequences longer than this')
    return parser.parse_args()


def main():
    global model, model_dtype, model_name, device, calibrator, gpu_lock, server_max_model_len

    args = parse_args()

    dtype_map = {'float16': torch.float16, 'bfloat16': torch.bfloat16, 'float32': torch.float32}
    model_dtype = dtype_map[args.dtype]

    logger.info(f'Loading model: {args.model} (dtype={args.dtype}, device_map={args.device_map})')
    t0 = time.perf_counter()

    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=model_dtype,
        device_map=args.device_map,
        trust_remote_code=True,
    )
    model.eval()
    model.config.use_cache = False
    model_name = args.model
    native_max_model_len = getattr(model.config, 'max_position_embeddings', None)
    server_max_model_len = args.max_model_len or native_max_model_len
    if (args.max_model_len and native_max_model_len and args.max_model_len > native_max_model_len
            and not getattr(model.config, 'rope_scaling', None)):
        logger.warning(
            f'Requested max_model_len={args.max_model_len} exceeds the model config limit '
            f'{native_max_model_len} without rope_scaling.')

    device = next(model.parameters()).device
    load_time = time.perf_counter() - t0
    logger.info(f'Model loaded in {load_time:.1f}s, primary device={device}')

    calibrator = MemoryCalibrator()
    calibrator.warmup(model, device, warmup_len=args.warmup_len)

    gpu_lock = asyncio.Lock()

    if server_max_model_len:
        @app.middleware('http')
        async def check_seq_len(request, call_next):
            if request.url.path == '/v1/logprobs/batch' and request.method == 'POST':
                body = await request.json()
                for ids in body.get('input_ids_batch', []):
                    if len(ids) > server_max_model_len:
                        return Response(
                            status_code=400,
                            content=f'Sequence length {len(ids)} exceeds max_model_len {server_max_model_len}')
            return await call_next(request)

    import uvicorn
    logger.info(f'Starting server on {args.host}:{args.port}')
    uvicorn.run(app, host=args.host, port=args.port, log_level='info')


if __name__ == '__main__':
    main()
