"""CPU oracle for immutable joint-head INT8 segments (never used for inference)."""
import numpy as np


def storage_bytes(rows, width, rank):
    return (rows + width) * rank + 2 * (rows + rank)


def budget_rank(rows, width=512, fraction=0.125):
    if rows <= 0 or width <= 0 or not 0 < fraction <= 1:
        raise ValueError('invalid shape or budget')
    return max(0, min(rows, width, int((fraction * 2 * rows * width - 2 * rows) // (rows + width + 2))))


def quantize_rows(x):
    # Quantize using the scale that will actually be stored, including FP16 rounding.
    scale = np.maximum(np.max(np.abs(x), axis=1) / 127, np.finfo(np.float16).tiny).astype(np.float16)
    codes = np.clip(np.rint(x / scale.astype(np.float32)[:, None]), -127, 127).astype(np.int8)
    return codes, scale


def dequantize(q):
    codes, scale = q
    return codes.astype(np.float32) * scale.astype(np.float32)[:, None]


def seal(x, rank):
    _, vectors = np.linalg.eigh(x.astype(np.float64).T @ x.astype(np.float64))
    basis = vectors[:, -rank:][:, ::-1].T.astype(np.float32)
    return quantize_rows(x @ basis.T), quantize_rows(basis)


def attention(q, segments, tail_k, tail_v, ids, heads=2):
    """Reference latent attention; normalize across blocks and exact tail together.

    segments: (start, quantized A_K, B_K, A_V, B_V), immutable.
    ids: selected token IDs, as emitted by the UNCHANGED QSA indexer.
    """
    dim = q.shape[-1]
    out = np.zeros_like(q)
    for h, query in enumerate(q):
        group = h // (len(q) // heads)
        sl = slice(group * dim, (group + 1) * dim)
        partials = []
        end = 0
        for start, ak, bk, av, bv in segments:
            a, b, v, vb = map(dequantize, (ak, bk, av, bv))
            end = start + len(a)
            selected = ids[(ids >= start) & (ids < end)] - start
            if len(selected):
                scores = a[selected] @ (b[:, sl] @ query) / np.sqrt(dim)
                peak = scores.max()
                p = np.exp(scores - peak)
                partials.append((peak, p.sum(), (p @ v[selected]) @ vb[:, sl]))
        selected = ids[ids >= end] - end
        if len(selected):
            scores = tail_k[selected, sl] @ query / np.sqrt(dim)
            peak = scores.max()
            p = np.exp(scores - peak)
            partials.append((peak, p.sum(), p @ tail_v[selected, sl]))
        peak = max(x[0] for x in partials)
        weights = [np.exp(x[0] - peak) for x in partials]
        out[h] = sum(w*x[2] for w,x in zip(weights,partials)) / sum(w*x[1] for w,x in zip(weights,partials))
    return out
