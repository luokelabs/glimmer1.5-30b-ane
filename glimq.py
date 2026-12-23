"""Exact LUT packing for Core AI programs, from https://github.com/luokelabs/gemma4-31b-ane, gemma_ane.py (quantize, 'lut' path).
Weights that already hold <= 2**LUT_NB distinct fp16 values per tensor become a palettized constant without k-means."""
import os, hashlib
import numpy as np
f16 = np.float16
LUT_NB = int(os.environ.get("LUT_NB", 4))
KNOWN_LUTS = {}
def wkey(a):
    a = np.ascontiguousarray(a, f16); return f"{a.size}:{hashlib.sha1(a.data).hexdigest()}"

def quantize(prog, quant):
    if quant == "none":
        return prog
    from coreai_opt.coreai_utils.common import CompressionGranularity as CG, DType
    if quant == "lut":   # weights already hold <= 16 distinct fp16 values per tensor: exact LUT, no k-means
        from coreai_opt.coreai_utils.passes import weight_palettization as wp
        from coreai_opt.coreai_utils._utils.palettize_utils import LutParams
        orig = wp._blockwise_compress

        it = wp.IntegerType; bits = [None]

        class _IdxT:   # unsigned index width of the LUT just compressed (vector LUTs: log2 K)
            get_signed = staticmethod(it.get_signed)
            @staticmethod
            def get_unsigned(n): return it.get_unsigned(n if bits[0] is None else bits[0])

        GS = int(os.environ.get("LUT_GROUP", 0))   # >0: same per-tensor LUT repeated per group of GS output channels (ANE keeps
                                                   # grouped LUTs compact: 0.29 vs 0.40 GB wired per layer, 2026-11-24)
        def tile(lut, d):
            return lut if not GS else np.repeat(lut, d.shape[0] // GS, axis=0)

        def inj(data, mode, *a, **k):
            d = np.ascontiguousarray(np.asarray(data, f16))
            kn = KNOWN_LUTS.get(wkey(d))
            if kn is not None:
                lut, idx = kn; bits[0] = int(np.log2(lut.shape[0])); extra = (1,) * (d.ndim - 2)
                return LutParams(indices=idx.reshape(*idx.shape, *extra).astype(np.uint8), lut=tile(lut.reshape(*(1,) * d.ndim, *lut.shape), d),
                                 vector_axis=0 if lut.shape[1] > 1 else None)
            bits[0] = None
            vals = np.nonzero(np.bincount(d.view(np.uint16).ravel(), minlength=65536))[0].astype(np.uint16)
            assert len(vals) <= 2 ** LUT_NB, len(vals)
            code = np.zeros(65536, np.uint8); code[vals] = np.arange(len(vals))
            lut = np.zeros(2 ** LUT_NB, f16); lut[:len(vals)] = vals.view(f16)
            return LutParams(indices=code[d.view(np.uint16)], lut=tile(lut.reshape(*(1,) * d.ndim, 2 ** LUT_NB, 1), d), vector_axis=None)
        wp._blockwise_compress = inj; wp.IntegerType = _IdxT
        cdv = wp._is_cluster_dim_valid
        wp._is_cluster_dim_valid = lambda op, cluster_dim, channel_axis: list(op.result.type.shape)[channel_axis] % cluster_dim == 0
        try:
            return wp.palettize_weights(prog, lut_dtype=None, n_bits=LUT_NB, granularity=CG.PER_GROUPED_CHANNEL if GS else CG.PER_TENSOR,
                                        group_size=GS or 32, weight_num_threshold=100000, enable_fast_kmeans_mode=False)
        finally:
            wp._blockwise_compress = orig; wp.IntegerType = it; wp._is_cluster_dim_valid = cdv
    if quant.startswith("pal"):   # palg<gs> | palt : 4-bit k-means LUT per group of <gs> output channels / per tensor
        from coreai_opt.coreai_utils.passes.weight_palettization import palettize_weights
        if quant == "palt":
            return palettize_weights(prog, lut_dtype=None, n_bits=4, granularity=CG.PER_TENSOR, weight_num_threshold=100000,
                                     enable_fast_kmeans_mode=True, num_kmeans_workers=8)
        return palettize_weights(prog, lut_dtype=None, n_bits=4, granularity=CG.PER_GROUPED_CHANNEL, group_size=int(quant[4:]),
                                 weight_num_threshold=100000, enable_fast_kmeans_mode=True, num_kmeans_workers=8)
    from coreai_opt.coreai_utils.passes.weight_quantization import quantize_weights
    return quantize_weights(prog, dtype={"int8c": DType.INT8, "int4c": DType.INT4}[quant], granularity=CG.PER_CHANNEL, weight_num_threshold=100000)


