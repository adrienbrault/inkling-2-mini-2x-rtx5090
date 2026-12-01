"""Overlay r30: install the default-off ordered BF16 GEMM tile (VLLM_INKLING_ORDERED_GEMM=1 or =shadow).

Accepts attention.py at its r14 hash or at its r29 hash (r28 added the prefill_sm120 hooks; the three ordered-GEMM
anchors are unchanged, each still found exactly once). All other inputs are byte-identical between r14 and r29.
model_runner.py is also accepted as written by patch_verify_shard.py (stage r31, which applies that patch first).

Usage: python3 patch_ordered_gemm.py /path/to/site-packages/vllm
"""

import ast
import hashlib
import sys
from pathlib import Path
from textwrap import dedent


NVIDIA = Path("models/inkling2/nvidia")
ATTENTION = NVIDIA / "attention.py"
DSPARK = NVIDIA / "dspark.py"
MODULE = NVIDIA / "ops/ordered_gemm.py"
RUNNER = Path("v1/worker/gpu/model_runner.py")
ATTENTION_INPUTS = {
    "6ca5999f5f6254b88e0b6d55840c255603e80a03b004bee16f681bc3bd9a27b5",  # r14
    "e222242cbaf5db2f97efc08069d535f6d2449e64189f286aee0de0a4d88db3c0",  # r29 (r28 prefill hooks)
}
RUNNER_INPUTS = {
    "a70e899a81e86524f80e5f0d10d03072e1785306e055ab9fe9bf3478529edd42",  # r14
    "cff303e9deb653ba54a691072fb877572dba2c77f7e8681bbb7bdb0b083c0c53",  # r14 + patch_verify_shard.py (r31)
}
EXPECT = {
    DSPARK: "bfc86f8f5b65b7c6730043006fa55f6bdeaaf0ee6fd1dea80faecbb1295c10b7",
    NVIDIA / "ops/linear.py": "8ea1850d8e4c82e10576ec57b672d4c317c38f7936f6e61513a7541b6208e3ca",
    NVIDIA / "ops/gemv.py": "e3ee9c67f8f1cc6cb3e2d721c7241428a92dedf413cdd6dcca3303845837ed54",
}

IMPORT = (
    "from .ops.linear import linear\n",
    "from .ops.linear import linear\n"
    "from .ops.ordered_gemm import ENABLED as _ORDERED_GEMM\n"
    "from .ops.ordered_gemm import ordered_linear\n",
)
EDITS = {
    ATTENTION: (
        IMPORT,
        (
            "            projected = linear(x_q, weight)\n",
            "            if _ORDERED_GEMM:\n"
            '                projected = ordered_linear("qkvr", x_q, weight)\n'
            "            else:\n"
            "                projected = linear(x_q, weight)\n",
        ),
        (
            "        projected = linear(x_q, weight[: sum(self.q_side_splits)])\n",
            "        if _ORDERED_GEMM:\n"
            '            projected = ordered_linear("q_side", x_q, weight[: sum(self.q_side_splits)])\n'
            "        else:\n"
            "            projected = linear(x_q, weight[: sum(self.q_side_splits)])\n",
        ),
        (
            "        out = linear(output, self.wo_ud.weight, out)\n",
            "        if _ORDERED_GEMM and out is None:\n"
            '            out = ordered_linear("attention_out", output, self.wo_ud.weight)\n'
            "        else:\n"
            "            out = linear(output, self.wo_ud.weight, out)\n",
        ),
    ),
    DSPARK: (
        IMPORT,
        (
            "        qkv = linear(x, self.qkv_proj.weight)\n",
            "        if _ORDERED_GEMM:\n"
            '            qkv = ordered_linear("draft_qkv", x, self.qkv_proj.weight)\n'
            "        else:\n"
            "            qkv = linear(x, self.qkv_proj.weight)\n",
        ),
        (
            "        return linear(out, self.o_proj.weight)\n",
            "        if _ORDERED_GEMM:\n"
            '            return ordered_linear("draft_o", out, self.o_proj.weight)\n'
            "        return linear(out, self.o_proj.weight)\n",
        ),
        (
            "        x = silu_and_mul(linear(x, self.gate_up_proj.weight))\n",
            "        if _ORDERED_GEMM:\n"
            '            x = silu_and_mul(ordered_linear("draft_gate_up", x, self.gate_up_proj.weight))\n'
            "        else:\n"
            "            x = silu_and_mul(linear(x, self.gate_up_proj.weight))\n",
        ),
    ),
    RUNNER: (
        ("import gc\n", "import gc\nimport os\n"),
        (
            "logger = init_logger(__name__)\n",
            "logger = init_logger(__name__)\n"
            '_INKLING_ORDERED_GEMM_SHADOW = os.environ.get("VLLM_INKLING_ORDERED_GEMM") == "shadow"\n',
        ),
        (
            "        get_offloader().post_init()\n",
            "        get_offloader().post_init()\n"
            "        if _INKLING_ORDERED_GEMM_SHADOW:\n"
            "            from vllm.models.inkling2.nvidia.ops.ordered_gemm import OrderedGemmShadow\n"
            "\n"
            "            self._inkling_ordered_gemm_shadow = OrderedGemmShadow(self.device)\n",
        ),
        (
            "        # Get batch descriptor and sync across DP ranks.\n",
            "        if _INKLING_ORDERED_GEMM_SHADOW and not (dummy_run or is_profile):\n"
            "            self._inkling_ordered_gemm_shadow.begin_step()\n"
            "\n"
            "        # Get batch descriptor and sync across DP ranks.\n",
        ),
        (
            "            self.extensible_kv_cache = None\n",
            "            self.extensible_kv_cache = None\n"
            '        if _INKLING_ORDERED_GEMM_SHADOW and hasattr(self, "_inkling_ordered_gemm_shadow"):\n'
            "            self._inkling_ordered_gemm_shadow.close()\n"
            "            del self._inkling_ordered_gemm_shadow\n",
        ),
    ),
}

KERNEL = dedent('''\
    """Opt-in Inkling2 BF16 projection tiles from the 2026-11-21 GEMM screen."""

    import os

    import torch

    from vllm.logger import init_logger
    from vllm.platforms import current_platform
    from vllm.triton_utils import tl, triton

    from .linear import linear

    _MODE = os.environ.get("VLLM_INKLING_ORDERED_GEMM")
    SHADOW = _MODE == "shadow"
    ENABLED = _MODE == "1" or SHADOW

    # Site -> (per-rank N, K, first M); all bands end at M=64.
    ROUTES = {
        "qkvr": (4304, 2304, 17),
        "q_side": (3280, 2304, 17),
        "attention_out": (2304, 1536, 48),
        "draft_qkv": (2560, 2304, 17),
        "draft_o": (2304, 1536, 48),
        "draft_gate_up": (9216, 2304, 17),
    }

    _SITE_INDEX = {site: index for index, site in enumerate(ROUTES)}
    _FIRST_M = 17
    _ROWS = 64 - _FIRST_M + 1
    _SHADOW_LOG_STEPS = 32
    _shadows = {}
    logger = init_logger(__name__)


    class OrderedGemmShadow:
        """Rank-local buffer with a stable address across graph captures."""

        def __init__(self, device):
            from vllm.distributed.parallel_state import get_tensor_model_parallel_rank

            if device in _shadows:
                raise RuntimeError(f"Ordered GEMM shadow already initialized on {device}")
            self.device = device
            self.rank = get_tensor_model_parallel_rank()
            # [site, eager/graph, M, mismatch/compared] using 64-bit counters.
            self.counters = torch.zeros(
                (len(ROUTES), 2, _ROWS, 2), device=device, dtype=torch.int64
            )
            self.steps = 0
            _shadows[device] = self

        def begin_step(self):
            if self.steps == 0:
                # Discard profiling/warmup samples without invalidating captured pointers.
                torch.cuda.synchronize(self.device)
                self.counters.zero_()
            elif self.steps == 1 or self.steps % _SHADOW_LOG_STEPS == 0:
                self._report("step")
            self.steps += 1

        def _report(self, reason):
            # GPUModelRunner calls this outside any model or graph capture.
            torch.cuda.synchronize(self.device)
            counts = self.counters.tolist()
            for site, by_execution in zip(ROUTES, counts):
                cells = [
                    f"{execution}:{m}:{different}/{total}"
                    for execution, by_m in zip(("eager", "graph"), by_execution)
                    for m, (different, total) in enumerate(by_m, _FIRST_M)
                    if total
                ]
                logger.info(
                    "INKLING_ORDERED_GEMM_SHADOW rank=%d steps=%d reason=%s site=%s %s",
                    self.rank, self.steps, reason, site, " ".join(cells) or "no-comparisons",
                )

        def close(self):
            if self.steps:
                self._report("shutdown")
            del _shadows[self.device]


    def tile_config(site: str, m: int, n: int, k: int):
        route = ROUTES.get(site)
        if route is None or (n, k) != route[:2] or not route[2] <= m <= 64:
            return None
        # BM, BN, BK, warps, stages. Keep the measured gate/up winners.
        if site == "draft_gate_up":
            if m == 17:
                return 16, 64, 128, 4, 2
            if m >= 48:
                return 32, 64, 64, 4, 3
        return 32, 64, 64, 4, 4


    def _aligned_matrix(x: torch.Tensor):
        return (
            x.is_contiguous()
            and x.stride(1) == 1 and x.stride(0) == x.shape[1]
            and x.storage_offset() == 0
            and x.data_ptr() % 16 == 0
        )


    def ordered_config(site: str, x: torch.Tensor, weight: torch.Tensor):
        if not (
            x.ndim == weight.ndim == 2
            and x.is_cuda and weight.device == x.device
            and x.dtype == weight.dtype == torch.bfloat16
            and x.shape[1] == weight.shape[1]
        ):
            return None
        config = tile_config(site, x.shape[0], weight.shape[0], x.shape[1])
        if (
            config is not None
            and _aligned_matrix(x) and _aligned_matrix(weight)
            and current_platform.is_device_capability(120, x.device.index)
        ):
            return config
        return None


    @triton.jit
    def _dot_step(X, W, acc, rows, cols, k0, M, N: tl.constexpr, K: tl.constexpr,
                  BK: tl.constexpr):
        ks = k0 + tl.arange(0, BK)
        x = tl.load(X + rows[:, None] * K + ks[None, :], rows[:, None] < M, other=0)
        w = tl.load(W + cols[None, :] * K + ks[:, None], cols[None, :] < N, other=0)
        return tl.dot(x, w, acc)


    @triton.jit(do_not_specialize=["M"])
    def _ordered_gemm(X, W, Y, M, N: tl.constexpr, K: tl.constexpr,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        tl.static_assert(K % BK == 0)
        rows = tl.program_id(1) * BM + tl.arange(0, BM)
        cols = tl.program_id(0) * BN + tl.arange(0, BN)
        acc = tl.zeros((BM, BN), tl.float32)
        for tile in range(K // BK):
            acc = _dot_step(X, W, acc, rows, cols, tile * BK, M, N, K, BK)
        tl.store(Y + rows[:, None] * N + cols[None, :], acc.to(Y.dtype.element_ty),
                 (rows[:, None] < M) & (cols[None, :] < N))


    @triton.jit(do_not_specialize=["Elements"])
    def _compare_bits(Incumbent, Candidate, Counters, Elements, BLOCK: tl.constexpr):
        block = tl.program_id(0)
        i = block * BLOCK + tl.arange(0, BLOCK)
        a = tl.load(Incumbent + i, i < Elements, other=0)
        b = tl.load(Candidate + i, i < Elements, other=0)
        mismatches = tl.sum((a != b).to(tl.int32), axis=0)
        if mismatches > 0:
            tl.atomic_add(Counters, mismatches.to(tl.int64), sem="relaxed")
        if block == 0:
            tl.atomic_add(Counters + 1, Elements.to(tl.int64), sem="relaxed")


    def ordered_linear(site: str, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        config = ordered_config(site, x, weight)
        if config is None:
            return linear(x, weight)
        m, k = x.shape
        n = weight.shape[0]
        bm, bn, bk, warps, stages = config
        if SHADOW:
            shadow = _shadows[x.device]
            # On admitted SM120 rows, linear delegates to bias-free F.linear.
            incumbent = linear(x, weight)
        out = torch.empty((m, n), device=x.device, dtype=x.dtype)
        _ordered_gemm[(triton.cdiv(n, bn), triton.cdiv(m, bm))](
            x, weight, out, m, n, k, bm, bn, bk,
            num_warps=warps, num_stages=stages, enable_fp_fusion=False,
        )
        if SHADOW:
            # Capture binds the graph counter address. Replay compares fresh outputs
            # and updates the same rank-local storage without any Python or D2H.
            execution = int(torch.cuda.is_current_stream_capturing())
            counters = shadow.counters[_SITE_INDEX[site], execution, m - _FIRST_M]
            block = 2048
            _compare_bits[(triton.cdiv(m * n, block),)](
                incumbent.view(torch.int16), out.view(torch.int16), counters, m * n, block
            )
            return incumbent
        return out
    ''')


def apply(root: Path) -> None:
    destination = root / MODULE
    if destination.exists():
        raise ValueError(f"{destination}: ordered GEMM module already exists")

    changes = {}
    for relative in (ATTENTION, *EXPECT, RUNNER):
        path = root / relative
        raw = path.read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        accepted = (RUNNER_INPUTS if relative == RUNNER else ATTENTION_INPUTS if relative == ATTENTION
                    else {EXPECT[relative]})
        if actual not in accepted:
            raise ValueError(f"{path}: SHA256 {actual} not in expected inputs {sorted(accepted)}")
        if relative in EDITS:
            source = raw.decode()
            for old, new in EDITS[relative]:
                if source.count(old) != 1:
                    raise ValueError(f"{path}: expected one anchor {old.strip()!r}")
                source = source.replace(old, new, 1)
            changes[path] = source
    changes[destination] = KERNEL

    for path, source in changes.items():
        ast.parse(source, filename=str(path))
    for path, source in changes.items():
        path.write_bytes(source.encode())
        print(f"ordered_gemm: patched {path}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    try:
        apply(Path(sys.argv[1]))
    except (OSError, SyntaxError, ValueError) as exc:
        sys.exit(f"ordered_gemm: {exc}")
