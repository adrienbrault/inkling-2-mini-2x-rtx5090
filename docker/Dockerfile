# Inkling-2-Mini on RTX 5090 (SM120): the vLLM day-0 image plus SM12x fallbacks for kernels its compiled core lacks
# (built for sm_80/89/90/100): a Triton KV scatter for the drafters, the unfused TP embedding, and the DFlash2
# drafter's context-KV precompute.
# r5 (2026-11-21): two bf16 decode products moved off cuBLAS onto Triton kernels (patch_decode.py).
# r7: compute_logits_local so vLLM's batch-sharded sampling engages (patch_bss.py; serve flag
# --enable-batch-sharded-sampling).
# r8: decode-aware step budget in vLLM's scheduler (patch_sched.py; env VLLM_DECODE_STEP_BUDGET, 0 = off).
# r9: exact-size short-conv cache pages (patch_convpage.py; env VLLM_INKLING_CONV_PAGE=1 + --block-size 64; off = r8).
# r10: DSpark draft sharding (patch_draftshard.py; env VLLM_INKLING_DRAFT_SHARD=1; off = r9): each card samples its
# vocabulary shard and the cards exchange winners instead of gathering the full-vocabulary draft logits.
# r26 (2026-11-30): four upstream vLLM fixes. r28 (2026-12-01): split-KV prefill attention (patch_prefill_split.py).
# r29 (2026-12-01): keep the FlashInfer PCIe IPC all-reduce under dual-batch overlap for unsplit steps
# (patch_dbo_keep_pcie.py; env VLLM_INKLING_DBO_KEEP_PCIE=1 with --enable-dbo; unset = r28).
# r30 (2026-12-01): ordered BF16 GEMM tile for the M 17-64 projections, bit-identical to cuBLAS
# (patch_ordered_gemm.py; env VLLM_INKLING_ORDERED_GEMM=1, or =shadow to compare both paths live; unset = r29).
# r31 (2026-12-01): shard-local verification packets for DSpark at TP2 (patch_verify_shard.py + inkling_verify_shard.py;
# env VLLM_INKLING_VERIFY_SHARD=1 with batch-sharded sampling and draft sharding; unset = the dense exchange of r30).
# Base = vllm/vllm-openai:inkling-2-mini pulled 2026-11-21 (image id below; vLLM 0.1.dev25855+g7cb5dae22).
#
# Six stages; scripts/build-image.sh picks the target:
#   r14  the common overlay (r5 to r14), not served on its own any more;
#   r15  r14 + the DFlash2 patch: the opt-in DFlash2 image, inkling2-rtx5090:sm120-r15;
#   r28  r14 + r26 + r28: the DSpark image of the 2026-12-01 morning, kept as the base of r29;
#   r29  r28 + r29: the DSpark image of the 2026-12-01 afternoon, kept as the base of r30;
#   r30  r29 + r30: the DSpark image of the 2026-12-01 evening, inkling2-rtx5090:sm120-r30, kept as the rollback;
#   r31  r29 + r31 + r30: the served DSpark image, inkling2-rtx5090:sm120-r31 (the default target, built last).
FROM vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e AS r14
ARG V=/usr/local/lib/python3.14/dist-packages/vllm/models/inkling2/nvidia
ARG VLLM_DIR=/usr/local/lib/python3.14/dist-packages/vllm
COPY docker/kv_write_sm120.py docker/decode_sm120.py $V/ops/
COPY docker/patch_dspark.py docker/patch_embedding.py docker/patch_decode.py docker/patch_bss.py docker/patch_sched.py docker/patch_convpage.py /tmp/
RUN python3 /tmp/patch_dspark.py $V/dspark.py && \
    python3 /tmp/patch_bss.py $V/.. && \
    python3 /tmp/patch_decode.py $V && \
    python3 /tmp/patch_sched.py /usr/local/lib/python3.14/dist-packages/vllm/v1/core/sched/scheduler.py && \
    python3 /tmp/patch_convpage.py /usr/local/lib/python3.14/dist-packages/vllm && \
    python3 /tmp/patch_embedding.py /usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/vocab_parallel_embedding.py && \
    rm /tmp/patch_dspark.py /tmp/patch_embedding.py /tmp/patch_decode.py /tmp/patch_bss.py /tmp/patch_sched.py /tmp/patch_convpage.py && \
    python3 -c "import ast,sys; [ast.parse(open(f).read()) for f in sys.argv[1:]]" $V/dspark.py $V/ops/kv_write_sm120.py $V/ops/decode_sm120.py $V/loop.py $V/sconv.py && \
    grep -q "kv_scatter(k, v, key_cache, value_cache, slot_mapping)" $V/dspark.py && \
    grep -q "stream_gemv(pair, down)" $V/loop.py && grep -q "sm12x_bf16_gemv(x, self.weight_proj)" $V/sconv.py && \
    grep -q "def compute_logits_local" $V/model.py && grep -q "Overlay r7: _sample_sequential" $V/../speculator.py && \
    grep -q "Overlay r8: decode-aware" /usr/local/lib/python3.14/dist-packages/vllm/v1/core/sched/scheduler.py && \
    grep -q "VLLM_INKLING_CONV_PAGE" /usr/local/lib/python3.14/dist-packages/vllm/models/inkling/nvidia/sconv_swa_attn.py && \
    grep -q "return (KVCacheLayout.BLNHC,)" /usr/local/lib/python3.14/dist-packages/vllm/models/inkling/nvidia/sconv_swa_attn.py && \
    grep -q "INKLING_KV_PROBE_CONFIG" /usr/local/lib/python3.14/dist-packages/vllm/v1/core/sched/scheduler.py
# r10: DSpark Markov draft sampling from vocab shards (patch_draftshard.py; env VLLM_INKLING_DRAFT_SHARD=1).
COPY docker/patch_draftshard.py /tmp/patch_draftshard.py
RUN python3 /tmp/patch_draftshard.py "$VLLM_DIR" && \
    grep -Fq 'def markov_logits_local(' "$VLLM_DIR/models/inkling2/nvidia/dspark.py" && \
    grep -Fq 'VLLM_INKLING_DRAFT_SHARD' "$VLLM_DIR/models/inkling2/speculator.py" && \
    grep -Fq 'tensor_model_parallel_all_gather(packet, dim=0)' "$VLLM_DIR/v1/worker/gpu/sample/inkling_draftshard.py" && \
    grep -Fq 'draft_shard_cache.materialize(' "$VLLM_DIR/v1/worker/gpu/model_runner.py" && \
    rm /tmp/patch_draftshard.py

# r13: skip empty attention LoRA deltas and restore the Inkling head independently.
COPY docker/patch_lora.py /tmp/patch_lora.py
RUN grep -Fq 'self.token_mapping_meta.prepare_tensors(self.token_lora_indices)' "$VLLM_DIR/lora/punica_wrapper/punica_gpu.py" && \
    grep -Fq 'no_lora_flag_cpu = torch.tensor([False], dtype=torch.bool, device="cpu")' "$VLLM_DIR/lora/ops/triton_ops/lora_kernel_metadata.py" && \
    grep -Fq 'no_lora = torch.all(token_lora_mapping == -1)' "$VLLM_DIR/lora/ops/triton_ops/lora_kernel_metadata.py" && \
    grep -Fq 'self.no_lora_flag_cpu[0] = no_lora' "$VLLM_DIR/lora/ops/triton_ops/lora_kernel_metadata.py" && \
    python3 /tmp/patch_lora.py "$VLLM_DIR" && \
    grep -Fq 'VLLM_INKLING_LORA_SKIP' "$V/lora.py" && \
    grep -Fq 'VLLM_INKLING_LORA_HEAD' "$V/model.py" && \
    rm /tmp/patch_lora.py

# r14: compact DSpark RoPE, enabled at model load by VLLM_INKLING_DRAFT_ROPE_ONTHEFLY=1.
COPY docker/patch_ropetable.py /tmp/patch_ropetable.py
RUN python3 /tmp/patch_ropetable.py "$VLLM_DIR" && \
    grep -Fq 'os.environ.get("VLLM_INKLING_DRAFT_ROPE_ONTHEFLY") == "1"' "$V/dspark.py" && \
    grep -Fq 'init_cache=False,' "$V/dspark.py" && \
    grep -Fq 'ON_THE_FLY=on_the_fly,' "$V/ops/dspark.py" && \
    grep -Fq 'ON_THE_FLY=cos_sin_cache.ndim == 1,' "$V/ops/dspark.py" && \
    grep -Fq 'tldevice.cos(phase)' "$V/ops/dspark.py" && \
    grep -Fq 'tldevice.sin(phase)' "$V/ops/dspark.py" && \
    rm /tmp/patch_ropetable.py

COPY LICENSE LICENSE-APACHE THIRD_PARTY.md /usr/share/doc/inkling-overlay/

FROM r14 AS r15
ARG VLLM_DIR=/usr/local/lib/python3.14/dist-packages/vllm
# r15 (2026-11-24): the DFlash2 drafter on SM120. Its context-KV precompute calls the compiled core directly
# (rotary_embedding, rms_norm, reshape_and_cache_flash) and Qwen3MLP reaches silu_and_mul, so this adds Triton RoPE and
# norm kernels, routes the cache write to the r8 scatter, and carries the two Inkling binding fixes the drafter needs
# (the target's embedding norm on its input embeddings, and the selector's after-correction softcap). Runtime switch
# VLLM_INKLING_DFLASH2_SM120=1, default off; the draft's attention backend is TRITON_ATTN and the launcher passes
# --ir-op-priority and --compilation-config.
COPY docker/patch_dflash2_sm120.py /tmp/patch_dflash2_sm120.py
RUN python3 /tmp/patch_dflash2_sm120.py "$VLLM_DIR" && \
    grep -Fq 'VLLM_INKLING_DFLASH2_SM120' "$VLLM_DIR/model_executor/models/qwen3_dflash.py" && \
    grep -Fq '_dflash2_rope_neox_inplace' "$VLLM_DIR/model_executor/models/qwen3_dflash.py" && \
    grep -Fq '_dflash2_rms_norm_grouped_out' "$VLLM_DIR/model_executor/models/qwen3_dflash.py" && \
    grep -Fq '_dflash2_sm120_kv_scatter' "$VLLM_DIR/_custom_ops.py" && \
    grep -Fq 'VLLM_INKLING_DFLASH2_SM120' "$VLLM_DIR/model_executor/models/qwen3_dflash2.py" && \
    grep -Fq 'VLLM_INKLING_DFLASH2_SM120' "$VLLM_DIR/v1/worker/gpu/spec_decode/dflash/utils.py" && \
    python3 -c "import ast,sys; [ast.parse(open(f).read()) for f in sys.argv[1:]]" \
        "$VLLM_DIR/model_executor/models/qwen3_dflash.py" "$VLLM_DIR/model_executor/models/qwen3_dflash2.py" \
        "$VLLM_DIR/_custom_ops.py" "$VLLM_DIR/v1/worker/gpu/spec_decode/dflash/utils.py" && \
    rm /tmp/patch_dflash2_sm120.py

# r26 (2026-11-30): four upstream vLLM fixes, applied as the pull requests' vllm/ hunks (tests dropped) with no fuzz.
# Credits and status in THIRD_PARTY.md. Expected bitwise on default requests except where #70246's layout occurs.
#   vllm#70246 (merged, da11057ed9): short-conv prefill tiles that end in padding read the conv cache, not zeros.
#   vllm#69452 (merged, 0ee12948bc): do_not_specialize_on_alignment on _rel_attention_kernel and two short-conv
#              prologue kernels, so new prompt sizes do not recompile them mid-request.
#   vllm#69288 (open, head 31e6bb2164): the same for the expert-routing plan in ops/trtllm_bmm.py.
#   vllm#61087 (merged, a53e0a0516): LoRA shrink split-K capped at cdiv(K, BLOCK_K); only reached with the adapter.
# r28 (2026-12-01): opt-in prefill attention for the full-attention layers (patch_prefill_split.py, which pins the
# sha256 of its three r26 inputs and of both outputs; any mismatch fails the build).
#   VLLM_INKLING_PREFILL_SPLIT=1: split-KV with a bias-free prefix loop on chunks over >= 8,192 keys. Not bitwise
#     (fp32 merge order).
#   VLLM_INKLING_PREFILL_SHORT=1: 64-row tiles of the same kernel for short chunks whose grid fits one wave. Bitwise.
#   Both unset: the r26 code after one attribute read. Boot log line: "Inkling2 prefill attention (overlay r28)".
FROM r14 AS r28
ARG V=/usr/local/lib/python3.14/dist-packages/vllm/models/inkling2/nvidia
ARG P=/usr/local/lib/python3.14/dist-packages
COPY docker/upstream/ /tmp/upstream/
RUN cd $P && for d in pr70246 pr69452 pr69288 pr61087; do \
        patch -p1 --forward --no-backup-if-mismatch -F0 < /tmp/upstream/$d.diff || exit 1; done && \
    grep -Fq 'do_not_specialize_on_alignment=["SeqLens", "num_tokens", "stride_lse_h"]' $P/vllm/models/inkling2/nvidia/ops/attention_sm90.py && \
    grep -Fq 'SPLIT_K = min(kernel_config["split_k"], triton.cdiv(K, BLOCK_K))' $P/vllm/lora/ops/triton_ops/lora_shrink_op.py && \
    python3 -c "import ast,sys; [ast.parse(open(f).read()) for f in sys.argv[1:]]" \
        $P/vllm/models/inkling2/nvidia/ops/sconv.py $P/vllm/models/inkling2/nvidia/ops/attention_sm90.py \
        $P/vllm/models/inkling2/nvidia/ops/trtllm_bmm.py $P/vllm/lora/ops/triton_ops/lora_shrink_op.py && \
    rm -rf /tmp/upstream
COPY docker/patch_prefill_split.py /tmp/patch_prefill_split.py
RUN python3 /tmp/patch_prefill_split.py "$V" && \
    python3 /tmp/patch_prefill_split.py "$V" | grep -c 'already patched' | grep -qx 2 && \
    grep -Fq 'prefill_sm120.FLAGS.active' "$V/attention.py" && \
    grep -Fq 'def _rel_prefill_kernel(' "$V/ops/attention_prefill_sm120.py" && \
    grep -Fq '@triton.jit(do_not_specialize_on_alignment=["SeqLens", "num_tokens", "stride_lse_h"])' \
        "$V/ops/attention_sm90.py" && \
    python3 -c "import ast,sys; [ast.parse(open(f).read()) for f in sys.argv[1:]]" \
        "$V/attention.py" "$V/ops/attention_prefill_sm120.py" && \
    rm /tmp/patch_prefill_split.py

FROM r28 AS r29
ARG VLLM_DIR=/usr/local/lib/python3.14/dist-packages/vllm
COPY docker/patch_dbo_keep_pcie.py /tmp/patch_dbo_keep_pcie.py
RUN python3 /tmp/patch_dbo_keep_pcie.py "$VLLM_DIR" && \
    python3 /tmp/patch_dbo_keep_pcie.py "$VLLM_DIR" | grep -c 'already patched' | grep -qx 2 && \
    grep -Fq 'overlay r29 DBO keep PCIe' "$VLLM_DIR/distributed/device_communicators/cuda_communicator.py" && \
    grep -Fq 'overlay r29 DBO keep PCIe' "$VLLM_DIR/distributed/device_communicators/flashinfer_pcie_ipc_all_reduce.py" && \
    python3 -c "import ast,sys; [ast.parse(open(f).read()) for f in sys.argv[1:]]" \
        "$VLLM_DIR/distributed/device_communicators/cuda_communicator.py" \
        "$VLLM_DIR/distributed/device_communicators/flashinfer_pcie_ipc_all_reduce.py" && \
    rm /tmp/patch_dbo_keep_pcie.py

FROM r29 AS r30
ARG VLLM_DIR=/usr/local/lib/python3.14/dist-packages/vllm
ARG V=/usr/local/lib/python3.14/dist-packages/vllm/models/inkling2/nvidia
COPY docker/patch_ordered_gemm.py /tmp/patch_ordered_gemm.py
COPY docker/gpu_gate_gemm.py /opt/inkling2/gpu_gate_gemm.py
RUN python3 /tmp/patch_ordered_gemm.py "$VLLM_DIR" && \
    grep -Fq 'VLLM_INKLING_ORDERED_GEMM' "$V/ops/ordered_gemm.py" && \
    grep -Fq 'self._inkling_ordered_gemm_shadow.begin_step()' "$VLLM_DIR/v1/worker/gpu/model_runner.py" && \
    grep -Fq 'prefill_sm120.FLAGS.active' "$V/attention.py" && \
    grep -Fq 'ordered_linear("attention_out"' "$V/attention.py" && \
    rm /tmp/patch_ordered_gemm.py

# r31 (2026-12-01): r29 + the verify-shard installer, then the ordered GEMM. patch_verify_shard.py pins the runner at its
# r14 hash, so it cannot follow r30; patch_ordered_gemm.py accepts the runner it writes. The packet tiles' thread
# layouts are the ones Triton 3.8.0 (the base image's) gives the stock verifier kernel: re-run gpu_gate_verify_shard.py
# after any change of Triton.
FROM r29 AS r31
ARG VLLM_DIR=/usr/local/lib/python3.14/dist-packages/vllm
ARG V=/usr/local/lib/python3.14/dist-packages/vllm/models/inkling2/nvidia
COPY docker/patch_verify_shard.py docker/inkling_verify_shard.py docker/patch_ordered_gemm.py /tmp/
COPY docker/gpu_gate_gemm.py docker/gpu_gate_verify_shard.py /opt/inkling2/
RUN python3 /tmp/patch_verify_shard.py "$VLLM_DIR" && \
    grep -Fq 'self._inkling_verify_sample = initialize(self)' "$VLLM_DIR/v1/worker/gpu/model_runner.py" && \
    grep -Fq 'def verify_packets(' "$VLLM_DIR/v1/worker/gpu/sample/inkling_verify_shard.py" && \
    python3 /tmp/patch_ordered_gemm.py "$VLLM_DIR" && \
    grep -Fq 'VLLM_INKLING_ORDERED_GEMM' "$V/ops/ordered_gemm.py" && \
    grep -Fq 'self._inkling_ordered_gemm_shadow.begin_step()' "$VLLM_DIR/v1/worker/gpu/model_runner.py" && \
    grep -Fq 'prefill_sm120.FLAGS.active' "$V/attention.py" && \
    grep -Fq 'ordered_linear("attention_out"' "$V/attention.py" && \
    rm /tmp/patch_verify_shard.py /tmp/inkling_verify_shard.py /tmp/patch_ordered_gemm.py
