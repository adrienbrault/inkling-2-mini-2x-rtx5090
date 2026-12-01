#!/usr/bin/env bash
# Serve Inkling-2-Mini on two RTX 5090s with vLLM: tensor parallel 2, the checkpoint's DSpark drafter, 1,048,576-token
# context, fp8 KV cache, split-KV prefill attention (overlay r28) and dual-batch overlap of long prefill steps (overlay
# r29), an ordered BF16 GEMM tile bit-identical to cuBLAS (overlay r30) and shard-local draft verification (overlay
# r31), serving the one name inkling-2-mini. The abliterated name (ABLIT=1) and the DFlash2 drafter (DRAFTER=dflash2
# with DRAFT_DIR) are opt-in.
#
#   bash scripts/build-image.sh                                    # once: day-0 vLLM image + the SM120 overlay (r31)
#   MODEL_DIR=/path/to/Inkling-2-Mini bash scripts/serve.sh         # the first launch per image warms the Triton cache
#   # optional abliterated name inkling-2-mini-ablit beside inkling-2-mini:
#   scripts/fetch-adapter.sh /path/to/Inkling-2-Mini-ablit           # once
#   MODEL_DIR=/path/to/Inkling-2-Mini ABLIT=1 bash scripts/serve.sh
#   # optional DFlash2 arm (its own image, overlay r15):
#   bash scripts/build-image.sh dflash2
#   scripts/fetch-drafter.sh "$HOME/Inkling-2-Mini-DFlash2"          # once: the DFlash2 drafter (absolute path)
#   MODEL_DIR=/path/to/Inkling-2-Mini DRAFT_DIR="$HOME/Inkling-2-Mini-DFlash2" DRAFTER=dflash2 bash scripts/serve.sh
#
# MODEL_DIR holds the official checkpoint (huggingface.co/thinkingmachines/Inkling-2-Mini, NVFP4/MXFP8, ~20 GB with the
# drafter's mtp.safetensors). The server listens on PORT (default 8000) and serves the id "inkling-2-mini".
# Settings and their measurement sources: docs/CONFIGURATION.md. DSpark is the checkpoint's own head and the default
# (2026-11-25): it keeps compact conv pages, draft sharding and in-kernel drafter RoPE. DFlash2 is a separate 0.5B
# block-diffusion drafter with seven draft tokens, bf16 drafter cache and Triton attention: faster on short prompts
# (+37 % at one stream on Spec-Bench) but -11 % / -16 % per stream on the agent replay, which is why it is opt-in.
# The target uses fp8 KV by default, TP2 uses FlashInfer PCIe IPC and batch-sharded sampling.
# The launcher also enables fair prefill, the decode-aware step budget and the Rust frontend, and persists Triton
# kernels in CACHE_DIR. The pinned base needs custom all-reduce and FlashInfer warmup autotune disabled on SM120.
# With DSpark at TP2 it sets VLLM_INKLING_PREFILL_SPLIT=1 (split-KV prefill attention over >= 8K cached keys; not
# bitwise, see README "Split-KV prefill attention") and VLLM_INKLING_PREFILL_SHORT=1 (bitwise 64-row tiles for short
# chunks). Before the first boot of an image it runs docker/warm_cache.py on one GPU, which compiles every Triton
# variant those flags can launch into CACHE_DIR, so their first use does not compile on the request path
# (WARM_CACHE=0 skips it).
# With DSpark at TP2 and no adapter it also sets DBO=1: vLLM's dual-batch overlap (--enable-dbo, all-reduce-overlap
# schedule) splits prefill steps of >= 1,536 tokens into two halves whose all-reduces overlap the other half's compute;
# decode steps never split. VLLM_INKLING_DBO_KEEP_PCIE=1 (overlay r29) keeps the FlashInfer PCIe IPC all-reduce for
# those unsplit steps, which vLLM otherwise switches off under DBO. Not bitwise, see README "Dual-batch overlap".
# vLLM refuses DBO together with LoRA, so ABLIT=1 leaves DBO off.
# With DSpark at TP2 it also sets VLLM_INKLING_ORDERED_GEMM=1 (overlay r30): the bf16 projections with 17 to 64 rows run
# on a Triton tile whose output is bit-identical to cuBLAS (gated per shape; any other shape keeps cuBLAS).
# With DSpark at TP2, batch-sharded sampling and draft sharding it also sets VLLM_INKLING_VERIFY_SHARD=1 (overlay r31):
# each card verifies the drafts against its own vocabulary shard and the cards exchange small packets instead of the
# FP32 full-row target logits; greedy and seeded output is identical to the dense path. Steps the packets do not cover
# fall back to the dense exchange. Roll back with the r30 image (scripts/build-image.sh r30, IMAGE=...:sm120-r30), not
# by setting the flag to 0 on the r31 image, which was not measured.
set -euo pipefail

die() { printf 'serve.sh: %s\n' "$*" >&2; exit 1; }

readable_file() { [[ -f "$1" && -r "$1" && -s "$1" ]]; }
mount_path() {
  local path=$1
  if [[ $path != /* ]]; then path=./$path; fi
  path=$(cd -P -- "$path" && pwd) || return 1
  [[ $path != *:* && $path != *$'\n'* ]] || return 1
  printf '%s\n' "$path"
}

MODEL_DIR=${MODEL_DIR:-}
CACHE_DIR=${CACHE_DIR:-$HOME/.cache/inkling2-vllm}
PORT=${PORT:-8000}
BIND=${BIND:-127.0.0.1}
GPUS=${GPUS:-0,1}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-1048576}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-16}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.92}
# The abliteration adapter (scripts/fetch-adapter.sh) is off by default (2026-12-01). ABLIT=1 serves it as the second
# name inkling-2-mini-ablit from ABLIT_DIR (default: MODEL_DIR-ablit, next to the checkpoint).
ABLIT=${ABLIT:-0}
[[ $ABLIT =~ ^[01]$ ]] || die "ABLIT must be 0 or 1"
if [[ $ABLIT == 1 ]]; then
  ABLIT_DIR=${ABLIT_DIR:-${MODEL_DIR%/}-ablit}
else
  ABLIT_DIR=
fi
# The drafter: dspark (default, the checkpoint's own head), dflash2 or none. DFlash2 lives in its own directory
# (DRAFT_DIR) and needs its own image (overlay r15, scripts/build-image.sh dflash2) plus VLLM_INKLING_DFLASH2_SM120=1,
# which serve.sh sets for it.
DRAFTER=${DRAFTER:-dspark}
if [[ $DRAFTER == dflash2 ]]; then
  IMAGE=${IMAGE:-inkling2-rtx5090:sm120-r15}
else
  IMAGE=${IMAGE:-inkling2-rtx5090:sm120-r31}
fi
WARM_CACHE=${WARM_CACHE:-1}
DRAFT_DIR=${DRAFT_DIR:-}
draft_mount=()
KV_CACHE_DTYPE=${KV_CACHE_DTYPE:-fp8}
FAIR_PREFILL=${FAIR_PREFILL:-1}
VLLM_USE_RUST_FRONTEND=${VLLM_USE_RUST_FRONTEND:-1}
VLLM_DECODE_STEP_BUDGET=${VLLM_DECODE_STEP_BUDGET:-1024}
VLLM_INKLING_CONVPAGE_PROBE=${VLLM_INKLING_CONVPAGE_PROBE:-0}

[[ $PORT =~ ^[1-9][0-9]{0,4}$ ]] && (( PORT <= 65535 )) ||
  die "PORT must be an integer from 1 to 65535"
[[ $BIND =~ ^(0|[1-9][0-9]{0,2})\.(0|[1-9][0-9]{0,2})\.(0|[1-9][0-9]{0,2})\.(0|[1-9][0-9]{0,2})$ ]] ||
  die "BIND must be an IPv4 address (for example, 127.0.0.1 or 0.0.0.0)"
for octet in "${BASH_REMATCH[@]:1}"; do
  (( octet <= 255 )) || die "BIND must be an IPv4 address"
done
[[ $GPUS =~ ^(0|[1-9][0-9]*)(,(0|[1-9][0-9]*))?$ ]] ||
  die "GPUS must be one GPU index or two comma-separated GPU indices"
tp=1
if [[ $GPUS == *,* ]]; then
  [[ ${GPUS%,*} != "${GPUS#*,}" ]] || die "GPUS must contain distinct GPU indices"
  tp=2
fi
[[ $MAX_MODEL_LEN =~ ^[1-9][0-9]*$ ]] || die "MAX_MODEL_LEN must be a positive integer"
[[ $MAX_NUM_SEQS =~ ^[1-9][0-9]*$ ]] || die "MAX_NUM_SEQS must be a positive integer"
[[ $GPU_MEMORY_UTILIZATION =~ ^((0?\.[0-9]+)|1(\.0+)?)$ && ! $GPU_MEMORY_UTILIZATION =~ ^0?\.0+$ ]] ||
  die "GPU_MEMORY_UTILIZATION must be a number greater than 0 and at most 1"
[[ $VLLM_DECODE_STEP_BUDGET =~ ^(0|[1-9][0-9]*)$ ]] || die "VLLM_DECODE_STEP_BUDGET must be a nonnegative integer"
[[ $KV_CACHE_DTYPE == fp8 || $KV_CACHE_DTYPE == auto ]] || die "KV_CACHE_DTYPE must be fp8 or auto"
[[ $IMAGE =~ ^[[:alnum:]][[:alnum:]_.:/@-]*$ ]] || die "IMAGE must be a Docker image reference"

tp2=0
if (( tp == 2 )); then tp2=1; fi
conv_pages=0
if [[ $DRAFTER == dspark && $tp2 == 1 && $KV_CACHE_DTYPE == fp8 ]]; then conv_pages=1; fi
BATCH_SHARDED_SAMPLING=${BATCH_SHARDED_SAMPLING:-$tp2}
VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=${VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC:-$tp2}
VLLM_INKLING_CONV_PAGE=${VLLM_INKLING_CONV_PAGE:-$conv_pages}
draft_shard=0
if [[ $DRAFTER == dspark && $tp2 == 1 && $BATCH_SHARDED_SAMPLING == 1 ]]; then draft_shard=1; fi
VLLM_INKLING_DRAFT_SHARD=${VLLM_INKLING_DRAFT_SHARD:-$draft_shard}
rope_on_the_fly=0
if [[ $DRAFTER == dspark ]]; then rope_on_the_fly=1; fi
VLLM_INKLING_DRAFT_ROPE_ONTHEFLY=${VLLM_INKLING_DRAFT_ROPE_ONTHEFLY:-$rope_on_the_fly}
# Overlay r28 prefill attention: on for the served DSpark TP2 configuration, off otherwise (the DFlash2 image has no
# r28 code; other combinations are unmeasured).
prefill_attn=0
if [[ $DRAFTER == dspark && $tp2 == 1 ]]; then prefill_attn=1; fi
VLLM_INKLING_PREFILL_SPLIT=${VLLM_INKLING_PREFILL_SPLIT:-$prefill_attn}
VLLM_INKLING_PREFILL_SHORT=${VLLM_INKLING_PREFILL_SHORT:-$prefill_attn}
# Dual-batch overlap (overlay r29): on for the served DSpark TP2 configuration without the adapter, off otherwise
# (vLLM refuses DBO with LoRA; the DFlash2 image has no r29 code; other combinations are unmeasured).
dbo=0
if [[ $DRAFTER == dspark && $tp2 == 1 && $ABLIT == 0 ]]; then dbo=1; fi
DBO=${DBO:-$dbo}
VLLM_INKLING_DBO_KEEP_PCIE=${VLLM_INKLING_DBO_KEEP_PCIE:-$DBO}
# Ordered BF16 GEMM (overlay r30): on for the served DSpark TP2 configuration (its routes are the TP2 shapes; the
# DFlash2 image has no r30 code). Bit-identical, so it is independent of ABLIT and DBO.
ordered_gemm=0
if [[ $DRAFTER == dspark && $tp2 == 1 ]]; then ordered_gemm=1; fi
VLLM_INKLING_ORDERED_GEMM=${VLLM_INKLING_ORDERED_GEMM:-$ordered_gemm}
# Verify-shard packets (overlay r31): on wherever draft sharding is on (DSpark, TP2, batch-sharded sampling), as on the
# measurement host; with ABLIT=1 that combination was not screened. The r30 and earlier images ignore the variable.
verify_shard=0
if [[ $VLLM_INKLING_DRAFT_SHARD == 1 ]]; then verify_shard=1; fi
VLLM_INKLING_VERIFY_SHARD=${VLLM_INKLING_VERIFY_SHARD:-$verify_shard}
for name in FAIR_PREFILL BATCH_SHARDED_SAMPLING VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC VLLM_USE_RUST_FRONTEND \
            VLLM_INKLING_CONV_PAGE VLLM_INKLING_DRAFT_SHARD VLLM_INKLING_DRAFT_ROPE_ONTHEFLY VLLM_INKLING_CONVPAGE_PROBE \
            VLLM_INKLING_PREFILL_SPLIT VLLM_INKLING_PREFILL_SHORT DBO VLLM_INKLING_DBO_KEEP_PCIE VLLM_INKLING_VERIFY_SHARD \
            WARM_CACHE; do
  [[ ${!name} =~ ^[01]$ ]] || die "$name must be 0 or 1"
done
[[ $VLLM_INKLING_ORDERED_GEMM =~ ^(0|1|shadow)$ ]] || die "VLLM_INKLING_ORDERED_GEMM must be 0, 1 or shadow"
[[ $DRAFTER == dflash2 || $DRAFTER == dspark || $DRAFTER == none ]] ||
  die "DRAFTER must be dflash2, dspark or none"
if (( tp == 1 )); then
  [[ $DRAFTER == none ]] || die "set DRAFTER=none when selecting one GPU"
  [[ $BATCH_SHARDED_SAMPLING == 0 && $VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC == 0 ]] ||
    die "batch-sharded sampling and FlashInfer PCIe IPC require two GPUs"
fi
[[ $VLLM_INKLING_CONV_PAGE == 0 || $conv_pages == 1 ]] ||
  die "VLLM_INKLING_CONV_PAGE=1 requires two GPUs, DSpark and KV_CACHE_DTYPE=fp8"
[[ $VLLM_INKLING_DRAFT_SHARD == 0 || $draft_shard == 1 ]] ||
  die "VLLM_INKLING_DRAFT_SHARD=1 requires two GPUs, DSpark and BATCH_SHARDED_SAMPLING=1"
[[ ($VLLM_INKLING_PREFILL_SPLIT == 0 && $VLLM_INKLING_PREFILL_SHORT == 0) || $DRAFTER != dflash2 ]] ||
  die "the DFlash2 image (overlay r15) has no r28 prefill attention: leave VLLM_INKLING_PREFILL_SPLIT/SHORT at 0"
[[ ($DBO == 0 && $VLLM_INKLING_DBO_KEEP_PCIE == 0) || $DRAFTER != dflash2 ]] ||
  die "the DFlash2 image (overlay r15) has no r29 code: leave DBO and VLLM_INKLING_DBO_KEEP_PCIE at 0"
[[ $VLLM_INKLING_ORDERED_GEMM == 0 || $DRAFTER != dflash2 ]] ||
  die "the DFlash2 image (overlay r15) has no r30 code: leave VLLM_INKLING_ORDERED_GEMM at 0"
[[ $VLLM_INKLING_VERIFY_SHARD == 0 || ($DRAFTER == dspark && $VLLM_INKLING_DRAFT_SHARD == 1) ]] ||
  die "VLLM_INKLING_VERIFY_SHARD=1 requires DSpark at TP2 with VLLM_INKLING_DRAFT_SHARD=1 (the DFlash2 image has no r31 code)"
[[ $DBO == 0 || $tp2 == 1 ]] || die "DBO=1 requires two GPUs"
[[ $DBO == 0 || $ABLIT == 0 ]] || die "DBO=1 cannot be combined with ABLIT=1: vLLM refuses dual-batch overlap with LoRA"

[[ $MODEL_DIR == /* && -d $MODEL_DIR && -r $MODEL_DIR && -x $MODEL_DIR ]] ||
  die "MODEL_DIR must be an absolute path to a readable checkpoint directory"
MODEL_DIR=$(mount_path "$MODEL_DIR") || die "MODEL_DIR cannot be mounted (check access and colons in its path)"
readable_file "$MODEL_DIR/config.json" || die "MODEL_DIR is missing readable config.json"
readable_file "$MODEL_DIR/tokenizer_config.json" || die "MODEL_DIR is missing readable tokenizer_config.json"
if ! readable_file "$MODEL_DIR/tokenizer.json" && ! readable_file "$MODEL_DIR/tokenizer.model" &&
   ! { readable_file "$MODEL_DIR/vocab.json" && readable_file "$MODEL_DIR/merges.txt"; }; then
  die "MODEL_DIR is missing tokenizer data (tokenizer.json, tokenizer.model, or vocab.json and merges.txt)"
fi
readable_file "$MODEL_DIR/mtp.safetensors" || die "MODEL_DIR is missing readable mtp.safetensors"
index="$MODEL_DIR/model.safetensors.index.json"
if [[ -e $index || -L $index ]]; then
  python3 - "$index" <<'PY'
import json
import os
import sys
from pathlib import Path

index = Path(sys.argv[1])
try:
    weights = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    if not isinstance(weights, dict) or not weights:
        raise ValueError("expected a nonempty weight_map")
    for name in weights.values():
        if not isinstance(name, str) or name != Path(name).name or not name.endswith(".safetensors"):
            raise ValueError(f"invalid shard name {name!r}")
    for name in sorted(set(weights.values())):
        shard = index.parent / name
        if not shard.is_file() or not os.access(shard, os.R_OK) or shard.stat().st_size == 0:
            raise ValueError(f"missing, unreadable or empty shard {name}")
except (OSError, KeyError, TypeError, ValueError) as exc:
    sys.exit(f"serve.sh: cannot validate {index.name}: {exc}")
PY
fi
shopt -s nullglob
weights=0
for shard in "$MODEL_DIR"/*.safetensors; do
  [[ $shard != "$MODEL_DIR/mtp.safetensors" ]] || continue
  readable_file "$shard" || die "MODEL_DIR has an unreadable or empty weight shard: ${shard##*/}"
  weights=1
done
(( weights )) || die "MODEL_DIR needs at least one target weight shard (*.safetensors) in addition to mtp.safetensors"

if [[ $DRAFTER == dflash2 ]]; then
  [[ $DRAFT_DIR == /* && -d $DRAFT_DIR && -r $DRAFT_DIR && -x $DRAFT_DIR ]] ||
    die "DRAFT_DIR must be an absolute path to a readable DFlash2 drafter directory (scripts/fetch-drafter.sh)"
  DRAFT_DIR=$(mount_path "$DRAFT_DIR") || die "DRAFT_DIR cannot be mounted (check access and colons in its path)"
  readable_file "$DRAFT_DIR/config.json" || die "DRAFT_DIR is missing readable config.json"
  shopt -s nullglob
  draft_weights=("$DRAFT_DIR"/*.safetensors)
  shopt -u nullglob
  (( ${#draft_weights[@]} )) || die "DRAFT_DIR needs at least one *.safetensors file"
  draft_mount=(-v "$DRAFT_DIR:/draft:ro")
fi

if [[ -n $ABLIT_DIR ]]; then
  [[ -d $ABLIT_DIR && -r $ABLIT_DIR && -x $ABLIT_DIR ]] || die "ABLIT_DIR must be a readable adapter directory"
  ABLIT_DIR=$(mount_path "$ABLIT_DIR") || die "ABLIT_DIR cannot be mounted (check access and colons in its path)"
  for file in adapter_config.json adapter_model.safetensors; do
    readable_file "$ABLIT_DIR/$file" || die "ABLIT_DIR is missing readable $file"
  done
fi

command -v docker >/dev/null || die "Docker is required"
existing=$(docker container ls --all --filter 'name=^/inkling$' --format '{{.Names}}') ||
  die "cannot query Docker containers. Check daemon access"
[[ -z $existing ]] || die 'a container named inkling already exists. Stop it with docker stop inkling, or remove it if stopped'
docker image inspect "$IMAGE" >/dev/null 2>&1 ||
  die "image $IMAGE is unavailable locally. Build it with the same IMAGE value using scripts/build-image.sh"

mkdir -p -- "$CACHE_DIR" && [[ -r $CACHE_DIR && -w $CACHE_DIR && -x $CACHE_DIR ]] ||
  die "CACHE_DIR must be a readable, writable directory"
CACHE_DIR=$(mount_path "$CACHE_DIR") || die "CACHE_DIR cannot be mounted (check access and colons in its path)"

# One-time Triton warm-up for the r28 prefill kernels, per image and window: compiles every variant into CACHE_DIR on
# the first selected GPU (about 15 s on the measurement host, then cache hits), so the split kernels' first use does not
# compile on the request path.
if [[ $WARM_CACHE == 1 && ($VLLM_INKLING_PREFILL_SPLIT == 1 || $VLLM_INKLING_PREFILL_SHORT == 1) ]]; then
  image_id=$(docker image inspect -f '{{.Id}}' "$IMAGE") || die "cannot inspect image $IMAGE"
  image_id=${image_id#sha256:}
  marker="$CACHE_DIR/warm-cache/${image_id:0:16}-$MAX_MODEL_LEN.done"
  if [[ ! -e $marker ]]; then
    overlay_dir=$(mount_path "$(dirname -- "${BASH_SOURCE[0]}")/../docker") || die "cannot locate the docker/ directory"
    readable_file "$overlay_dir/warm_cache.py" || die "docker/warm_cache.py is missing"
    printf 'Warming the Triton cache for the r28 prefill kernels (once per image and window)\n'
    docker run --rm --gpus "\"device=${GPUS%%,*}\"" --ipc=host -e TRITON_CACHE_DIR=/root/.cache/triton \
      -v "$CACHE_DIR:/root/.cache" -v "$overlay_dir:/overlay:ro" --entrypoint python3 "$IMAGE" \
      /overlay/warm_cache.py --max-model-len "$MAX_MODEL_LEN" ||
      die "the Triton warm-up failed (see its output above); WARM_CACHE=0 skips it"
    mkdir -p -- "$CACHE_DIR/warm-cache" && : > "$marker"
  fi
fi

docker_args=(--rm --name inkling --gpus "\"device=$GPUS\"" --ipc=host --stop-timeout 30 -p "$BIND:$PORT:8000"
             -e TRITON_CACHE_DIR=/root/.cache/triton -e "VLLM_DECODE_STEP_BUDGET=$VLLM_DECODE_STEP_BUDGET"
             -v "$MODEL_DIR:/models/inkling-2-mini:ro" -v "$CACHE_DIR:/root/.cache")
if [[ ${#draft_mount[@]} -gt 0 ]]; then docker_args+=("${draft_mount[@]}"); fi
server_args=(/models/inkling-2-mini --served-model-name inkling-2-mini --port 8000
             --tensor-parallel-size "$tp" --max-model-len "$MAX_MODEL_LEN"
             --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" --max-num-seqs "$MAX_NUM_SEQS"
             --reasoning-parser inkling --enable-auto-tool-choice --tool-call-parser inkling
             --kernel-config '{"enable_flashinfer_autotune":false}' --disable-custom-all-reduce
             --enable-prompt-tokens-details --kv-cache-dtype "$KV_CACHE_DTYPE")
for name in VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC VLLM_INKLING_CONV_PAGE VLLM_INKLING_DRAFT_SHARD \
            VLLM_INKLING_DRAFT_ROPE_ONTHEFLY VLLM_USE_RUST_FRONTEND VLLM_INKLING_CONVPAGE_PROBE \
            VLLM_INKLING_PREFILL_SPLIT VLLM_INKLING_PREFILL_SHORT VLLM_INKLING_DBO_KEEP_PCIE VLLM_INKLING_VERIFY_SHARD; do
  if [[ ${!name} == 1 ]]; then docker_args+=(-e "$name=1"); fi
done
# shadow: serve cuBLAS, also run the ordered tile and log differing bits per site (INKLING_ORDERED_GEMM_SHADOW lines)
if [[ $VLLM_INKLING_ORDERED_GEMM != 0 ]]; then docker_args+=(-e "VLLM_INKLING_ORDERED_GEMM=$VLLM_INKLING_ORDERED_GEMM"); fi
if [[ $DRAFTER == dspark ]]; then
  server_args+=(--speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic","kv_cache_dtype":"auto"}')
elif [[ $DRAFTER == dflash2 ]]; then
  server_args+=(--speculative-config '{"method":"dflash","model":"/draft","num_speculative_tokens":7,"kv_cache_dtype":"auto","attention_backend":"TRITON_ATTN"}')
  # Overlay r15: the draft's own layers reach vllm.ir and its context-KV precompute calls the compiled core; these move
  # the norms and RoPE onto native/Triton implementations. TRITON_ATTN above is the one backend with SM12x kernels that
  # also declares non-causal attention, which this draft needs.
  server_args+=(--ir-op-priority '{"rms_norm":["native"],"fused_add_rms_norm":["native"],"rotary_embedding":["native"],"rotary_embedding_query_only":["native"]}'
                --compilation-config '{"custom_ops":["-silu_and_mul"]}')
  docker_args+=(-e VLLM_INKLING_DFLASH2_SM120=1)
fi
# 64-token blocks: compact conv pages require them with DSpark, and the DFlash2 screen ran with them (a larger block
# amortises per-step drafter work; the pool grew rather than shrank at this size).
if [[ $VLLM_INKLING_CONV_PAGE == 1 || $DRAFTER == dflash2 ]]; then server_args+=(--block-size 64); fi
if [[ $BATCH_SHARDED_SAMPLING == 1 ]]; then server_args+=(--enable-batch-sharded-sampling); fi
if [[ $FAIR_PREFILL == 1 ]]; then
  server_args+=(--long-prefill-token-threshold 768 --long-prefill-token-threshold-adaptive)
fi
if [[ $DBO == 1 ]]; then
  # Split only prefill steps of >= 1,536 tokens (2,048-token chunks into two halves); 768 measured no faster and cost
  # decode. The decode threshold above any step size keeps every decode step whole.
  server_args+=(--enable-dbo --dbo-schedule all-reduce-overlap --dbo-prefill-token-threshold 1536
                --dbo-decode-token-threshold 1000000)
fi
if [[ -n $ABLIT_DIR ]]; then
  # overlay r13: with no adapter request in a step, skip the LoRA delta work entirely, and keep Inkling's logits head
  # (the adapter does not touch lm_head), so inkling-2-mini runs as without LoRA. Do not add --specialize-active-lora:
  # its single-group capture would drop the adapter in batches that mix both names.
  docker_args+=(-v "$ABLIT_DIR:/lora:ro" -e VLLM_INKLING_LORA_SKIP=1 -e VLLM_INKLING_LORA_HEAD=1)
  # Without explicit targets, vLLM assumes the LoRA may target lm_head and refuses --enable-batch-sharded-sampling.
  server_args+=(--enable-lora --max-lora-rank 8 --max-loras 1 --lora-target-modules wo_ud
                --lora-modules inkling-2-mini-ablit=/lora)
fi

printf 'Starting Inkling at http://%s:%s (TP%s)\n' "$BIND" "$PORT" "$tp"
for name in MODEL_DIR CACHE_DIR IMAGE PORT BIND GPUS MAX_MODEL_LEN MAX_NUM_SEQS GPU_MEMORY_UTILIZATION ABLIT ABLIT_DIR \
            DRAFTER DRAFT_DIR KV_CACHE_DTYPE FAIR_PREFILL BATCH_SHARDED_SAMPLING VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC \
            VLLM_DECODE_STEP_BUDGET VLLM_INKLING_CONV_PAGE VLLM_INKLING_DRAFT_SHARD VLLM_INKLING_DRAFT_ROPE_ONTHEFLY VLLM_USE_RUST_FRONTEND \
            VLLM_INKLING_CONVPAGE_PROBE VLLM_INKLING_PREFILL_SPLIT VLLM_INKLING_PREFILL_SHORT DBO VLLM_INKLING_DBO_KEEP_PCIE \
            VLLM_INKLING_ORDERED_GEMM VLLM_INKLING_VERIFY_SHARD WARM_CACHE; do
  printf '  %s=%s\n' "$name" "${!name}"
done
exec docker run "${docker_args[@]}" "$IMAGE" "${server_args[@]}"
