"""Overlay r31: install the shard-local DSpark verifier (VLLM_INKLING_VERIFY_SHARD=1) in the vLLM package.

Its eight input pins are the day-0 files after the r14 overlay; r28 and r29 leave them unchanged. Apply it to the
r29 stage before patch_ordered_gemm.py, which accepts the runner this script writes.

Usage: python3 patch_verify_shard.py /path/to/site-packages/vllm
Keep inkling_verify_shard.py alongside this script.
"""
import ast
import hashlib
import sys
from pathlib import Path
from textwrap import indent

GPU = Path("v1/worker/gpu")
RUNNER = GPU / "model_runner.py"
BATCH_SHARD = GPU / "sample/batch_shard.py"
DRAFT_SHARD = GPU / "sample/inkling_draftshard.py"
MODULE = GPU / "sample/inkling_verify_shard.py"
EXPECT = {
    RUNNER: "a70e899a81e86524f80e5f0d10d03072e1785306e055ab9fe9bf3478529edd42",
    Path("distributed/parallel_state.py"): "1d963c4d94126e4e1ecb42585af20f320650b8692a0c491a426e683f3e2f192e",
    DRAFT_SHARD: "5ceec8108f1782d2c4163c031c0fd606cc3a4e788e5a9993e84f8aa81d43d073",
    BATCH_SHARD: "c59154826da412fed1208b09f4b76e9f7b79b8b7a59d2af96cefc4a9d09b3403",
    GPU / "sample/gumbel.py": "820184641a0e4ea48bd837d66724a85f1f6fc2edc3bc1354577e2d635c0a68f1",
    GPU / "spec_decode/draft_logits.py": "5a0edde7f879c4727901b20c2d482794efe968d6480918bba4492bfcafadd647",
    GPU / "spec_decode/rejection_sampler.py": "feed4269ecfb348f05d99c28205966f61022ecade6cd74069745af0826691bef",
    GPU / "spec_decode/rejection_sampler_utils.py": "5059fa1d31b875a4b225a33a96c1357981b9882063ebd1da757ef5107deb3717",
}

STOCK = """        sampler_output, num_sampled, num_rejected = self.sample(
            hidden_states, input_batch, grammar_output
        )
"""


def guarded(block, phase, *, before="", after=""):
    spacing = block[:len(block) - len(block.lstrip())]
    return f'{spacing}with guard("{phase}"):\n' + indent(before + block + after, "    ")


RUNNER_DRAFT = """            draft_shard_cache = getattr(self.speculator, "_draft_shard_cache", None)
            if draft_shard_cache is not None and input_batch.num_draft_tokens:
                draft_shard_cache.materialize(
                    input_batch.idx_mapping_np, input_batch.cu_num_logits_np,
                    self.sampler.sampling_states.temperature.np,
                )
"""
GUARDED_RUNNER_DRAFT = """            with guard("dense draft packing"):
                draft_shard_cache = getattr(self.speculator, "_draft_shard_cache", None)
                draft_inputs = None
                if draft_shard_cache is not None and input_batch.num_draft_tokens:
                    draft_inputs = draft_shard_cache.prepare_materialize(
                        input_batch.idx_mapping_np, input_batch.cu_num_logits_np,
                        self.sampler.sampling_states.temperature.np,
                    )
            if draft_inputs is not None:
                send, send_splits, owned_slots = draft_inputs
                dense_draft = all_to_all_vocab_shards(
                    send, send_splits, len(owned_slots) * draft_shard_cache.steps, guard=guard
                )
                with guard("dense draft cache write"):
                    draft_shard_cache.store_materialized(owned_slots, dense_draft)
"""
RUNNER_OWNERS = """            # Shard the inputs along the batch dimension to sample in parallel
            # across TP ranks.
            input_batch, sorted_logits_indices, grammar_output, shard_metadata = (
                self.batch_sharder.shard_sampler_inputs(input_batch, grammar_output)
            )
            # The hidden states must be gathered in rank-owner-sorted order
            # before computing the partial-vocab logits, so that the all-to-all
            # produces full-vocab logits for just the locally-owned requests.
            sample_hidden_states = hidden_states[sorted_logits_indices]
            local_logits = self.model.compute_logits_local(sample_hidden_states)
"""
GATHER_ARGS = """        if shard_metadata is not None:
            assert self.sampler is not None
            gather_num_nans = self.sampler.compute_nans
            logprobs_dims = (
                self.sampler.get_logprobs_dims(global_input_batch.idx_mapping_np)
                if guard is nullcontext else guard.logprobs_dims
            )
"""
RUNNER_LOCAL_SAMPLE = """        # A diffusion prefill has no logit rows even when a bitmask row
        # arrived for it.
        if grammar_output is not None and logits.shape[0] > 0:
            # Apply grammar bitmask to the logits in-place.
            assert self.structured_outputs_worker is not None
            self.structured_outputs_worker.apply_grammar_bitmask(
                logits,
                input_batch,
                grammar_output.structured_output_request_ids,
                grammar_output.grammar_bitmask,
            )

        sampler_output: SamplerOutput | None
        if input_batch.num_reqs == 0:
            # This rank owns no requests this step. It contributes an
            # all-padding block to the gather below.
            sampler_output = None
        elif input_batch.num_draft_tokens == 0 or self.rejection_sampler is None:
            assert self.sampler is not None
            sampler_output = self.sampler(logits, input_batch)
        else:
            # Rejection sampling for spec decoding.
            assert self.rejection_sampler is not None
            assert self.speculator is not None
            sampler_output = self.rejection_sampler(
                logits,
                input_batch,
                # Draft logits are needed for probabilistic rejection sampling.
                self.speculator.draft_logits,
            )
"""
EDITS = (
    (
        "        if self.is_pooling_model and self.is_last_pp_rank:\n"
        "            self.pooling_runner = PoolingRunner(self.model, self.vllm_config)\n",
        """        self._inkling_verify_sample = None
        if self.parallel_config.tensor_parallel_size == 2:
            from vllm.v1.worker.gpu.sample.inkling_verify_shard import initialize

            self._inkling_verify_sample = initialize(self)

        if self.is_pooling_model and self.is_last_pp_rank:
            self.pooling_runner = PoolingRunner(self.model, self.vllm_config)
""",
    ),
    (
        STOCK,
        """        r10_error = getattr(self, "_inkling_verify_r10_error", None)
        if r10_error is not None:
            raise RuntimeError(r10_error)
        overlay_output = None
        if self._inkling_verify_sample is not None:
            overlay_output = self._inkling_verify_sample(
                self, hidden_states, input_batch, grammar_output,
                cudagraph_stats=cudagraph_stats, skip_drafts=num_spec_tokens == 0,
                finished_req_ids=finished_req_ids,
            )
        if overlay_output is None:
            dense_sample = getattr(self, "_inkling_verify_dense_sample", None)
            if dense_sample is not None:
                overlay_output = dense_sample(self, hidden_states, input_batch, grammar_output)
        if overlay_output is None:
            sampler_output, num_sampled, num_rejected = self.sample(
                hidden_states, input_batch, grammar_output
            )
        else:
            sampler_output, num_sampled, num_rejected = overlay_output
""",
    ),
    ("import gc\n", "import gc\nfrom contextlib import nullcontext\n"),
    (
        "        grammar_output: GrammarOutput | None,\n    ) -> tuple[SamplerOutput, torch.Tensor, torch.Tensor]:",
        "        grammar_output: GrammarOutput | None,\n"
        "        *,\n        guard=nullcontext,\n    ) -> tuple[SamplerOutput, torch.Tensor, torch.Tensor]:",
    ),
    (
        RUNNER_DRAFT,
        "            if guard is nullcontext:\n" + indent(RUNNER_DRAFT, "    ")
        + "            else:\n" + indent(GUARDED_RUNNER_DRAFT, "    "),
    ),
    (
        RUNNER_OWNERS,
        guarded(RUNNER_OWNERS, "dense owners and local head", after="""            if guard is not nullcontext:
                guard.validate_head(local_logits, sum(shard_metadata.num_logits_per_rank))
"""),
    ),
    (
        "                shard_metadata.num_local_logits,\n            )\n"
        "            logits = logits[:, : self.vocab_size]\n",
        "                shard_metadata.num_local_logits, guard=guard,\n            )\n",
    ),
    (
        RUNNER_LOCAL_SAMPLE,
        guarded(RUNNER_LOCAL_SAMPLE, "dense owner sampling",
                before="        if shard_metadata is not None:\n"
                       "            logits = logits[:, : self.vocab_size]\n",
                after=GATHER_ARGS),
    ),
    (
        """                gather_num_nans=self.sampler.compute_nans,
                logprobs_dims=self.sampler.get_logprobs_dims(
                    global_input_batch.idx_mapping_np
                ),
""",
        """                gather_num_nans=gather_num_nans,
                logprobs_dims=logprobs_dims,
                guard=guard,
""",
    ),
)


def replace_once(source, old, new):
    matches = source.count(old)
    if matches != 1:
        raise ValueError(f"anchor matched {matches} times: {old[:80]!r}")
    return source.replace(old, new, 1)


def guard_region(source, start, stop, phase, *, before="", after=""):
    start_at = source.index(start)
    end_at = source.index(stop, start_at)
    block = source[start_at:end_at]
    return replace_once(source, block, guarded(block, phase, before=before, after=after))


def patch_draft_shard(source):
    source = replace_once(source, "    def materialize(self, slots, cu_num_logits, temperature):\n",
                          """    def prepare_materialize(self, slots, cu_num_logits, temperature):
""")
    return replace_once(source, """        dense = all_to_all_vocab_shards(
            send, [count * self.steps for count in counts], len(owned_slots) * self.steps
        )
        if len(owned_slots):
""", """        return send, [count * self.steps for count in counts], owned_slots

    def materialize(self, slots, cu_num_logits, temperature):
        inputs = self.prepare_materialize(slots, cu_num_logits, temperature)
        if inputs is None:
            return
        send, send_splits, owned_slots = inputs
        dense = all_to_all_vocab_shards(send, send_splits, len(owned_slots) * self.steps)
        self.store_materialized(owned_slots, dense)

    def store_materialized(self, owned_slots, dense):
        if len(owned_slots):
            device = self.local.device
""")


GATHER_INTO = """def _gather_into(output, source, comm, tp):
    if comm is not None:
        comm.all_gather(output, source)
    else:
        torch.distributed.all_gather_into_tensor(output, source, group=tp.device_group)


"""


def patch_batch_shard(source):
    source = replace_once(source, "from dataclasses", "from contextlib import nullcontext\nfrom dataclasses")
    source = replace_once(source, "send_splits: list[int], num_local_rows: int\n",
                          "send_splits: list[int], num_local_rows: int, *, guard=nullcontext\n")
    source = guard_region(
        source, "    tp_size = len(send_splits)\n", "    if pynccl_comm is not None:\n",
        "dense logits exchange buffers",
        after="""    logits_shard = logits_shard.contiguous()
    device_group = get_tp_group().device_group if pynccl_comm is None else None
""",
    )
    source = replace_once(source, "recv, logits_shard.contiguous(), recv_splits, send_splits",
                          "recv, logits_shard, recv_splits, send_splits")
    source = replace_once(source, "        logits_shard.contiguous(),\n",
                          "        logits_shard,\n")
    source = replace_once(source, "            group=get_tp_group().device_group,\n",
                          "            group=device_group,\n")
    # The reshape may allocate a concatenated buffer after the exchange.
    source = replace_once(source, "    return (\n        recv.view(",
                          "    dense = (\n        recv.view(")
    source = guard_region(source, "    shard_width = recv.shape[-1]", "\n\ndef _shard_grammar",
                          "dense logits exchange result")
    source = replace_once(source, "\n\ndef _shard_grammar", "    return dense\n\n\ndef _shard_grammar")

    source = replace_once(source, "def _gather_logprobs_tensors(", GATHER_INTO + "def _gather_logprobs_tensors(")
    source = replace_once(source, "    device: torch.device,\n) -> LogprobsTensors:",
                          "    device: torch.device,\n    *,\n    guard=nullcontext,\n) -> LogprobsTensors:")
    source = guard_region(
        source, "    num_logprobs, max_token_ids = logprobs_dims\n", "    gathered_ids_ranks =",
        "dense logprobs gather buffers",
        after="""    if guard is not nullcontext:
        tp, comm = get_tp_group(), get_tp_pynccl_comm()
        gathered_ids_ranks = send_ids_ranks.new_empty(
            num_send_rows * tp.world_size, num_logprob_cols + 1
        )
        gathered_logprobs = send_logprobs.new_empty(
            num_send_rows * tp.world_size, num_logprob_cols
        )
""",
    )
    source = replace_once(source, """    gathered_ids_ranks = tensor_model_parallel_all_gather(send_ids_ranks, dim=0)
    gathered_logprobs = tensor_model_parallel_all_gather(send_logprobs, dim=0)
""", """    if guard is nullcontext:
        gathered_ids_ranks = tensor_model_parallel_all_gather(send_ids_ranks, dim=0)
        gathered_logprobs = tensor_model_parallel_all_gather(send_logprobs, dim=0)
    else:
        _gather_into(gathered_ids_ranks, send_ids_ranks, comm, tp)
        _gather_into(gathered_logprobs, send_logprobs, comm, tp)
""")
    source = replace_once(source, "    return LogprobsTensors(\n", "    result = LogprobsTensors(\n")
    source = guard_region(source, "    num_reqs = global_batch.num_reqs\n", "\n\ndef gather_sampler_output",
                          "dense logprobs gather result")
    source = replace_once(source, "\n\ndef gather_sampler_output",
                          "    return result\n\n\ndef gather_sampler_output")

    source = replace_once(source, "    logprobs_dims: tuple[int, int] | None = None,\n",
                          "    logprobs_dims: tuple[int, int] | None = None,\n"
                          "    *,\n    guard=nullcontext,\n    prepare_local_output=None,\n")
    source = guard_region(
        source, "    max_num_logits_per_req = metadata.max_num_logits_per_req\n    num_packed_cols",
        "    # All-gather the sampler output tensors (excluding logprobs).\n",
        "dense sampler output gather buffers",
        before="""    if prepare_local_output is not None:
        local_output = prepare_local_output()
""",
        after="""    if guard is not nullcontext:
        tp, comm = get_tp_group(), get_tp_pynccl_comm()
        gathered = packed.new_empty(metadata.max_num_reqs_per_rank * tp.world_size, num_packed_cols)
""",
    )
    source = replace_once(source, "    gathered = tensor_model_parallel_all_gather(packed, dim=0)\n",
                          "    if guard is nullcontext:\n"
                          "        gathered = tensor_model_parallel_all_gather(packed, dim=0)\n"
                          "    else:\n        _gather_into(gathered, packed, comm, tp)\n")
    source = replace_once(source, "local_output, metadata, global_batch, local_batch, logprobs_dims, device\n",
                          "local_output, metadata, global_batch, local_batch, logprobs_dims, device, guard=guard\n")
    start = source.index("    # Unpack the gathered tensor into a sampler output object.\n")
    return source[:start] + guarded(source[start:], "dense sampler output gather result")


def apply(root):
    destination = root / MODULE
    if destination.exists():
        raise ValueError(f"{destination}: verify-shard module already exists")
    inputs = {}
    for relative, expected in EXPECT.items():
        path = root / relative
        raw = path.read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        if actual != expected:
            raise ValueError(f"{path}: SHA-256 {actual} != r14 input {expected}")
        inputs[relative] = raw
    runner = inputs[RUNNER].decode()
    for old, new in EDITS:
        runner = replace_once(runner, old, new)
    outputs = {
        MODULE: Path(__file__).with_name(MODULE.name).read_bytes(),
        RUNNER: runner.encode(),
        BATCH_SHARD: patch_batch_shard(inputs[BATCH_SHARD].decode()).encode(),
        DRAFT_SHARD: patch_draft_shard(inputs[DRAFT_SHARD].decode()).encode(),
    }
    for relative, source in outputs.items():
        ast.parse(source, filename=str(root / relative))
    for relative, source in outputs.items():
        (root / relative).write_bytes(source)
    print(f"verify_shard: installed {destination} and patched runner, batch sharder, and draft cache")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    try:
        apply(Path(sys.argv[1]))
    except (OSError, ValueError, SyntaxError) as exc:
        sys.exit(f"verify_shard: {exc}")
