#!/usr/bin/env python3
"""Overlay r29 (2026-12-01): keep FlashInfer PCIe IPC all-reduce enabled under dual-batch overlap.

vLLM disables the PCIe IPC backend outright when ubatching is configured (flashinfer_pcie_ipc_all_reduce.py
warmup: "does not yet support DBO or multi-ubatch execution"), so every decode step falls back to NCCL / custom AR
even though Inkling's DBO config (--dbo-decode-token-threshold 1000000) never splits a decode step. Overlap screen
20261201T095630Z: D1 prefill -9..-14 %, but fixed-work pi:10 -11 %.

With VLLM_INKLING_DBO_KEEP_PCIE=1:
  1. warmup keeps the backend (sets it up as without DBO);
  2. CudaCommunicator.all_reduce skips it while a DBO microbatch context is active (dbo_enabled()), so the comm-stream
     all-reduces of a split step go to the other backends (NCCL), and only unsplit steps on the main stream use it.
Unset: byte-for-byte the old behaviour after one env read at import.
  python3 patch_dbo_keep_pcie.py VLLM_PKG_DIR"""
import hashlib, sys
from pathlib import Path

V = Path(sys.argv[1])
FI = V / "distributed/device_communicators/flashinfer_pcie_ipc_all_reduce.py"
CC = V / "distributed/device_communicators/cuda_communicator.py"
PIN = {FI: "8b67b0fc356a565095f56b475cc89c513e3a5eff051ab1c52e5beb0c1a79e9f2",
       CC: "f6e3f9c0fa2c4d63179feb8f6e5a606fd77306d7080dbe986cc23f8daffb46a2"}
MARK = "overlay r29 DBO keep PCIe"

EDITS = {
    FI: [(
        "    if worker.vllm_config.parallel_config.use_ubatching:\n"
        "        logger.warning_once(\n",
        "    if worker.vllm_config.parallel_config.use_ubatching and os.environ.get(\n"
        "        \"VLLM_INKLING_DBO_KEEP_PCIE\", \"0\") == \"1\":  # " + MARK + "\n"
        "        logger.info_once(\"FlashInfer PCIe IPC all-reduce kept under DBO for unsplit steps; \"\n"
        "                         \"microbatch all-reduces use the other backends (overlay r29).\")\n"
        "    elif worker.vllm_config.parallel_config.use_ubatching:\n"
        "        logger.warning_once(\n",
    )],
    CC: [(
        "        fi_pcie_ipc_ar_comm = self.fi_pcie_ipc_ar_comm\n"
        "        if fi_pcie_ipc_ar_comm is not None and fi_pcie_ipc_ar_comm.should_use(input_):\n",
        "        fi_pcie_ipc_ar_comm = self.fi_pcie_ipc_ar_comm\n"
        "        if (\n"
        "            fi_pcie_ipc_ar_comm is not None\n"
        "            and fi_pcie_ipc_ar_comm.should_use(input_)\n"
        "            and not (_DBO_KEEP_PCIE and _dbo_enabled())  # " + MARK + "\n"
        "        ):\n",
    )],
}
HEAD = {
    FI: ("", "import os  # " + MARK + "\n"),
    CC: ("", "import os as _os_r29  # " + MARK + "\n"
             "_DBO_KEEP_PCIE = _os_r29.environ.get(\"VLLM_INKLING_DBO_KEEP_PCIE\", \"0\") == \"1\"\n\n\n"
             "def _dbo_enabled() -> bool:\n"
             "    from vllm.v1.worker.ubatching import dbo_enabled\n"
             "    return dbo_enabled()\n\n\n"),
}

for f, edits in EDITS.items():
    s = f.read_text()
    if MARK in s:
        print(f"{f.name}: already patched"); continue
    h = hashlib.sha256(s.encode()).hexdigest()
    if h != PIN[f]:
        sys.exit(f"{f}: sha256 {h} != pinned {PIN[f]}")
    for old, new in edits:
        if s.count(old) != 1:
            sys.exit(f"{f.name}: anchor found {s.count(old)} times")
        s = s.replace(old, new)
    # module-level additions after the last top-level import block (before the first top-level def/class/assignment
    # that follows `from __future__`/imports): insert right after the module docstring/imports by finding the first
    # line starting with "logger = " which both files define once.
    anchor = "logger = init_logger(__name__)\n"
    if s.count(anchor) != 1:
        sys.exit(f"{f.name}: logger anchor found {s.count(anchor)} times")
    s = s.replace(anchor, anchor + "\n" + HEAD[f][1])
    f.write_text(s)
    print(f"{f.name}: patched")
