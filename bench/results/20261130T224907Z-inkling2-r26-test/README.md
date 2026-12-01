# Upstream short-conv test on r14 and r26, 2026-11-30

vllm#70246's `test_short_conv_chunked_matches_full_sequence` (and the other short-conv cases selected with it) on one RTX 5090. On image r14 the two padded-tile cases fail (`pytest-r14.txt`: 2 failed, 4 passed): the served kernel read zeros instead of the conv cache in a prefill tile that ends in padding. On image r26 all six pass (`pytest-r26.txt`).
