#!/usr/bin/env bash
# Build a serving image: vLLM's Inkling-2-Mini day-0 image (pinned by digest in docker/Dockerfile) plus the SM120
# overlay in docker/ (see docker/README.md).
#
#   scripts/build-image.sh            # the served DSpark image, inkling2-rtx5090:sm120-r31 (Dockerfile target r31)
#   scripts/build-image.sh r30        # the previous DSpark image, inkling2-rtx5090:sm120-r30 (target r30): the rollback
#   scripts/build-image.sh dflash2    # the opt-in DFlash2 image, inkling2-rtx5090:sm120-r15 (target r15)
#
# IMAGE overrides the tag; scripts/serve.sh picks the same default tag for each DRAFTER.
set -euo pipefail
cd "$(dirname "$0")/.."
case ${1:-dspark} in
  dspark)  target=r31; tag=${IMAGE:-inkling2-rtx5090:sm120-r31} ;;
  r30)     target=r30; tag=${IMAGE:-inkling2-rtx5090:sm120-r30} ;;
  dflash2) target=r15; tag=${IMAGE:-inkling2-rtx5090:sm120-r15} ;;
  *) echo "usage: scripts/build-image.sh [dspark|r30|dflash2]" >&2; exit 2 ;;
esac
docker build -f docker/Dockerfile --target "$target" -t "$tag" .
