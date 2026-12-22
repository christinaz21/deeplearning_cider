#!/usr/bin/env bash
# Export an RGBD-trained S1→S2 LoRA on val/test using aligned depth arrays.
set -euo pipefail

RGBD=1 bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/export_lora_s1s2_val_test_sliding.sh"
