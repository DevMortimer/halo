#!/usr/bin/env bash
# Build the package directory the Hugging Face Jobs scripts read from the bucket mount. Run from the repo root:
#   bash warden_v2_halo/hf_jobs/make_pkg.sh [OUT]
# then: hf buckets sync OUT hf://buckets/<user>/<bucket>/ft_mistral_direct/pkg
set -euo pipefail
OUT="${1:-build/ft_mistral_pkg}"
BASE=db5cca3f2f529557a50dc9c76d116469dfbbdb32
mkdir -p "$OUT"
git archive "$BASE" -o "$OUT/halo-db5cca3f.tar.gz"
rm -rf "$OUT/warden_v2_halo"
git archive HEAD warden_v2_halo | tar -x -C "$OUT"
cp warden_v2_halo/hf_jobs/halo_warden_swe_env.patch "$OUT/warden_v2_halo/"
