#!/usr/bin/env bash
# Build the directory modal_ft_14of14.py uploads as /mnt/stage. Run from the repo root of an ft-* branch:
#   bash warden_v2_halo/modal_ft/make_stage.sh
set -euo pipefail
STAGE="${1:-warden_v2_halo/modal_ft/stage}"
BASE=db5cca3f2f529557a50dc9c76d116469dfbbdb32
mkdir -p "$STAGE"
git archive "$BASE" -o "$STAGE/halo-db5cca3f.tar.gz"
rm -rf "$STAGE/warden_v2_halo" "$STAGE/jinja-templates"
mkdir -p "$STAGE/warden_v2_halo"
git archive HEAD warden_v2_halo jinja-templates | tar -x -C "$STAGE"
cp warden_v2_halo/modal_ft/halo_warden_swe_env.patch "$STAGE/warden_v2_halo/"
