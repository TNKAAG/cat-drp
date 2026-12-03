#!/usr/bin/env bash
# Run every literature baseline in both transfer directions, CSA splits and cell-blind folds.
# Usage: bash scripts/run_baselines.sh [extra --set overrides]
set -euo pipefail
for SRC in GDSCv2 CTRPv2; do
  if [ "$SRC" = GDSCv2 ]; then TGT="[CTRPv2,GDSCv1,CCLE,gCSI]"; else TGT="[GDSCv2,GDSCv1,CCLE,gCSI]"; fi
  python -m catdrp.experiments.run --config configs/csa_within_cross.yaml \
    --set experiment.source=$SRC experiment.targets=$TGT experiment.name=${SRC}_csa "$@"
  python -m catdrp.experiments.run --config configs/cell_blind.yaml \
    --set experiment.source=$SRC experiment.targets=$TGT experiment.name=${SRC}_cell_blind "$@"
done
