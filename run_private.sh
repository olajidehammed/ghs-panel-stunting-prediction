#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python preflight.py
python phase15/phase15.py
python phase16/make_reference.py
python phase16/rebuild.py
python phase16/models.py
python phase16/fixed_C_sensitivity.py
python phase16/freeze_and_validate.py
python audit/independent_audit.py phase16 audit/private_outputs
