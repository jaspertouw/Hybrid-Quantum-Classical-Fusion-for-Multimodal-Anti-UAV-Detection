#!/bin/bash
set -euo pipefail
exec bash "${THESIS_SOURCE_ROOT:?Set the isolated source snapshot root}/scripts/successor/submit_fusion_array.sh" ablations
