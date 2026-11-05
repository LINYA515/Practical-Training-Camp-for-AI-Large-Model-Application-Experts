#!/usr/bin/env bash
# Run inside the explicitly authorized Ubuntu 24.04 ECS after uploading solution/.
set -euo pipefail
umask 077
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ ! -f /etc/os-release ]]; then
  echo 'Ubuntu 24.04 is required.' >&2
  exit 2
fi
source /etc/os-release
if [[ "${ID}" != ubuntu || "${VERSION_ID}" != 24.04 ]]; then
  echo 'This bootstrap supports only Ubuntu 24.04.' >&2
  exit 2
fi
sudo apt-get update
sudo env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends python3-venv python3-pip poppler-utils ca-certificates
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
mkdir -p .runtime outputs cache
chmod 700 .runtime outputs cache
echo 'Dependencies ready. Load DASHSCOPE_API_KEY in this shell without echoing it, then follow README commands.'
echo 'ECS auto-release remains active. Copy results back and verify SHA256 before release.'
