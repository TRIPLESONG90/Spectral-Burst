#!/usr/bin/env bash
set -euo pipefail
: "${1:?Usage: ./push_to_github.sh https://github.com/OWNER/spectral-burst-research.git}"
if ! test -d .git; then
  git init -b main
  git add .
  git commit -m 'Import Spectral Burst research archive (2026-12-03)'
fi
(git remote remove origin 2>/dev/null || true)
git remote add origin "$1"
git push -u origin main
