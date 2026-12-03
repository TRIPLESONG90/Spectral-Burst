# Run from project root after creating an EMPTY PRIVATE GitHub repository.
# Usage: .\push_to_github.ps1 -RepositoryUrl 'https://github.com/OWNER/spectral-burst-research.git'
param([Parameter(Mandatory=$true)][string]$RepositoryUrl)
if (-not (Test-Path .git)) {
  git init -b main
  git add .
  git commit -m "Import Spectral Burst research archive (2026-12-03)"
}
git remote remove origin 2>$null
git remote add origin $RepositoryUrl
git push -u origin main
