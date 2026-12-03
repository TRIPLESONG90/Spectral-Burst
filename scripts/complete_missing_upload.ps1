# Run from the root of a clone of TRIPLESONG90/Spectral-Burst.
# Example: .\scripts\complete_missing_upload.ps1 -ArchivePath 'C:\Users\me\Downloads\spectral_burst_research_complete_20261203.zip'
param([Parameter(Mandatory=$true)][string]$ArchivePath)
$ErrorActionPreference = 'Stop'
if (-not (Test-Path -LiteralPath '.git')) { throw 'Run inside a git clone of Spectral-Burst.' }
$archive = (Resolve-Path -LiteralPath $ArchivePath).Path
$temp = Join-Path ([System.IO.Path]::GetTempPath()) ('spectral-burst-upload-' + [guid]::NewGuid().ToString('N'))
$files = @(
    @('experiments/vanilla_spectral_scaleup_20261203/runs_large/spectral_text_c512_d256_seed42.pt', '1900ef9c96a7fb14be27509d458fb8472c5efb43e6c6dbb25c4bd179da01a2c1'),
    @('experiments/vanilla_spectral_scaleup_20261203/runs_large/transformer_text_c512_d256_seed42.pt', '7ad29dfe2dc11fb571d2f9bf75488d1c767fd04133087b580dd023588f4eb7cf'),
    @('releases/spectral_token_readout_lab_20261203.zip', '5c4e4b0d3c6ccfed89843be41a01b30591c158c64f725f9f3f1f75257a8b6103'),
    @('releases/vanilla_spectral_scaleup_20261203.zip', 'bdeb369ccb498055695e3d3c899170fe06b530e8aed823299c5e4a1fa19a1273')
)
try {
    Expand-Archive -LiteralPath $archive -DestinationPath $temp -Force
    $source = Join-Path $temp 'spectral_burst_github_ready'
    if (-not (Test-Path $source)) { throw 'Expected spectral_burst_github_ready folder not found in the archive.' }
    foreach ($entry in $files) {
        $rel = $entry[0]
        $expected = $entry[1]
        $sourceFile = Join-Path $source ($rel.Replace('/', [IO.Path]::DirectorySeparatorChar))
        $targetFile = Join-Path (Get-Location).Path ($rel.Replace('/', [IO.Path]::DirectorySeparatorChar))
        if (-not (Test-Path -LiteralPath $sourceFile)) { throw "Missing from archive: $rel" }
        $actual = (Get-FileHash -LiteralPath $sourceFile -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actual -ne $expected) { throw "SHA-256 mismatch: $rel" }
        New-Item -ItemType Directory -Path (Split-Path -Parent $targetFile) -Force | Out-Null
        Copy-Item -LiteralPath $sourceFile -Destination $targetFile -Force
        git add -- $rel
    }
    git commit -m 'archive: restore remaining four large model artifacts'
    if ($LASTEXITCODE -ne 0) { throw 'git commit failed (or there were no new changes).' }
    git push origin main
    if ($LASTEXITCODE -ne 0) { throw 'git push failed.' }
    Write-Host 'Complete: all four large binary files pushed.'
} finally {
    if (Test-Path $temp) { Remove-Item -LiteralPath $temp -Recurse -Force }
}
