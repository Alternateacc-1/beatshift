# Set up the environment for this project in the current PowerShell session.
# Dot-source it so the variables stay in your shell:   . .\scripts\env.ps1
#
# The C: drive is nearly full, so every cache and temp folder that pip, uv,
# torch, matplotlib or pre-commit would normally put under the user profile
# is redirected into .cache\ inside the repo instead.

$RepoRoot = Split-Path -Parent $PSScriptRoot
$CacheRoot = Join-Path $RepoRoot ".cache"

$env:UV_CACHE_DIR = Join-Path $CacheRoot "uv"
$env:PIP_CACHE_DIR = Join-Path $CacheRoot "pip"
$env:TORCH_HOME = Join-Path $CacheRoot "torch"
$env:MPLCONFIGDIR = Join-Path $CacheRoot "matplotlib"
$env:PRE_COMMIT_HOME = Join-Path $CacheRoot "pre-commit"
$env:TMP = Join-Path $CacheRoot "tmp"
$env:TEMP = $env:TMP

# Use the Python 3.12 that is already installed; never let uv download one.
$env:UV_PYTHON_DOWNLOADS = "never"

# Needed for deterministic cuBLAS results when torch runs in deterministic mode.
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"

# uv lives inside the repo (.tools\uv), so put it on PATH for this session only.
$UvDir = Join-Path $RepoRoot ".tools\uv"
if (-not ($env:PATH -split ";" -contains $UvDir)) {
    $env:PATH = "$UvDir;$env:PATH"
}

foreach ($dir in @($env:UV_CACHE_DIR, $env:PIP_CACHE_DIR, $env:TORCH_HOME,
                   $env:MPLCONFIGDIR, $env:PRE_COMMIT_HOME, $env:TMP)) {
    if (-not (Test-Path $dir)) {
        New-Item -ItemType Directory -Path $dir | Out-Null
    }
}

Write-Host "Environment set for $RepoRoot (caches in $CacheRoot)"
