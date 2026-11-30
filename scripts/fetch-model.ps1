# Download a GGUF model into models\.
#
# Default: Qwen3-0.6B Q4_K_M (~400 MB) - small enough to iterate fast on CPU,
# and it is Q4_K so you can exercise the quantized kernels.
#
# Sources (speed measured from this machine):
#   modelscope.cn   ~8-10 MB/s   <- default
#   hf-mirror.com   ~20 KB/s     (throttled as of 2026-11)
#   huggingface.co  blocked
#
# Examples:
#   .\scripts\fetch-model.ps1
#   .\scripts\fetch-model.ps1 -File Qwen3-0.6B-Q8_0.gguf
#   .\scripts\fetch-model.ps1 -BaseUrl https://hf-mirror.com -Revision main

param(
    [string]$Repo     = "unsloth/Qwen3-0.6B-GGUF",
    [string]$File     = "Qwen3-0.6B-Q4_K_M.gguf",
    [string]$BaseUrl  = "https://modelscope.cn/models",
    [string]$Revision = "master",
    [string]$OutDir   = (Join-Path $PSScriptRoot "..\models")
)

$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$url = "$BaseUrl/$Repo/resolve/$Revision/$File"
$out = Join-Path $OutDir $File

if (Test-Path $out) {
    $mb = [math]::Round((Get-Item $out).Length / 1MB, 1)
    Write-Host "[skip] already exists: $out ($mb MB)"
    return
}

Write-Host "[get ] $url"
Write-Host "[to  ] $out"

# -sS: no progress meter (PowerShell turns stderr into errors), still show errors.
# Native stderr is kept out of the error stream on purpose.
$prev = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& curl.exe -sS -L --fail --retry 3 --retry-delay 2 -C - -o $out $url
$code = $LASTEXITCODE
$ErrorActionPreference = $prev
if ($code -ne 0) {
    throw "download failed (exit $code). try another source with -BaseUrl"
}

$mb = [math]::Round((Get-Item $out).Length / 1MB, 1)
Write-Host "[done] $mb MB"

# Verify the magic bytes: must be the ASCII "GGUF".
$fs = [System.IO.File]::OpenRead($out)
try {
    $head = New-Object byte[] 4
    $null = $fs.Read($head, 0, 4)
} finally {
    $fs.Dispose()
}
$magic = -join ($head | ForEach-Object { [char]$_ })
if ($magic -ne "GGUF") {
    throw "bad magic '$magic' (expected 'GGUF') - probably an error page. delete and retry."
}
Write-Host "[ok  ] magic bytes are GGUF"
