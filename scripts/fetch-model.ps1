# 下载一个 GGUF 模型到 models\ 目录。
#
# 默认下 Qwen3-0.6B 的 Q4_K_M(约 400 MB),够跑通全流程,CPU 上也快。
# 国内直连 huggingface.co 通常很慢,默认走 hf-mirror.com。

param(
    [string]$Repo   = "unsloth/Qwen3-0.6B-GGUF",
    [string]$File   = "Qwen3-0.6B-Q4_K_M.gguf",
    [string]$Mirror = "https://hf-mirror.com",
    [string]$OutDir = (Join-Path $PSScriptRoot "..\models")
)

$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$url = "$Mirror/$Repo/resolve/main/$File"
$out = Join-Path $OutDir $File

if (Test-Path $out) {
    $mb = [math]::Round((Get-Item $out).Length / 1MB, 1)
    Write-Host "已存在: $out ($mb MB),跳过下载。"
    return
}

Write-Host "下载 $url"
Write-Host "  → $out"

# curl.exe 比 Invoke-WebRequest 快得多,而且原生支持断点续传和进度显示
& curl.exe -L --fail --retry 3 --retry-delay 2 -C - -o $out $url
if ($LASTEXITCODE -ne 0) {
    throw "下载失败(exit $LASTEXITCODE)。可以换镜像试试: -Mirror https://huggingface.co"
}

$mb = [math]::Round((Get-Item $out).Length / 1MB, 1)
Write-Host "完成: $mb MB"

# 校验文件头是不是 GGUF(前 4 字节应该是 47 47 55 46)
$bytes = [System.IO.File]::ReadAllBytes($out)[0..3]
$magic = -join ($bytes | ForEach-Object { [char]$_ })
if ($magic -ne "GGUF") {
    throw "文件头不是 GGUF(读到 '$magic'),可能下到了 404 页面。删掉重下。"
}
Write-Host "文件头校验通过(GGUF)。"
