# 按 lab/configs/models.json 下载并校验 GGUF 权重。
# 用法：powershell -ExecutionPolicy Bypass -File lab/scripts/fetch_models.ps1
#       powershell -File lab/scripts/fetch_models.ps1 -Only qwen3-0.6b-q4km

param(
    [string]$Config = (Join-Path $PSScriptRoot '..\configs\models.json'),
    [string]$ModelsDir = (Join-Path $PSScriptRoot '..\models'),
    [string[]]$Only = @()
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$cfg = Get-Content -LiteralPath $Config -Raw -Encoding UTF8 | ConvertFrom-Json
New-Item -ItemType Directory -Force -Path $ModelsDir | Out-Null

function Get-Sha256([string]$path) {
    return (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLower()
}

$changed = $false
foreach ($m in $cfg.models) {
    if ($Only.Count -gt 0 -and $Only -notcontains $m.id) { continue }

    $dest = Join-Path $ModelsDir $m.file
    if (Test-Path -LiteralPath $dest) {
        $size = [math]::Round((Get-Item -LiteralPath $dest).Length / 1MB, 1)
        Write-Host ("[skip] {0} 已存在（{1} MB）" -f $m.file, $size)
    }
    else {
        $ok = $false
        foreach ($mirror in $cfg.mirror_priority) {
            $url = "{0}/{1}/resolve/main/{2}" -f $mirror, $m.repo, $m.file
            Write-Host ("[get ] {0}" -f $url)
            try {
                if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
                    & curl.exe -L --fail --retry 3 --retry-delay 2 -o $dest $url
                    if ($LASTEXITCODE -ne 0) { throw "curl 退出码 $LASTEXITCODE" }
                }
                else {
                    Invoke-WebRequest -Uri $url -OutFile $dest -UseBasicParsing
                }
                $ok = $true
                break
            }
            catch {
                Write-Warning ("下载失败：{0}" -f $_.Exception.Message)
                if (Test-Path -LiteralPath $dest) { Remove-Item -LiteralPath $dest -Force }
            }
        }
        if (-not $ok) { Write-Warning ("[fail] {0} 全部镜像失败，跳过" -f $m.file); continue }
    }

    $hash = Get-Sha256 $dest
    if ($m.sha256 -and $m.sha256 -ne $hash) {
        Write-Warning ("[bad ] {0} 校验和不匹配，删除重下" -f $m.file)
        Remove-Item -LiteralPath $dest -Force
        continue
    }
    if (-not $m.sha256) {
        $m.sha256 = $hash
        $changed = $true
        Write-Host ("[hash] 回填 {0} = {1}" -f $m.file, $hash)
    }
    else {
        Write-Host ("[ok  ] {0} 校验通过" -f $m.file)
    }
}

if ($changed) {
    $cfg | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $Config -Encoding UTF8
    Write-Host '已把新计算的 SHA-256 回写到 models.json，记得提交这次改动。'
}
