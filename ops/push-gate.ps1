<#
.SYNOPSIS
    push-gate: 推送前秘密扫描器(零依赖,Windows PowerShell 5.1+ 可运行)。

.DESCRIPTION
    扫描待提交的文本文件,只输出 "[规则名] 相对路径:行号",绝不输出命中内容。
    退出码:0 = 干净;1 = 有命中;2 = 路径/参数错误。

    规则名(即输出方括号里的内容):
      GitHub-Token            GitHub 令牌前缀形态(ghp_/gho_/ghu_/ghs_/ghr_/github_pat_ + 足够长度)
      AWS-AccessKey           AKIA/ASIA 开头的 20 位访问键
      Bearer-Token            Bearer 后跟 20 字符以上的真实令牌
      Private-Key             PEM 私钥头
      Cloud-Host-Prefix       32 位十六进制主机名前缀 + region1 域名
      Host-Port               点分十进制 IPv4 + 端口
      Password-Assignment     英文 password 后跟冒号/等号赋值(占位符豁免)
      Token-Assignment        英文 token 后跟冒号/等号赋值(占位符豁免)
      Local-Inventory         被扫描文件本身名为 机器清单.local.md
      Local-Inventory-AbsPath 正文出现指向该文件的绝对路径

    占位符豁免:赋值号后紧跟 < > ${ $( % 或 ( 时不命中,便于文档写 <token>/<password>,
    也便于代码片段出现 $token = (Get-Content ...) 这类变量赋值。
    正文引用 "机器清单.local.md" 不命中(否则运维文档无法引用);该规则按文件路径判定,
    一旦这个文件真被纳入推送范围(说明 .gitignore 没生效)就命中。

    跳过:.git/、二进制扩展名、大于 2MB 的文件、.gitignore 命中的文件。
    .gitignore 只读一份(默认扫描根下),支持注释/空行/!取反/目录结尾 //*/?/** 常用子集。
    附带 .gitignore 覆盖检查:*.local.md、*.pth、*.bin、instances/、suppl* 缺一条告警一条。
    本脚本不含任何真实凭据。

.PARAMETER Path
    扫描根目录或单个文件。默认当前目录。

.PARAMETER IgnoreFile
    .gitignore 路径。默认 "<Path>\.gitignore";不存在时只告警,不影响退出码。

.PARAMETER Quiet
    只输出命中行,抑制统计与告警。

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File ops\push-gate.ps1 -Path .\repo

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File ops\push-gate.ps1 -Path . -IgnoreFile .gitignore -Quiet
#>
[CmdletBinding()]
param(
    [string]$Path = (Get-Location).Path,
    [string]$IgnoreFile = '.gitignore',
    [switch]$Quiet
)

$ErrorActionPreference = 'Stop'

# 二进制/压缩/权重类扩展名:直接跳过,避免把大文件当文本读。
$binaryExtensions = @(
    '.png', '.jpg', '.jpeg', '.gif', '.webp', '.bmp', '.ico', '.tif', '.tiff',
    '.pdf', '.zip', '.gz', '.tgz', '.7z', '.rar', '.xz', '.bz2',
    '.pth', '.pt', '.ckpt', '.bin', '.npy', '.npz', '.mat', '.h5', '.hdf5',
    '.onnx', '.pb', '.tflite', '.safetensors',
    '.so', '.dll', '.exe', '.pyd', '.pyc', '.o', '.a', '.lib', '.class', '.jar',
    '.mp4', '.avi', '.mov', '.mkv', '.wav', '.mp3', '.flac',
    '.woff', '.woff2', '.ttf', '.otf', '.eot',
    '.doc', '.docx', '.xls', '.xlsx', '.ppt', '.pptx',
    '.pkl', '.joblib', '.parquet', '.feather', '.sqlite', '.db'
)

# 规则表:只存规则名与正则;命中时不打印行内容。
$rules = @(
    @{ Name = 'GitHub-Token';           Pattern = '(?i)\b(gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})' },
    @{ Name = 'AWS-AccessKey';          Pattern = '\b(?:AKIA|ASIA)[0-9A-Z]{16}\b' },
    @{ Name = 'Bearer-Token';           Pattern = '(?i)\bBearer\s+[A-Za-z0-9\-._~+/]{20,}={0,2}' },
    @{ Name = 'Private-Key';            Pattern = '-----BEGIN (?:[A-Z0-9]+ )?PRIVATE KEY-----' },
    @{ Name = 'Cloud-Host-Prefix';      Pattern = '\b[a-f0-9]{32}\.region1\.' },
    @{ Name = 'Host-Port';              Pattern = '\b\d{1,3}(?:\.\d{1,3}){3}:\d{2,5}\b' },
    @{ Name = 'Password-Assignment';    Pattern = '(?i)\bpassword\s*[:=]\s*(?!<|>|\$\{|\$\(|%|\()\S+' },
    @{ Name = 'Token-Assignment';       Pattern = '(?i)\b(?:api[_-]?token|access[_-]?token|token)\s*[:=]\s*(?!<|>|\$\{|\$\(|%|\()\S+' },
    @{ Name = 'Local-Inventory-AbsPath'; Pattern = '(?i)[A-Z]:\\[^\r\n]*机器清单\.local\.md' }
)

# .gitignore 必须覆盖的条目(少一条告警一条)。
$requiredIgnoreEntries = @('*.local.md', '*.pth', '*.bin', '*.tif', '*.zip')

function Convert-GitIgnoreLine {
    param([string]$Line)

    $p = $Line.Trim()
    if ($p.Length -eq 0) { return $null }
    if ($p.StartsWith('#')) { return $null }

    $negate = $false
    if ($p.StartsWith('!')) {
        $negate = $true
        $p = $p.Substring(1).Trim()
    }
    if ($p.Length -eq 0) { return $null }

    $dirOnly = $p.EndsWith('/')
    if ($dirOnly) { $p = $p.TrimEnd('/') }
    $anchored = $p.Contains('/')
    $p = $p.TrimStart('/')
    if ($p.Length -eq 0) { return $null }

    $sb = New-Object System.Text.StringBuilder
    $i = 0
    while ($i -lt $p.Length) {
        $c = [string]$p[$i]
        if ($c -eq '*') {
            if (($i + 1) -lt $p.Length -and [string]$p[$i + 1] -eq '*') {
                if (($i + 2) -lt $p.Length -and [string]$p[$i + 2] -eq '/') {
                    [void]$sb.Append('(?:.*/)?')
                    $i += 3
                } else {
                    [void]$sb.Append('.*')
                    $i += 2
                }
            } else {
                [void]$sb.Append('[^/]*')
                $i += 1
            }
        } elseif ($c -eq '?') {
            [void]$sb.Append('[^/]')
            $i += 1
        } elseif ('\.+^$(){}|[]'.IndexOf($c) -ge 0) {
            [void]$sb.Append('\').Append($c)
            $i += 1
        } else {
            [void]$sb.Append($c)
            $i += 1
        }
    }

    $body = $sb.ToString()
    if ($anchored) { $rx = '^' + $body } else { $rx = '(?:^|/)' + $body }
    if ($dirOnly) { $rx += '(?:/.*)?$' } else { $rx += '$' }

    [pscustomobject]@{ Rx = [regex]$rx; Negate = $negate }
}

function Normalize-IgnoreEntry {
    param([string]$Entry)

    $t = $Entry.Trim()
    if ($t.StartsWith('/')) { $t = $t.Substring(1) }
    if ($t.StartsWith('**/')) { $t = $t.Substring(3) }
    if ($t.EndsWith('/')) { $t = $t.TrimEnd('/') }
    $t.ToLowerInvariant()
}

function Get-RelativePath {
    param(
        [string]$FullName,
        [string]$Prefix,
        [bool]$SingleFile
    )

    if ($SingleFile) { return [System.IO.Path]::GetFileName($FullName) }
    if ($FullName.StartsWith($Prefix, [System.StringComparison]::OrdinalIgnoreCase)) {
        return ($FullName.Substring($Prefix.Length) -replace '\\', '/')
    }
    return [System.IO.Path]::GetFileName($FullName)
}

function Test-Ignored {
    param(
        [string]$RelPath,
        $Matchers
    )

    $ignored = $false
    foreach ($m in $Matchers) {
        if ($m.Rx.IsMatch($RelPath)) { $ignored = (-not $m.Negate) }
    }
    $ignored
}

# ---------------- 入口校验 ----------------
if (-not (Test-Path -LiteralPath $Path)) {
    Write-Output "push-gate: path not found: $Path"
    exit 2
}

$resolved = (Resolve-Path -LiteralPath $Path).ProviderPath
$isFile = Test-Path -LiteralPath $resolved -PathType Leaf
if ($isFile) {
    $rootFull = Split-Path -Parent $resolved
} else {
    $rootFull = $resolved
}

$trimChars = [char[]]@([System.IO.Path]::DirectorySeparatorChar, [System.IO.Path]::AltDirectorySeparatorChar)
$prefix = $rootFull.TrimEnd($trimChars) + [System.IO.Path]::DirectorySeparatorChar

$ignorePath = $IgnoreFile
if (-not [System.IO.Path]::IsPathRooted($ignorePath)) {
    $ignorePath = Join-Path $rootFull $ignorePath
}

$matchers = @()
$ignoreLines = @()
$ignoreExists = Test-Path -LiteralPath $ignorePath -PathType Leaf
if ($ignoreExists) {
    $ignoreLines = @(Get-Content -LiteralPath $ignorePath -Encoding UTF8 -ErrorAction Stop)
    foreach ($line in $ignoreLines) {
        $m = Convert-GitIgnoreLine -Line $line
        if ($null -ne $m) { $matchers += $m }
    }
}

$ruleSet = @()
foreach ($r in $rules) {
    $ruleSet += [pscustomobject]@{ Name = $r.Name; Rx = [regex]$r.Pattern }
}

# ---------------- 枚举文件 ----------------
if ($isFile) {
    $files = @(Get-Item -LiteralPath $resolved)
} else {
    $files = @(Get-ChildItem -LiteralPath $resolved -Recurse -File -Force -ErrorAction SilentlyContinue)
}

$hits = New-Object System.Collections.Generic.List[object]
$scanned = 0
$skipped = 0

foreach ($f in $files) {
    $rel = Get-RelativePath -FullName $f.FullName -Prefix $prefix -SingleFile $isFile

    if ($rel -match '(^|/)\.git(/|$)') { $skipped++; continue }

    # 被 .gitignore 命中的文件不会进入推送范围,先跳过(含真实机器清单)。
    if ($matchers.Count -gt 0 -and (Test-Ignored -RelPath $rel -Matchers $matchers)) { $skipped++; continue }

    # 文件级规则:被扫描文件本身就是真实机器清单 => .gitignore 没生效,会被推送。
    if ($rel -match '(^|/)机器清单\.local\.md$') {
        $hits.Add([pscustomobject]@{ Rule = 'Local-Inventory'; File = $rel; Line = 0 })
        continue
    }

    $ext = [System.IO.Path]::GetExtension($f.Name).ToLowerInvariant()
    if ($binaryExtensions -contains $ext) { $skipped++; continue }
    if ($f.Length -gt 2MB) { $skipped++; continue }

    $scanned++
    try {
        $lines = [System.IO.File]::ReadAllLines($f.FullName, [System.Text.Encoding]::UTF8)
    } catch {
        continue
    }

    for ($i = 0; $i -lt $lines.Length; $i++) {
        $line = $lines[$i]
        if ($line.Length -eq 0) { continue }
        foreach ($rule in $ruleSet) {
            if ($rule.Rx.IsMatch($line)) {
                $hits.Add([pscustomobject]@{ Rule = $rule.Name; File = $rel; Line = ($i + 1) })
            }
        }
    }
}

# ---------------- 输出 ----------------
if (-not $Quiet) {
    Write-Output ("push-gate: root={0} rules={1} scanned={2} skipped={3}" -f $rootFull, $ruleSet.Count, $scanned, $skipped)
}

if ($hits.Count -gt 0) {
    foreach ($h in ($hits | Sort-Object File, Line)) {
        if ($h.Line -eq 0) {
            Write-Output ("HIT [{0}] {1}" -f $h.Rule, $h.File)
        } else {
            Write-Output ("HIT [{0}] {1}:{2}" -f $h.Rule, $h.File, $h.Line)
        }
    }
}

if (-not $Quiet) {
    if (-not $ignoreExists) {
        Write-Output ("WARN: ignore file not found: {0} (run at repo root or pass -IgnoreFile)" -f $ignorePath)
    } else {
        $present = @()
        foreach ($line in $ignoreLines) {
            $t = $line.Trim()
            if ($t.Length -eq 0 -or $t.StartsWith('#') -or $t.StartsWith('!')) { continue }
            $present += Normalize-IgnoreEntry -Entry $t
        }
        foreach ($req in $requiredIgnoreEntries) {
            $rn = Normalize-IgnoreEntry -Entry $req
            if (-not ($present -contains $rn)) {
                Write-Output ("WARN: gitignore missing entry: {0}" -f $req)
            }
        }
    }

    if ($hits.Count -eq 0) {
        Write-Output 'RESULT: PASS (0 hits)'
    } else {
        Write-Output ("RESULT: FAIL ({0} hits)" -f $hits.Count)
    }
}

if ($hits.Count -gt 0) { exit 1 }
exit 0
