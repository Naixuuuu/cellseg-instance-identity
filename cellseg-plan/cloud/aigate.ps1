# 智算云扉 (aigate) OpenAPI 小工具 —— 只做实例生命周期与 SKU 查询
#
# Token 来源(按顺序):
#   1) $env:AIGATE_TOKEN
#   2) <USERPROFILE>\.aigate\token   (单行纯文本, 不进仓库)
#
# 用法示例:
#   . .\aigate.ps1
#   Get-Sku -Area 华东二区
#   Get-Instances
#   Start-Instance -Sku 4090D-24GB -Area 华东二区 -ImageId 1234567890123456789 -ImageType 2 -Name cellseg
#   Get-InstanceStatus -Id <instanceId>
#   Release-Instance -Id <instanceId>
#
# 说明: 创建实例即开始计费, 本脚本不做任何自动创建。

$script:Base = 'https://waas.aigate.cc/api/openapi'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

function Get-AigateToken {
    if ($env:AIGATE_TOKEN) { return $env:AIGATE_TOKEN.Trim() }
    $p = Join-Path $env:USERPROFILE '.aigate\token'
    if (Test-Path $p) { return (Get-Content $p -Raw).Trim() }
    throw 'AIGATE_TOKEN is not set and <USERPROFILE>\.aigate\token is missing'
}

function Invoke-Aigate {
    param(
        [Parameter(Mandatory)][string]$Path,
        [ValidateSet('Get', 'Post')][string]$Method = 'Get',
        $Body = $null
    )
    $h = @{ Authorization = "Bearer $(Get-AigateToken)" }
    $params = @{
        Uri         = "$script:Base$Path"
        Headers     = $h
        Method      = $Method
        TimeoutSec  = 60
        ErrorAction = 'Stop'
    }
    if ($null -ne $Body) {
        $params.ContentType = 'application/json; charset=utf-8'
        $params.Body = ($Body | ConvertTo-Json -Compress -Depth 6)
    }
    $r = Invoke-RestMethod @params
    if ($r.code -ne 0) { throw "API error: code=$($r.code) msg=$($r.msg) errCode=$($r.errCode)" }
    return $r
}

function Get-Sku {
    param([string]$Area = '华东二区')
    $q = [System.Uri]::EscapeDataString($Area)
    (Invoke-Aigate -Path "/instance/skuList?areaName=$q").data |
        Select-Object areaName, skuName, price, gpuModel, cpuCore, memorySize, sysDiskSize, maxGpuCount
}

function Get-Instances {
    param([int]$Current = 1, [int]$Size = 50)
    (Invoke-Aigate -Path '/instance/page' -Method Post -Body @{ current = $Current; size = $Size }).data
}

function Get-InstanceStatus {
    param([Parameter(Mandatory)][string]$Id)
    Invoke-Aigate -Path "/instance/status?instanceId=$Id"
}

function Start-Instance {
    param(
        [Parameter(Mandatory)][string]$Sku,
        [Parameter(Mandatory)][string]$ImageId,
        [string]$Area = '华东二区',
        [ValidateSet('2', '3')][string]$ImageType = '2',
        [int]$Count = 1,
        [string]$Name = 'cellseg'
    )
    $body = @{
        skuName      = $Sku
        areaName     = $Area
        count        = $Count
        imageId      = [int64]$ImageId
        imageType    = $ImageType
        instanceName = $Name
    }
    Write-Host "!! 即将创建实例并开始计费: $Sku / $Area / imageId=$ImageId" -ForegroundColor Yellow
    Invoke-Aigate -Path '/instance/start' -Method Post -Body $body
}

function Restart-Instance {
    param([Parameter(Mandatory)][string]$Id)
    Invoke-Aigate -Path '/instance/restart' -Method Post -Body @{ instanceId = $Id }
}

function Release-Instance {
    param([Parameter(Mandatory)][string]$Id)
    Write-Host "!! 释放会删除系统盘, 数据必须先备份到 /home/waas 或云存储" -ForegroundColor Yellow
    Invoke-Aigate -Path '/instance/release' -Method Post -Body @{ instanceId = $Id }
}
