# 资源登记册

> 状态口径:**实测存在 / 实测缺失** = 2026-12-07 在这台机器上直接验证过;**未核实** = 需要到有仓库/有凭据的机器上验证,本机无法判定。
> 本文件**不含任何真实主机名、端口、实例 ID、密码或令牌**——一律用 `<host>`、`<port>`、`<instance-id>`、`<token>` 占位。

## 一、代码仓库(GitHub)

| 资源 | 位置 / 标识 | 访问方式 | 本机实测状态 | 校验命令 |
|---|---|---|---|---|
| 仓库 | `Naixuuuu/cellseg-instance-identity` | HTTPS + `Naixuuuu` 账号 | **实测存在,已 PUBLIC**(2026-12-07 由 PRIVATE 变更) | `gh repo view Naixuuuu/cellseg-instance-identity --json visibility` |
| 默认分支 / 提交 | `main` / `20f3139`(含路径脱敏与 `THIRD_PARTY_NOTICES.md`) | — | **实测存在** | `git -C ..\cellseg-instance-identity log -1 --oneline` |
| 规模 | 397 文件 | — | **实测存在** | `git -C ..\cellseg-instance-identity ls-files \| Measure-Object` |
| 账号 / 登录态 | `Naixuuuu`,gh 凭据存 **keyring**(scope:`gist` `read:org` `repo`) | `gh auth login`(设备码流程) | **实测存在** | `gh auth status` |
| 本机克隆 | `..\cellseg-instance-identity` | — | **实测存在** | `Test-Path ..\cellseg-instance-identity\.git` |
| `git` | 2.56.1 | — | **实测存在** | `git --version` |
| `gh` | 2.106.1 | — | **实测存在** | `gh --version` |
| `winget` | 工具链 | 可装 git / gh | **实测存在** | `Get-Command winget` |

## 二、算力平台(智算云扉)

| 资源 | 位置 / 标识 | 访问方式 | 本机实测状态 | 校验命令 |
|---|---|---|---|---|
| 控制台 | `https://waas.aigate.cc` | 网页登录(账号独立于 GitHub) | **未核实** | 浏览器打开,看实例数 |
| API 基址 | `https://waas.aigate.cc/api/openapi` | `Authorization: Bearer <token>` | **未核实** | 见下方片段 |
| 当前实例 | 0 台(用户报告,已全部释放) | — | **未核实** | `POST /instance/page` → `total` |
| API Token | `%USERPROFILE%\.aigate\token`(32 字节) | 文件读取 | **实测缺失** | `Test-Path "$env:USERPROFILE\.aigate\token"` |
| SSH 私钥 | `%USERPROFILE%\.ssh\aigate_ed25519`(399 字节) | `ssh -i` | **实测缺失** | `Test-Path "$env:USERPROFILE\.ssh\aigate_ed25519"` |
| 机器清单(真实) | `cellseg-plan/cloud/机器清单.local.md` | 本地文件,`.gitignore` 的 `*.local.md` 忽略 | **实测缺失** | `Get-ChildItem -Recurse -Filter 机器清单.local.md` |
| 机器清单(脱敏) | `cellseg-plan/cloud/机器清单.md` | 已入库 | **未核实** | `git -C <clone> grep -n "<host>" -- cellseg-plan/cloud/` |

实例列表查询片段(需要 token 在场):

```powershell
$token = (Get-Content (Join-Path $env:USERPROFILE '.aigate\token') -Raw).Trim()
$h = @{ Authorization = "Bearer $token" }
$r = Invoke-RestMethod -Uri 'https://waas.aigate.cc/api/openapi/instance/page' -Method Post `
      -Headers $h -ContentType 'application/json' -Body '{"current":1,"size":50}'
"total: $($r.data.total)"
$r.data.records | ForEach-Object { "{0} | {1} | {2}" -f $_.instanceId, $_.skuName, $_.startTime }
```

**已知故障**(2026-11 实测):`/instance/start` 报"区域不存在";`/instance/release` 返回 500。开关机只能走网页控制台。

## 三、数据与产物

| 资源 | 位置 / 标识 | 是否入库 | 本机实测状态 | 校验命令 |
|---|---|---|---|---|
| CellBinDB 原始数据 | GigaScience 2025, `doi:10.1093/gigascience/giaf069`;评测仓库 `github.com/STOmics/cs-benchmark`,固定 commit `4f7e50f` | ❌ 数据许可 | **未核实**(本机快照内只有实例掩膜) | `Get-ChildItem -Recurse -Filter *.tif` |
| 实例掩膜(1,044 张) | 快照 `.../audit/instances/` | ❌ | **实测存在**(10.7 MB,1,044 个文件) | `(Get-ChildItem <snapshot>\audit\instances).Count` |
| 审计产物 | `audit/*.csv`、`audit/*.json` | ✅ | **实测存在**(快照内) | `Get-ChildItem <snapshot>\audit -Filter *.json` |
| 模型权重 | `*.pth` | ❌ | **实测缺失** | `Get-ChildItem -Recurse -Include *.pth,*.pt` |
| 上游补充材料 | 78 MB | ❌ | **实测缺失** | — |
| 文档 | `README.md`、`docs/RESULTS.md`、`docs/REPRODUCE.md`、`LICENSE` | ✅ | **未核实** | `git -C <clone> ls-files docs README.md LICENSE` |
| 论文草稿 v1 | `paper/main.tex` + 中英文 PDF | ✅ | **未核实** | 见下方"陷阱" |

> **陷阱**:`paper/main.tex` 与两份 PDF 是**草稿 v1**,方法实验数字产生于"推理归一化修复"之前,**已被 `docs/RESULTS.md` 取代**。文档里任何"当前数字"一律以 RESULTS 为准。

## 四、许可与合规

| 资源 | 位置 | 许可 | 本机实测状态 | 校验命令 |
|---|---|---|---|---|
| 仓库根许可 | `LICENSE` | MIT(不含数据与上游代码) | **未核实** | `git -C <clone> show HEAD:LICENSE` |
| SAM2-UNet 上游 | `cellseg-plan/vendor/` | Apache-2.0(保留 LICENSE) | **未核实** | `Get-ChildItem <clone>\cellseg-plan\vendor -Recurse -Filter LICENSE` |
| **受限评测代码** | `cellseg-plan/audit/upstream/src__eval__metrics.py`、`…cell_eval_multi.py`、`…utils.py` | **Van Valen Lab modified Apache-2.0,"non-commercial academic purposes only"** | **实测存在**(本机快照) | `Select-String -Path .\**\*.py -Pattern 'non-commercial academic purposes' -List` |

⚠️ 这三个文件**不能**被根目录 MIT 覆盖。转 public 前必须二选一:删除(只留 commit 号 + 抓取脚本),或保留私有并新增 `THIRD_PARTY_NOTICES.md` 写明限制。详见 `CHECKLIST.md` B 节。

## 五、未完成事项

| 事项 | 现状 | 阻塞点 |
|---|---|---|
| A2FT vs B0FT 8 种子配对检验 | n=6:+0.0074,t=2.44,p≈0.058(**未过线**) | 机器全部释放,需重新开机;流程见 `RUNBOOK.md` §4 |
| 结果回写 | 补完 8 种子后要写进 `docs/RESULTS.md` 并 push | 依赖上一条 |
| 凭据轮换 | 建议做,未做 | 见 `CHECKLIST.md` B 节 |
