# ops · 仓库与算力资源管理包

这套包解决的问题:**这个项目同时挂在两个平台上**——代码在 GitHub 私有仓库,实验在智算云扉租的 GPU 上,而真实凭据只在本机、不入库。任何一次"忘了在哪、忘了同步、差点把密钥推上去"都会出事。

## 文件

| 文件 | 作用 | 何时用 |
|---|---|---|
| `RESOURCES.md` | 资源登记册:每个资源在哪、怎么访问、**本机实测状态**、校验命令 | 换机器 / 接手 / 找东西时 |
| `RUNBOOK.md` | 运行手册:开机 → 训练 → 评测 → 停机;API 故障绕行;补 8 种子流程 | 每次开机器 |
| `push-gate.ps1` | 推送前秘密扫描器(零依赖,只输出规则名与行号) | **每次 push 之前** |
| `CHECKLIST.md` | 三张清单:提交前 / 转 public 前 / 投稿前 | 对应三个节点 |

## 使用顺序(每次开工)

1. 读 `RESOURCES.md`,确认凭据在三处(本机 token、本机私钥、`机器清单.local.md`);
2. 按 `RUNBOOK.md` 开机器,**只开 2 台**;
3. 跑完先把结果写进 `docs/RESULTS.md`,再 push;
4. push 前跑:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File ops\push-gate.ps1 -Path .\cellseg-plan
```

退出码 0 才允许 push;非 0 按 `CHECKLIST.md` 处理。

## 本机能力(2026-12-07 22:00 更新)

| 能力 | 状态 |
|---|---|
| `git` | ✅ 2.56.1(`C:\Program Files\Git\cmd\git.exe`) |
| `gh` CLI | ✅ 2.106.1,已登录 `Naixuuuu`,凭据在 **keyring**(token 未落盘明文) |
| 仓库克隆 | ✅ `..\cellseg-instance-identity`(分支 `main`) |
| 仓库可见性 | ✅ 已于 2026-12-07 由 PRIVATE 改为 **PUBLIC** |
| `%USERPROFILE%\.aigate\token` | ❌ 不存在 |
| `%USERPROFILE%\.ssh\aigate_ed25519` | ❌ 不存在 |
| `机器清单.local.md` | ❌ 不存在 |

结论:**仓库侧已可完整管理**(clone / commit / push / 改可见性);**算力侧仍不可达**——aigate 的 token 与私钥不在这台机器上,开机器、跑训练仍要回到有凭据的机器。

推送流程:

```powershell
cd ..\cellseg-instance-identity
powershell -NoProfile -ExecutionPolicy Bypass -File ..\ops\push-gate.ps1 -Path .
git add -A; git commit -m "..."; git push
```

## 自检结果(2026-12-07,Windows PowerShell 5.1)

**夹具 A** —— 一行占位符 + 一段代码片段 + 两个真秘密:

```
ok.txt    : hello; token = <token>; password = <password>; $token = (Get-Content 'x')
bad1.txt  : api_token = <ghp_ 前缀的 30+ 位串>
bad2.txt  : password: <虚构口令>

push-gate: root=...\pgtest rules=9 scanned=4 skipped=0
HIT [Token-Assignment] bad1.txt:1
HIT [GitHub-Token] bad1.txt:1
HIT [Password-Assignment] bad2.txt:1
RESULT: FAIL (3 hits)            → exit 1   ✅ 三个真秘密全中,占位符与代码片段不误报
```

> 夹具里的假秘密**已在本文件里脱敏**(写成 `<30 位随机串>`),否则扫描器会把这份 README 自己判红——这正是它该做的事。

**夹具 B** —— 清空 `bad*.txt` 后:

```
RESULT: PASS (0 hits)            → exit 0   ✅
```

**夹具 C** —— `.gitignore` 只写 `*.pth`:

```
WARN: gitignore missing entry: *.local.md
WARN: gitignore missing entry: *.bin
WARN: gitignore missing entry: instances/
WARN: gitignore missing entry: suppl*
RESULT: PASS (0 hits)            → exit 0   ✅ 缺条目会告警,但不改变退出码
```

**自扫** —— 用 `ops/` 自己当扫描根:

```
push-gate: root=...\ops rules=9 scanned=5 skipped=0
WARN: ignore file not found: ...\ops\.gitignore
RESULT: PASS (0 hits)            → exit 0   ✅ 文档里的占位符不会把自己判红
```

验证要点:
- 命中时**只输出规则名 + 文件 + 行号**,不输出内容,可以贴进聊天/工单;
- `<token>`、`<password>`、`$(...)`、`(Get-Content ...)` 这类占位/代码**不误报**;
- 被 `.gitignore` 命中的文件先跳过——所以真实 `机器清单.local.md` 只要 ignore 生效就不会被误报;一旦它出现在扫描结果里,说明 **ignore 失效**,这才是要修的问题;
- ⚠️ 脚本含中文,**必须保存为 UTF-8 with BOM**。PowerShell 5.1 会把无 BOM 的 UTF-8 当 ANSI 解码,中文字节里可能出现反引号,导致 `Unexpected token ')'` 之类的解析错误。用编辑器改完脚本后,检查一下首三字节是不是 `EF BB BF`。

## 已知的两个坑(必须知道)

1. **`paper/main.tex` 与两份 PDF 是草稿 v1**,其方法实验数字产生于"推理归一化修复"之前,**已被 `cellseg-plan/docs/RESULTS.md` 取代**。任何表格都不得混用两套数字。
2. **许可**:`cellseg-plan/audit/upstream/src__eval__{metrics,cell_eval_multi,utils}.py` 三个文件带 Van Valen Lab 的 modified Apache-2.0,明文限制**仅限非商业学术用途**。仓库根 `LICENSE` 是 MIT,覆盖不了它们。转 public 前必须处理——见 `CHECKLIST.md` B 节。
