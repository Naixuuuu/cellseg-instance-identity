# 运行手册(RUNBOOK)

> 适用:智算云扉 GPU 实例 + GitHub 私有仓库。
> 所有命令用占位符:`<host>`、`<port>`、`<instance-id>`、`<key>`、`<repo>`。

## 0. 四条铁律

1. **数据只落 `/home/waas`**(多机共享挂载)。释放实例会删系统盘,`/root` 下的东西全没。
2. **凭据不入库**。真实清单叫 `机器清单.local.md`,被 `.gitignore` 的 `*.local.md` 忽略;token 与私钥在项目目录之外。
3. **先开 2 台**。上次并行开了 6 台,实际只有 2 台在跑,其余四台纯烧钱。
4. **push 前必过 `push-gate.ps1`**。退出码 0 才算过。

## 1. 开机流程

| 步 | 动作 | 记录什么 |
|---|---|---|
| 1 | 控制台 `https://waas.aigate.cc` → 新建实例(4090-24GB 优先,A10G 兜底) | 实例 ID、SKU、启动时间 |
| 2 | 等状态变运行中,取公网 `host` 与 `port` | 写进 `机器清单.local.md`(本地,不入库) |
| 3 | 连通性自检 | 见下 |

```powershell
$key = "$env:USERPROFILE\.ssh\aigate_ed25519"
ssh -i $key -o BatchMode=yes -o StrictHostKeyChecking=no `
    -o UserKnownHostsFile="$env:USERPROFILE\.ssh\known_hosts_aigate" `
    -o ConnectTimeout=15 -p <port> root@<host> "hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; ls -d /home/waas/cellseg"
```

三项都要有输出:主机名、GPU 型号、代码目录。**代码目录不在就是新机器,数据要重新同步**。

## 2. API 已知故障与绕行

| 操作 | 现象 | 绕行 |
|---|---|---|
| `POST /instance/start` | 报"区域不存在" | 走网页控制台创建 |
| `POST /instance/release` | 返回 500(该账号长期如此) | 走网页控制台释放 |
| `POST /instance/page` | 正常 | 用于核对实例数,见 `RESOURCES.md` 片段 |

> 释放前先把要留的东西放 `/home/waas` 或下载回本地。

## 3. 训练 / 推理 / 评测

命令以 `cellseg-plan/docs/REPRODUCE.md` 为准(环境、数据、划分、checkpoint 溯源都在那里)。本手册只强调三点:

1. **同一个 manifest**:`/home/waas/cellseg/work/manifest_split.json`,不要重新划分;
2. **同一套 schedule**:40 epoch、bs 4,与已有 A2FT/B0FT 一致,否则种子不可配对;
3. **评测跑两条路径**:pinned 与 corrected 都要出,结果进 `docs/RESULTS.md`。

## 4. 补齐 8 种子配对检验(当前唯一待跑的实验)

**现状**:A2FT 6 个种子(1031–1036)、B0FT 6 个种子(1031–1036);n=6 配对差 **+0.0074**,t=2.44,df=5 临界 2.571,**未过线**。

**目标**:各补 2 个种子(1037、1038),凑 n=8。

| 步 | 动作 | 备注 |
|---|---|---|
| 1 | 先查 1037 是否已有结果 | 上次收工前已经启动过 `A2FT_s1037` / `B0FT_s1037`,别重跑 |
| 2 | 两台机器各跑一个:`run_ft.sh A2FT_s1038 A2 1038` 与 `run_ft.sh B0FT_s1038 B0 1038` | 单次约 26 min |
| 3 | 训练完立刻推理:`infer.py --ckpt … --split test --out …` | 必须带 `pair_prob` 输出 |
| 4 | 评测:`evaluate.py` 分别出 corrected 与 pinned 两个 summary | 同一批预测 |
| 5 | 汇总 8 对配对差值,算均值、sd、t(df=7)、95% CI | df=7 临界 2.365 |
| 6 | 判定 | t>2.365 → 显著,可写"8 种子配对,p<0.05";否则**写明未过线**,不得换指标救场 |
| 7 | 更新 `docs/RESULTS.md` 的"全量微调矩阵"与"配对检验"两节 | 同时更新 `README.md` 第 2 节的口径数字 |
| 8 | 跑 push-gate → commit → push | 提交信息写清 seeds 与 n |

**纪律**:如果 8 种子仍不显著,就按负结果写(论文已有 D1–D7 弃用条件),不要继续加种子直到显著——那是 p-hacking。

## 5. 停机 / 释放前检查

- [ ] `/home/waas/cellseg/work` 里该留的都在(`run_*/best.pth`、`pred_*`、`grp_*`、`queue.log`)
- [ ] 结果已下载或已写进 Results 草稿
- [ ] 记录本次成本(实例数 × 小时)
- [ ] 控制台释放实例(API 会 500)
- [ ] 更新 `机器清单.local.md`:标注已释放、记录成本

## 6. 仓库侧同步

```powershell
# 1) 先扫
powershell -NoProfile -ExecutionPolicy Bypass -File ops\push-gate.ps1 -Path .\cellseg-plan
# 2) 再看 diff 与状态
git -C <repo> status --short
git -C <repo> diff --stat
# 3) 提交(只加该加的)
git -C <repo> add README.md cellseg-plan/docs/RESULTS.md
git -C <repo> commit -m "results: n=8 paired test for A2FT vs B0FT"
git -C <repo> push origin main
```

**每次 push 后**:用 GitHub 网页确认最新 commit;若仓库仍是私有,确认没有把自己锁在外面(账号 `Naixuuuu` 能登录)。

## 7. 许可合规操作(转 public 前必做)

受限文件:`cellseg-plan/audit/upstream/src__eval__{metrics,cell_eval_multi,utils}.py`(Van Valen Lab,仅限非商业学术用途)。

**方案 A(推荐)**:从仓库删除这三个文件,只保留:
- 上游 commit 号与文件清单;
- 一个 `audit/fetch_upstream.py`(按 commit 抓取,运行时不入库);
- `THIRD_PARTY_NOTICES.md` 里注明来源与限制。

**方案 B**:保持私有,新增 `THIRD_PARTY_NOTICES.md`,并在 `LICENSE` 顶部加一句"本仓库部分文件另有许可,见 THIRD_PARTY_NOTICES.md"。

## 8. 事故处理:怀疑凭据泄露

1. 立刻在控制台**重置开机密码**、重新生成 API token;
2. 把新 token 写回 `%USERPROFILE%\.aigate\token`,新私钥写回 `%USERPROFILE%\.ssh\aigate_ed25519`;
3. 检查仓库历史:`git -C <repo> log -p -S "<被泄露片段>" --all`;
4. 若已推送过:`git filter-repo` 改写历史 + 强制推送,并假设该凭据永久失效;
5. 在 `机器清单.local.md` 里记一笔事故时间与处理。
