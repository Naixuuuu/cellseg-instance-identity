# 检查清单

三张清单对应三个节点。**任何一条不满足就不要往下走。**

## A. 每次提交前(日常)

- [ ] `push-gate.ps1` 退出码 = 0(`ops\push-gate.ps1 -Path .\cellseg-plan`)
- [ ] 没有把 `机器清单.local.md`、`*.pth`、`*.bin`、`instances/`、`suppl*` 加进暂存区
- [ ] 没有把本机绝对路径写进要提交的文件(尤其 `C:\Users\<name>\...`)
- [ ] 数字与 `docs/RESULTS.md` 一致;若改了数字,RESULTS 先改
- [ ] 没混用"草稿 v1 的旧数字"与"RESULTS 的新数字"
- [ ] 大文件没进暂存区(`git diff --cached --stat` 扫一眼)
- [ ] commit message 说清:改了什么、依据哪次 run、种子数
- [ ] 提交后用网页确认 commit 出现在 `main`

## B. 转 public 前(一次,必须全部满足)

> 私有仓库转 public 是**单向**的:一旦公开,历史里的一切都可被永久检索。
>
> **执行记录(2026-12-07)**:仓库已于当日转为 PUBLIC。转前做了:全历史扫描(`git log -p --all`,私钥/令牌/真实主机名/密码片段 0 命中)、工作树脱敏(77 个文件,把 `C:\Users\<name>\...` 换成仓库相对路径)、新增 `THIRD_PARTY_NOTICES.md`。**未做**:aigate 密码与 token 的轮换(见下);历史里仍留有旧绝对路径(无密钥),如需彻底清除要 `git filter-repo`。

**凭据**
- [ ] 控制台**重置开机密码**
- [ ] **重新生成 API token**,旧 token 作废;更新 `%USERPROFILE%\.aigate\token`
- [x] 确认私钥未入库:`git log -p --all` 无 `BEGIN OPENSSH PRIVATE KEY`
- [x] 确认 token 未入库:全历史无 `ghp_` / `github_pat_`
- [x] 全历史扫描:主机名前缀(32 位 hex + `.region1.`)、`host:port`、`password` 均无命中
- [ ] 如命中过:用 `git filter-repo` 改写历史后强推,**并假设旧凭据已泄露**

**许可**
- [x] 新增 `THIRD_PARTY_NOTICES.md`,写明 `audit/upstream/src__eval__*.py` 的 Van Valen Lab 限制,并声明根 `LICENSE`(MIT)不覆盖它们
- [ ] (可选)在 `LICENSE` 顶部加一句指向 `THIRD_PARTY_NOTICES.md`
- [x] `vendor/SAM2-UNet` 保留 Apache-2.0 LICENSE 原文
- [ ] 根 `LICENSE`(MIT)明确排除:数据、上游代码、受限评测文件
- [ ] 数据未入库:CellBinDB 原图与掩膜、补充材料 78 MB、`zip_*.bin`

**内容**
- [ ] `README.md` 第 2 节仍然写着"paper v1 已被 RESULTS 取代"
- [ ] `docs/RESULTS.md` 是唯一数字来源,且与 README 的摘要数字一致
- [ ] 没有未公开的合作方信息、未发表的核心 idea 之外的内容(公开=提前公开)
- [ ] 决定是否要等论文接收后再公开(多数期刊允许预印本,但要求声明)

## C. 投稿前

**数字**
- [ ] 全文没有 `\pend` / `0.00` 占位(上一版的经验:残留一个就是硬伤)
- [ ] 主表数字与 `docs/RESULTS.md` 逐格对齐
- [ ] 配对检验写清:`n`、均值差、`t`、`df`、`p`、是否过线
- [ ] 评测路径表(pinned vs corrected)含"排序翻转"那一例

**声明**
- [ ] D1–D7 弃用条件写进正文(预注册)
- [ ] 限制章节:来源分组由文件名推断、8-bit 缺陷是"暴露"而非已发生、剪枝对比在 GT 图上做
- [ ] 许可与数据可得性声明(数据来自 CellBinDB,固定 commit;代码 MIT;受限文件不随附)
- [ ] 引用逐条可核实:⚠ 标记的条目全部核对过卷期与 DOI

**外部**
- [ ] 目标期刊的当年分区、预警名单、APC、审稿周期已核对
- [ ] 作者顺序与通讯作者已确认
- [ ] 图的分辨率与字体嵌入符合投稿要求

## D. 一次性:本机能力补齐(可选)

- [ ] `winget install --id Git.Git -e --source winget`
- [ ] `git clone https://github.com/Naixuuuu/cellseg-instance-identity`
- [ ] 凭据管理器登录 `Naixuuuu`(首次 push 会弹窗)
- [ ] clone 后立刻跑一次 `push-gate.ps1 -Path .\cellseg-instance-identity`,确认基线干净
