# 主仓库与数据目录

当前工作（2026-12-04）有两条主线：MICCAI 流式超声 benchmark（规则见 [BENCHMARK_RULES_zh](BENCHMARK_RULES_zh.md)）和 Event Retrieval（`event_retrieval/`）。

- 进展记录：[progress/README.md](../progress/README.md)
- 旧的 Stage1/2/3 交接、预训练和 QA v3 文档：[archive/](archive/README.md)

下文的 Stage1/2/3 入口属于历史记录。

当前远程主仓库：`/dss/dsshome1/04/ge75vid2/haoyu/live-ultrasound-video-understanding`。
本会话直接在远程服务器修改、测试、提交和推送；下文 Mac 路径属于历史记录。
`Documents/Codex/2026-10-23/wo-y/work/stage2-overfit-ab` 是历史工作副本。

## 代码入口

- 当前 StreamReady + Qwen3.5 主线：`endtoend/`，见 [训练说明](../endtoend/README.md) 与 [全量配对](../endtoend/ALL_PAIRS.md)。
- `StreamReady/` 作为带上游许可证的源码快照纳入主仓库，不是需要另行拉取的 submodule；来源见 [上游记录](UPSTREAM_SOURCES.md)。

- Stage1：`stage1/train.py`；评测 `scripts/slurm/submit_stage1_eval.sh`。
  Base / LoRA 共用训练目录的 `training_config.json` 输入设置，自回归保存预测。
- Stage2 当前全量：`scripts/slurm/submit_stage2_reviewed.sh` → `stage2/train_full.py`。
  `DATASET_VERSION=visual_only|visual_asr` 选择监督版本；模型输入仍是视频。
  `ordinary|qformer` 选择结构；详见 `stage2/FULL_TRAINING.md`。
- Stage2 保留入口：`stage2/train.py` 及 `run_stage2_train_ddp.sbatch` 是旧的合并 loss / 每分钟六次更新训练器，不能与全量独立监督结果混称。
- Stage3：`stage3/train.py`、`stage3/inference.py`；小样本训练与生成见 `stage3/OVERFIT.md`。
- Demo：`scripts/viz_demo.sh`，需要本地视频及 `viz/data/` 来源文件。

## 数据与版本控制

- `cluster_data/stage2/`：本地 Visual+ASR 审核快照与发布副本；不直接提交 Git。
- `stage2/releases/accepted_v4_20261105_990b9b48/`：已入 Git 的 Visual-only 发布。
- `stage2/releases/accepted_av_asr_v1/`：已入 Git 的 Visual+ASR 发布。
- `cluster_data/`、`viz/data/`、视频、权重、日志、转写/抓取缓存保留本地。
- Stage3 标签已独立发布到 `stage3/releases/`，包括当前 Visual+ASR 封装与历史 Visual-only QA；双视频调试标签在 `stage3/examples/two_video_overfit/`。原视频、mock 权重和审核图片仍保留本地，详见 `stage3/releases/README.md`。
- `test.py` 与 `notebooks/fence_reinforcement_practice.ipynb` 是个人练习，保留原位置并由本机 Git exclude 排除。
- `livecc` 是嵌套仓库；其中原有 teaser 视频删除未提交，保持原状，不替用户恢复或发布。

## 本次整合与备份（2026-11-13）

Desktop 从 `fb6af49` 快进到 `0d5ddc3` 后，恢复本地改动并解决四处冲突。
完整改动备份位于：
`/Users/I761836/Documents/Codex/2026-10-23/wo-y/outputs/desktop_repo_cleanup_20261113_123520/`。
同时保留名为 `Desktop integration backup before syncing main 2026-11-13` 的 Git stash。

Stage2 通用模型接口随本次整合变化。旧 smoke / full run 的代码快照不变；
新提交仍执行实现哈希门禁，若旧 smoke 报告的哈希不匹配，需要用当前实现重跑 smoke，不能绕过检查。
本次只整理代码，不提交或取消任何 Slurm 作业，也不重新做数据视觉验收。

## 2026-11-22 远程整理

有效源码按 StreamReady/end-to-end、Stage2/Stage3、可视化与数据工具分批提交。
已删除的可重建内容及大小见 [清理记录](archive/workspace_cleanup_20261122.json)。
LAVIS 参考仓库无本地改动；Dispider 新增分析文档已保存为
[DISPIDER_LOGIC_zh.md](DISPIDER_LOGIC_zh.md)。两者可按上游固定版本重新获取。
StreamReady 原嵌套 Git 历史在 scratch 留有完整备份，工作区源码保持原路径。
已有结果、日志、数据、转写和 checkpoint 均保留，`cluster_data` 仍指向 scratch。
`viz/new-qa.json` 是可重建的本地展示数据，保留本地但不提交；生成方式见 `viz/README.md`。
