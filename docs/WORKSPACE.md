# 工作区布局

更新于 2026-12-10。仓库在 LRZ 集群上：`/dss/dsshome1/04/ge75vid2/haoyu/live-ultrasound-video-understanding`，直接在这里修改、测试、提交和推送。

## 仓库内

| 路径 | 内容 |
|---|---|
| `event_retrieval/` | Event Retrieval 模型：切分、索引、检索、Long / Short Q-Former、训练、回放和评测 |
| `offline_baseline/`、`online_baseline/` | benchmark 上的 offline 和 online 基线 |
| `scripts/` | 评审脚本（`judge_*.py`、`qa_quality_check.py`）、demo 构建脚本、`_env_loader.py`、`transcode_videos_for_opencv.py` |
| `docs/` | benchmark 规则、QA v4 规则、基线分析、集群指南；旧文档在 `docs/archive/` |
| `progress/` | 进展记录，索引见 `progress/README.md` |
| `programs.md` | 作业与提交日志，必须留在根目录 |
| `research.MD` | 流式超声 QA 实验记录 |
| `demo/`、`viz/` | 审阅页面和可视化 |
| `endtoend/`、`StreamReady/` | 较早的代码，Event Retrieval 仍在导入，不要移动。`StreamReady/` 是带上游许可证的源码快照，来源见 `docs/UPSTREAM_SOURCES.md` |
| `archive/legacy_pipeline/` | 归档的三阶段流程：`stage1/`、`stage2/`、`stage3/`、`pretrain/`、`QA/`、`src/`、`scripts/`（含 `slurm/`）、`notebooks/`、爬虫。目录内保持原来的相对结构 |
| `general_video/` | 通用视频主线，只在 `general-video` 分支上 |

## 不进 Git 的内容

| 路径 | 内容 |
|---|---|
| `cluster_data/` | 指向 scratch 的链接。`benchmark_sbs/`（benchmark 数据和工具）、`experiments/`（训练运行和 checkpoint）、`general_video/`（通用数据、benchmark 和运行）、`videos/` |
| `results/` | 小型报告和旧运行结果；`results/streamready_e2e_setup/deps` 在 `PYTHONPATH` 上，不能删 |
| `logs/` | Slurm 日志 |
| `Papers/` | 参考论文和第三方代码 |
| `work/` | 本地网页源文件 |
| `.env` | API key |

checkpoint 一律放 scratch，规则见根目录 `AGENTS.md`。

2026-11 的两次整理记录和旧的 Stage1/2/3 入口说明见 [archive/WORKSPACE_20261122.md](archive/WORKSPACE_20261122.md)。
