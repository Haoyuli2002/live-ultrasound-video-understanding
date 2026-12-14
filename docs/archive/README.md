# 归档文档

2026-12-04 从 `docs/` 移入。这些文档只作历史参考，不代表当前的数据、训练状态或入口；当前工作见 [progress/README.md](../../progress/README.md)。

| 文档 | 内容 |
|---|---|
| [Pretrain_Full_V1.md](Pretrain_Full_V1.md)、[pretrain_V1.md](pretrain_V1.md)、[Pretrain_Samples_V1_vs_V2.md](Pretrain_Samples_V1_vs_V2.md)、[Pretrain_Full_V3_Interleave.md](Pretrain_Full_V3_Interleave.md)、[Pretrain_Improvement_Objectives.md](Pretrain_Improvement_Objectives.md) | 2026-07 至 09 Qwen3-VL-2B Stage1 预训练（V1–V4） |
| [sft_V1.md](sft_V1.md) | Stage2 SFT V1，WAIT collapse 分析 |
| [STAGE_1_2_3_PROGRESS_zh.md](STAGE_1_2_3_PROGRESS_zh.md) | 2026-10 至 11 Stage1/2/3 进展 |
| [live_ultrasound_reference_implementation_final_zh.md](live_ultrasound_reference_implementation_final_zh.md)、[HOW_TO_RUN_PIPELINE.md](HOW_TO_RUN_PIPELINE.md) | 旧的三阶段参考设计与运行命令 |
| [QA_GENERATION_RULES_zh.md](QA_GENERATION_RULES_zh.md)、[QA_GENERATION_PROMPT_en.md](QA_GENERATION_PROMPT_en.md) | QA v3（11 字段）规则，Event Retrieval v3 训练数据用；已被 QA v4 和 BENCHMARK_RULES 取代 |
| [TRAINING_RESULTS_5963544_5958344_zh.md](TRAINING_RESULTS_5963544_5958344_zh.md) | 2026-11-27 两个训练作业的结果。5963544 已并入 progress/；5958344（StreamReady 全量）的显存溢出结果只记在这里 |
| [workspace_cleanup_20261122.json](workspace_cleanup_20261122.json) | 2026-11-22 工作区清理记录 |
| [STREAMREADY_REPRODUCTION_STATUS_20261124.md](STREAMREADY_REPRODUCTION_STATUS_20261124.md)、[streamready_status_20261124/](streamready_status_20261124/)、[STREAMREADY_DATASETS_zh.md](STREAMREADY_DATASETS_zh.md) | StreamReady 复现状态与数据集说明（2026-11-24）；2026-12-10 移入 |

2026-12-14 删除了 7 份过期文档：`SSH_VERIFICATION_CHECKLIST_zh.md`、`STAGE2_HANDOFF_20261113.md`、`STAGE3_HANDOFF_20261113.md`、`WORKSPACE_20261122.md`、`PRETRAIN_PIPELINE_COMMANDS.md`、`GPU_TRAINING.md`、`VIDEO_QA_TO_WAIT_ANSWER_zh.md`。需要时从 Git 历史查看：`git show 5bd6a10:docs/archive/<文件名>`。

旧流程的代码（Stage1/2/3、pretrain、旧 QA 生成、爬虫、Slurm 脚本）在 [`archive/legacy_pipeline/`](../../archive/legacy_pipeline/README.md)。本目录中的文档引用这些代码时，路径都相对那个目录。
