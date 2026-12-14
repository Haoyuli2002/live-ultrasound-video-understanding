# 进展记录

本目录存放两条现行主线（流式超声 benchmark、Event Retrieval 模型）的进展、结果和设计记录。更早阶段（Stage1/2/3、StreamReady）的记录在 `docs/archive/`。

更新于 2026-12-14。

## 文档

| 文件 | 内容 | 是否反映现状 |
|---|---|---|
| [benchmark_handover_20261214_zh.md](benchmark_handover_20261214_zh.md) | 超声 benchmark 交接文档：2026-12-14 统一的口径（四大类、主指标、判对窗、裁判）、数据和网页的改动、新口径下的分数、未决事项 | 当前 |
| [TODO_zh.md](TODO_zh.md) | 待办清单：等用户决定的事项、benchmark 质量、评测、新视频（2026-12-14） | 当前 |
| [V3_DESIGN_zh.md](V3_DESIGN_zh.md) | Event Retrieval v3 的设计（每个事件独立的 32 个 token、有监督的打分器、片段引用）、支撑数据和未定事项（2026-12-11）；v3.1（固定 24 秒窗口、打分损失）2026-12-12 定稿 | v3.1 已实现并在通用视频线上训练，后续设计以 [r04 定稿](../general_video/docs/v31_r04_final_zh.md) 为准；v3 仍仅有设计 |
| [benchmark_qa_progress_20261204.md](benchmark_qa_progress_20261204.md) | benchmark QA 的构建过程、全部 106 个候选视频的状态和逐视频题量（写于 2026-12-04，更新到 2026-12-12：89 视频 / 1,202 开放题 / 770 选择题） | 题量和逐视频记录是当前的；口径和流程以交接文档为准 |
| [holdout_evaluation_progress_20261129.md](holdout_evaluation_progress_20261129.md) | 已训练模型与 offline / online 基线在 holdout 上的对比、评测协议、语义评分（2026-11-29） | 历史结果 |
| [EVENT_RETRIEVAL_QA_V3_OVERFIT_zh.md](EVENT_RETRIEVAL_QA_V3_OVERFIT_zh.md) | 旧结构的说明、QA v3 与十视频 overfit 结果（2026-11-27）。标题里的“V3”指 QA 数据版本，不是模型线 v3 | 历史结果 |

## 当前规模（会变化）

候选视频已全部处理，数字以数据文件为准。2026-12-14 的快照：

- 89 个视频（106 个候选，跳过 17 个），1,202 道开放题，其中 770 道另有配套选择题，约 7.0 小时；全部为 `review: unverified`（尚无人工复核），42 道带 `review_flag`。
- 题型：observation 262、notification 204、recall 174、comparison 158、proactive 139、multi_event 133、operation 132。
- 提问时刻应当等待的题 370 道；标为知识可答的 183 道（仍在主集内）。
- 器官检查轨 23 个任务，暂停新增。

重新统计：

```bash
python - <<'E'
import json, collections
qa = [json.loads(l) for l in open('cluster_data/benchmark_sbs/qa.jsonl')]
print(len(qa), len({q['video_id'] for q in qa}), collections.Counter(q['qa_type'] for q in qa))
E
```

每天的出题、合并、评测和训练记录在根目录 [programs.md](../programs.md) 的末尾，那里是最新的流水账。

## 在线页面

以下是 claude.ai 上的私有页面，只有所有者能打开；给他人看需要所有者在页面上设置分享。

| 页面 | 内容 |
|---|---|
| [Kickoff 文档](https://claude.ai/artifact/4hLFwWZyMYbQC7o1qkmo9Q) | 项目总览，中英文各一个标签页：动机、相关工作与基线、benchmark、构建方式、例子、初步结果、评测计划、方法设想。数字是 2026-12-10 的快照（528 题、42 个视频；结果表基于更早的 282 题） |
| [训练追踪](https://claude.ai/artifact/4ag51YvRwntH4JUhuPhP68) | 2026-12-10 之后的训练 loss 与状态。[工作区看板](../cluster_data/training_tracker/training_tracker.html)支持组合筛选 v1/v2、2B/4B 和领域。运行 `python3 scripts/training_tracker.py` 可刷新本地 HTML 与 JSON 快照。 |
| [超声视频切分对比](https://claude.ai/artifact/1CwPsqAHwG1Yheop3AiMgh) | 3 个超声视频、6 种切分组合，可逐秒查看 |
| [通用视频切分对比](https://claude.ai/artifact/SKAsKU3o5Umswrxf3C3XSM) | 10 个通用视频、4 种切分方式，可播放检查 |

benchmark 的浏览页面（全部视频可播放）在集群本地：`cluster_data/benchmark_site/`，用法见该目录的 README，需要 SSH 端口转发。

## 相关文件（不在本目录）

- [../README_zh.md](../README_zh.md)：项目入口和阅读顺序。
- [../docs/BENCHMARK_RULES_zh.md](../docs/BENCHMARK_RULES_zh.md)（[English](../docs/BENCHMARK_RULES_en.md)）：benchmark 规则，两个语言版本保持同步。
- [../docs/qa_pipeline/README.md](../docs/qa_pipeline/README.md)：出题流程、提示词和复核流程。
- [../event_retrieval/README.md](../event_retrieval/README.md)、[../event_retrieval/EVALUATION_PROTOCOL_zh.md](../event_retrieval/EVALUATION_PROTOCOL_zh.md)：现有模型的代码说明和评测协议。
- [../general_video/README.md](../general_video/README.md)：通用视频线的训练和评测。
- [../programs.md](../programs.md)：作业与提交日志。按 `AGENTS.md`，每次提交训练或 commit 前都要更新，必须留在仓库根目录。
- [../research.MD](../research.MD)：2026-11 的流式超声 QA 实验记录。
