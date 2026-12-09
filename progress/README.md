# Event Retrieval 主线进展记录

本目录集中存放 Event Retrieval 主线（`event_retrieval/`）的进展与结果记录。其他阶段（Stage1/2/3、StreamReady）的历史记录仍在 `docs/`。

| 文件 | 内容 |
|---|---|
| [EVENT_RETRIEVAL_QA_V3_OVERFIT_zh.md](EVENT_RETRIEVAL_QA_V3_OVERFIT_zh.md) | 模型结构、QA v3 与十视频 overfit 结果（2026-11-27） |
| [holdout_evaluation_progress_20261129.md](holdout_evaluation_progress_20261129.md) | holdout 评测进展：已训练模型与 offline/online 基线的对比、评测协议、语义评分与待办（2026-11-29） |
| [benchmark_qa_progress_20261204.md](benchmark_qa_progress_20261204.md) | 流式超声 Benchmark QA 构建进展：43/43 个视频已处理（保留 26、跳过 17；新爬取 10 个已全部处理），主集 282 道 QA，题型分布与待处理清单（2026-12-04 起，更新于 2026-12-07） |

相关文件（不在本目录）：

- [../programs.md](../programs.md)：作业与提交日志。按 `AGENTS.md`，每次提交训练或 commit 都要更新，必须留在仓库根目录。
- [../research.MD](../research.MD)：流式超声 QA 实验记录。
- [../event_retrieval/EVALUATION_PROTOCOL_zh.md](../event_retrieval/EVALUATION_PROTOCOL_zh.md)：评测协议 v2。
- [../event_retrieval/README.md](../event_retrieval/README.md)：代码与运行说明。
- [../docs/QA_EVENT_RULES_zh.md](../docs/QA_EVENT_RULES_zh.md)：QA v4，新 benchmark 的事件优先 QA 生成规则与数据格式（2026-11-29）。
