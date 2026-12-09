# OneStreamer 流式视频训练集（WAIT/ANSWER v2）

截至 2026 年 12 月 8 日，当前版本包含 **193,159 条训练记录、2,865,117 个决策点**。每个决策点监督模型在某一时刻保持等待（`<WAIT>`），或立即输出内容（`<ANSWER> 文本`）。决策标注已通过训练 loader 校验，全量媒体仍待准备和解码核验。[v2 数据目录][data] · [统计文件][stats]

## 数据规模与任务

从 OneStreamer-1M 的 1,160,004 条官方标注中，按四个任务大类各抽 50,000 条，使用固定种子 `20261208`。下表的“记录”指一条官方标注；一条记录可以有多轮提问、多次主动输出，也可以与其他记录共享视频。[官方固定版本][official] · [抽样统计][sampling]

| 任务类型 | 原始抽样记录 | 成功转换记录 | WAIT 决策点 | ANSWER 决策点 | 决策点合计 |
|---|---:|---:|---:|---:|---:|
| 感知与记忆问答 | 50,000 | 46,293 | 0 | 56,218 | 56,218 |
| 主动交互 | 50,000 | 49,163 | 288,652 | 437,837 | 726,489 |
| 主动问答 | 50,000 | 47,703 | 129,773 | 101,576 | 231,349 |
| 主动描述与记忆 | 50,000 | 50,000 | 818,929 | 1,032,132 | 1,851,061 |
| **合计** | **200,000** | **193,159** | **1,237,354** | **1,627,763** | **2,865,117** |

- **感知与记忆问答**要求模型根据当前或历史画面回答，例如识别物体、计数、定位动作发生的时间。这批标注给出了回答时刻，未提供可用于采样 WAIT 的显式等待区间。
- **主动交互**先给指令，模型在指定事件发生时提醒、报数或描述。同一条指令可以触发多次输出。
- **主动问答**要求模型在视频播放过程中回答一个具体问题，同时判断何时可以开口。该类决策点中 WAIT 占 **56.1%**。
- **主动描述与记忆**要求模型持续记录视觉变化，部分指令还要求分阶段总结。转换后用 `<ANSWER> </Observe> …` 和 `<ANSWER> </Summary> …` 保留这两类输出。

## 题型与答案格式

开放式问答和选择题都保留原始回答要求。答案可以是字母、数字、短语、时间区间或完整描述。例如，要求“只输出选项字母”的题可产生 `<ANSWER> B`，计数题可产生 `<ANSWER> 3`。

按 **v2 成功转换的记录**重新统计，9,724 条含有显式 A/B 选项，其中感知与记忆问答 4,829 条、主动问答 4,895 条。其中 4,129 条至少有一次对该选择题直接用单个字母作答（含 `B.` 等形式）。统计通过题干的 A/B 选项标记和对应问题 ID 匹配；未标字母的候选列表不在此计数中。

## 提问时间与动作监督

提问可以发生在视频中途。按每条成功转换记录的**首个文本问题或指令**统计，主动问答有 29,713 条在第 1 秒发问，17,990 条在第 1 秒之后发问。感知与记忆问答中只有 35 条在第 0 秒首问；主动描述与记忆的 50,000 条均在第 1 秒给出首条指令。这里使用原标注时间轴。

| 阶段 | 视觉输入与训练目标 |
|---|---|
| 提问前 | 可以读取观察窗口内、截至当前时刻的视觉历史；当前问题尚未产生动作监督。 |
| 提问后等待 | 从明确标为 `silence` 或 `standby` 的区间取中点监督 `<WAIT>`。出现新提问时按边界分段，回答时刻优先。训练使用离散决策点。 |
| 回答时刻 | 在标注时刻监督 `<ANSWER> 原始回答`。若提问和回答同时发生，这道题可只有 ANSWER。 |
| 多次触发或全程等待 | 连续提醒和描述保留各次有效输出；有回答的问题在最后一次回答后停止取 WAIT。只有等待标注的未触发指令保留显式 WAIT。 |

**WAIT 没有原因文本。** 模型收到的目标是 `<WAIT>`。原始状态可回溯到 `silence` 或 `standby`，但标签没有逐点区分“证据还不够”和“暂时没有新内容需要播报”。[转换实现][converter]

**总体上 WAIT 占 43.2%，ANSWER 占 56.8%。** 一个较长的沉默区间通常只贡献一个等待点，而连续描述会在多个时刻产生输出。主动描述与记忆贡献全部决策点的 **64.6%**。按决策点等概率训练时，该类的实际权重会高于原始抽样时的 25%。

## 转换覆盖与使用状态

v2 比 v1 恢复 **8,912 条**。其中 8,731 条使用非零起点的观察窗口；索引通过窗口描述文件读取源视频，把提问和作答换算到局部播放时钟，并保留源时间偏移。另外 181 条从多轮记录中保留了能关联到问题的有效回答。

剩余 **6,841 条**可按原始训练行号追溯，包括 3,361 条缺少观察窗口及问答时间、2,283 条缺少提问时间、851 条没有文本问题或指令、346 条引用多个媒体片段。[排除清单][excluded]

训练文件按完整原始记录分批通过 `endtoend.data.load_examples` 校验，非零起点窗口也用已有 MP4 做过 CPU 逐帧对照。媒体映射包含 **162,739 个媒体引用**，其中包含同一源视频的不同窗口。开始全量训练前还需按媒体计划准备文件，检查解码与时间对齐。抽样时已过滤可匹配的已知评测和验证视频 ID；匿名或重编码视频的内容级重叠尚未核验。[媒体计划][media]

## 文件入口

| 文件 | 用途 |
|---|---|
| [samples.jsonl][samples] | 每个决策点的问题、局部时间窗口和 WAIT/ANSWER 目标 |
| [tasks.jsonl][tasks] | 提问时刻、回答时刻、参考答案与视频 ID |
| [video_map.json][map] | 训练使用的视频或窗口描述文件路径 |
| [原始标注 train.jsonl][raw] | 抽样的 200,000 条原始标注，保留 prompts 和完整 timeline |
| [provenance.tsv][provenance] | 将原始训练行号映射回官方标注文件及行号 |

[data]: ../../cluster_data/general_video/datasets/onestreamer_1m_1e1de4b/balanced_200k_v1/wait_answer_v2
[stats]: ../../cluster_data/general_video/datasets/onestreamer_1m_1e1de4b/balanced_200k_v1/wait_answer_v2/stats.json
[sampling]: ../../cluster_data/general_video/datasets/onestreamer_1m_1e1de4b/balanced_200k_v1/stats.json
[official]: https://huggingface.co/datasets/MCG-NJU/OneStreamer-1M/tree/1e1de4be8a36a1db42ef824e08993c38c275d3a0
[converter]: ../onestreamer_decisions.py
[excluded]: ../../cluster_data/general_video/datasets/onestreamer_1m_1e1de4b/balanced_200k_v1/wait_answer_v2/excluded.jsonl
[media]: ../../cluster_data/general_video/datasets/onestreamer_1m_1e1de4b/balanced_200k_v1/wait_answer_v2/media_plan.jsonl
[samples]: ../../cluster_data/general_video/datasets/onestreamer_1m_1e1de4b/balanced_200k_v1/wait_answer_v2/samples.jsonl
[tasks]: ../../cluster_data/general_video/datasets/onestreamer_1m_1e1de4b/balanced_200k_v1/wait_answer_v2/tasks.jsonl
[map]: ../../cluster_data/general_video/datasets/onestreamer_1m_1e1de4b/balanced_200k_v1/wait_answer_v2/video_map.json
[raw]: ../../cluster_data/general_video/datasets/onestreamer_1m_1e1de4b/balanced_200k_v1/train.jsonl
[provenance]: ../../cluster_data/general_video/datasets/onestreamer_1m_1e1de4b/balanced_200k_v1/provenance.tsv
