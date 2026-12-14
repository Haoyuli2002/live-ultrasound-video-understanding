# Live Ultrasound Video Understanding

[English](README.md) | [简体中文](README_zh.md)

流式视频问答：模型逐秒观看视频，证据不足时等待，证据充分时回答。仓库有两条现行主线。

| 主线 | 内容 | 位置 |
|---|---|---|
| 流式超声 | 流式超声视频理解 benchmark（MICCAI 投稿），以及在其上评测的 Event Retrieval 模型 | `main` |
| 通用视频 | 同一模型在通用流式视频数据上的训练和评测（Streamo、OneStreamer、OVO-Bench、ProReady-QA） | `general_video/` |

## 从这里开始

2026-12-14 的状态：benchmark 有 89 个视频、1,202 道开放题（其中 770 道配有选择题），还没有题目经过人工复核。5 个离线模型已在全部题目上评测，主指标最高为 10.0%。模型 v3.1 已实现，正在通用视频线上训练，还没有在超声 benchmark 上评测。

**审阅项目**（约一小时）：

1. 本页。
2. Kickoff 文档：十节的项目总览，含一个完整例子和初步结果。它是 claude.ai 上的私有页面，需要向所有者要访问权限。链接见 [progress/README.md](progress/README.md)。
3. [docs/BENCHMARK_RULES_zh.md](docs/BENCHMARK_RULES_zh.md)：一道题由什么构成，回答怎样算对。
4. [progress/README.md](progress/README.md)：benchmark 当前规模、进展记录和审阅页面。
5. [progress/V3_DESIGN_zh.md](progress/V3_DESIGN_zh.md)：模型设计和支撑它的实测数据。

**开始在仓库里工作**（新成员或 AI 代理），按这个顺序读：

1. [CLAUDE.md](CLAUDE.md)：两条现行主线、哪些是历史内容、环境和约定。
2. [AGENTS.md](AGENTS.md)：必须遵守的规则。每次提交训练和每次 commit 之前更新 `programs.md`；checkpoint 放 scratch；每个 epoch 保留一个 checkpoint。
3. [docs/WORKSPACE.md](docs/WORKSPACE.md)：仓库内和 scratch 上各有什么。
4. [programs.md](programs.md) 的最后一屏：最近发生了什么。这个文件是很长的流水账，只读末尾，不要通读。
5. 做 benchmark：先读 [progress/benchmark_handover_20261214_zh.md](progress/benchmark_handover_20261214_zh.md)（现状、分数、未决事项）和 [docs/BENCHMARK_RULES_zh.md](docs/BENCHMARK_RULES_zh.md)，再读 [docs/qa_pipeline/README.md](docs/qa_pipeline/README.md) 了解题目怎么写、怎么检查。
6. 做模型：[event_retrieval/README.md](event_retrieval/README.md)、[event_retrieval/EVALUATION_PROTOCOL_zh.md](event_retrieval/EVALUATION_PROTOCOL_zh.md)，然后是 [progress/V3_DESIGN_zh.md](progress/V3_DESIGN_zh.md)。做通用视频再读 [general_video/README.md](general_video/README.md)。
7. 运行[环境](#环境)一节里的单元测试，确认环境可用。

容易违反的规则：benchmark 视频不进训练数据；不提交数据、checkpoint 和 `.env`；不要移动 `endtoend/`、`StreamReady/` 和 `results/streamready_e2e_setup/deps`；不要动其他会话正在运行的作业；benchmark 规则的两个语言版本保持同步。

## 流式超声 benchmark

- **规则**：[docs/BENCHMARK_RULES_zh.md](docs/BENCHMARK_RULES_zh.md)（[English](docs/BENCHMARK_RULES_en.md)）。四个大类（主动问答、主动交互、当前画面感知、记忆问答），下分七种题型（observation、recall、comparison、multi_event、operation、proactive、notification）。主指标是“按时且 3 分”的比例，四个大类等权平均。判对窗按 1 fps 决策秒定义。另有器官检查轨和配套选择题。
- **数据**：在 scratch 的 `cluster_data/benchmark_sbs/` 下，不进 Git：`qa.jsonl`、`videos.jsonl`、对齐帧和每个视频的出题工具。
- **进展**：[progress/](progress/README.md)。
- **评审**：`scripts/judge_text_answers.py`、`scripts/judge_video_answers.py`；`scripts/qa_quality_check.py` 给题目打标记，供人工复核排序。

## Event Retrieval 模型

代码和说明在 [`event_retrieval/`](event_retrieval/README.md)。每一秒，语言模型（Qwen3.5）读入三路视觉输入，生成 `<WAIT> 原因` 或 `<ANSWER> 回答`：

| 输入 | 内容 |
|---|---|
| Long Q-Former | 从每个视频的因果事件索引里按问题检索出的 Top-5 历史事件 |
| Short Q-Former | 近期帧的摘要 |
| 直通帧 | 最新几帧的原始视觉 token |

模型线：**v1** 读入均匀采样的历史，没有检索；**v2** 维护一份每 24 秒更新一次的递归长期记忆；两者都在通用视频线上训练过。**v3** 是一个统一模型：同一个模型负责把视频流切成事件、判断哪些已存事件与问题相关、并在回答时引用依据的片段（每个事件保留自己的 32 个 token）；它目前只有设计，见 [progress/V3_DESIGN_zh.md](progress/V3_DESIGN_zh.md)。**v3.1**（2026-12-12 定稿；已在 `event_retrieval/v31*.py` 实现，正在通用视频线上训练）用固定 24 秒窗口代替学习切分：每个窗口结束时一次编码成 32 个 token，同一个 Qwen 按问题给每个窗口打分（log P(Yes) − log P(No)，用二分类交叉熵训练），分数为正的最多 8 个窗口按时间顺序读入。上表是目前超声结果所用的结构。

- 评测协议：[event_retrieval/EVALUATION_PROTOCOL_zh.md](event_retrieval/EVALUATION_PROTOCOL_zh.md)。
- benchmark 回放：`event_retrieval/bench_replay.py`、`event_retrieval/organ_check_replay.py`。
- 基线：[`offline_baseline/`](offline_baseline)（offline VLM 逐秒调用）和 [`online_baseline/`](online_baseline)（Dispider、VideoLLM-online、Streamo）。
- `endtoend/` 和 `StreamReady/` 是较早的代码，模型仍在导入其中的数据读取、答案匹配和测试用的 backbone，需保留在原位置。

## 通用视频

`general_video/` 复用 Event Retrieval 的实现。当前代码在 `main` 的工作区里，还没有提交（2026-12-14）；`general-video` 分支上是较早的版本。数据和实验在 scratch 的 `cluster_data/general_video/` 下。超声和通用视频的结果分开评测、分开报告。说明见 [general_video/README.md](general_video/README.md)。

## 环境

```bash
source /dss/dsshome1/04/ge75vid2/miniconda3/etc/profile.d/conda.sh
conda activate ultrasound
export PYTHONPATH="$PWD:$PWD/StreamReady:$PWD/results/streamready_e2e_setup/deps"
python -m unittest event_retrieval.test_train event_retrieval.test_stream \
    offline_baseline.test_run online_baseline.test_online
```

API key 放在 `.env`（模板见 `.env.example`）。数据、checkpoint 和日志不提交；目录布局见 [docs/WORKSPACE.md](docs/WORKSPACE.md)，日志和 checkpoint 规则见 [AGENTS.md](AGENTS.md)。每次提交训练和 commit 都记在 [programs.md](programs.md)。

## Demo

`demo/` 是审阅页面（超声 QA 浏览、StreamRAG holdout 切分、ActivityNet-QA、MovieChat、训练监控），大文件用 Git LFS。`viz/` 是较早的 QA 和 Stage 1 可视化。

## 早期工作

三阶段流程（Stage 1 预训练、Stage 2 视觉记忆、Stage 3 可回答性）、旧 QA 生成、爬虫及其 Slurm 脚本在 [`archive/legacy_pipeline/`](archive/legacy_pipeline/README_zh.md)，相关文档在 [docs/archive/](docs/archive/README.md)。
