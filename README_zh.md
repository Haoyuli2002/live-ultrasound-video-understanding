# Live Ultrasound Video Understanding

[English](README.md) | [简体中文](README_zh.md)

流式视频问答：模型逐秒观看视频，证据不足时等待，证据充分时回答。仓库有两条现行主线。

| 主线 | 内容 | 位置 |
|---|---|---|
| 流式超声 | 流式超声视频理解 benchmark（MICCAI 投稿），以及在其上评测的 Event Retrieval 模型 | `main` |
| 通用视频 | 同一模型在通用流式视频数据上的训练和评测（OneStreamer、OVO-Bench、ProReady-QA） | 分支 `general-video` |

## 流式超声 benchmark

- **规则**：[docs/BENCHMARK_RULES_zh.md](docs/BENCHMARK_RULES_zh.md)（[English](docs/BENCHMARK_RULES_en.md)）。七类题（observation、recall、comparison、multi_event、operation、proactive、notification），按 1 fps 决策秒定义的判对窗，另有器官检查轨和配套选择题。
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

- 评测协议：[event_retrieval/EVALUATION_PROTOCOL_zh.md](event_retrieval/EVALUATION_PROTOCOL_zh.md)。
- benchmark 回放：`event_retrieval/bench_replay.py`、`event_retrieval/organ_check_replay.py`。
- 基线：[`offline_baseline/`](offline_baseline)（offline VLM 逐秒调用）和 [`online_baseline/`](online_baseline)（Dispider、VideoLLM-online、Streamo）。
- `endtoend/` 和 `StreamReady/` 是较早的代码，模型仍在导入其中的数据读取、答案匹配和测试用的 backbone，需保留在原位置。

## 通用视频

`general_video/` 在 `general-video` 分支上，复用 `main` 上的 Event Retrieval 实现；数据和实验在 scratch 的 `cluster_data/general_video/` 下。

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
