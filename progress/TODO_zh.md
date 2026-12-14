# TODO

更新于 2026-12-14。目标：MICCAI 2027（摘要注册 2027-02-11，全文 2027-02-25）。背景和数字见[交接文档](benchmark_handover_20261214_zh.md)。

## 1. 等用户决定

- [ ] 是否用 GPT-6.2 Sol 高推理强度给 5 个模型全量重新打分（5,414 个回答，估计 10–17 美元，需同意调用 API）。现有分数是中等强度打的
- [ ] Proactive 题逐题调整过的窗口，是否也统一为 10 秒 / 3 秒
- [ ] 次要指标“按时且 ≥ 2 分”是否按四类平均

## 2. Benchmark 质量

- [ ] 核对 Reactive 窗口统一为 3 秒后的泄露：132 道 operation 题中有 108 道的真实动作在判对窗内开始；加宽的题里有 116 道的备注提到字幕或标注。清单见 `cluster_data/benchmark_sbs/answer_window_authored.json`
- [ ] 修改 2026-12-14 抽样复核发现的题：`FOwGynbxnx8/Q02` 需要改，`LfsIFvQ7a74/Q12` 和 `eUkzZ6BmzWI/Q10` 只改措辞；另有 7 道 major 没有对照画面核实
- [ ] 按新规则检查 132 道 operation 题的题干是否该写目的
- [ ] 请超声医生分层抽查约 200 题
- [ ] 在 1,202 题上重跑纯文字盲测（需同意调用 API）

## 3. 评测

全量 1,202 题，最近 64 秒、1 fps，判对窗结束后 10 秒截止。

| 状态 | 模型 | 说明 |
|---|---|---|
| [x] | Qwen3.5-2B / 4B / 9B、Qwen2-VL-7B | 已评测、已打分 |
| [x] | [EchoVLM 2.0](https://huggingface.co/chaoyinshe/EchoVLM_v2)（9B） | 已评测、已打分 |
| [ ] | [Hulu-Med-7B](https://huggingface.co/ZJU-AI4H/Hulu-Med-7B) | 已适配；跑到 748/1,202 题时超时，可用 `--resume` 继续 |
| [ ] | [Fleming-VL-8B](https://huggingface.co/IQuestLab/Fleming-VL-8B) | 未开始（`internvl_chat`） |
| [ ] | [uAI-NEXUS-MedVLM-7B-RL](https://huggingface.co/UII-AI/uAI-NEXUS-MedVLM-1.0a-7B-RL) | 未开始（`qwen2_5_vl`） |
| [ ] | [MedGemma 2 E4B](https://huggingface.co/google/medgemma-2-E4B-it) | 未开始（`gemma4`）；需用户先在 Hugging Face 同意条款 |
| [ ] | Dispider、VideoLLM-online、Streamo | 只有早期 281/282 题的旧口径结果 |
| [ ] | 我们自己的 ER 模型 | 同上；v3.1 还没有在超声 benchmark 上评测 |

## 4. 新视频（第一批用新流程的视频）

- [ ] 下载入围的 19 个视频（`cluster_data/video_layout/youtube_discovery/crawl_20261214/`）；2026-12-14 晚 YouTube 拦截了这台机器，脚本在自动重试
- [ ] 按 [`docs/qa_pipeline/README.md`](../docs/qa_pipeline/README.md) 的新流程出题；两轮复核由用户在 Codex 里跑
