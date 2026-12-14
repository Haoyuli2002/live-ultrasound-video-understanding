# Online baselines（GA4 holdout）

流式原生模型在 16 个 holdout 视频、464 道题上的评测。输出字段与 `offline_baseline/run.py` 相同（`answers_by_question.jsonl`、`summary.json`），评分与对比网页可直接复用。

| 模型 | 脚本 | 决策时钟 | 历史 |
|---|---|---|---|
| Dispider（Mar2Ding/Dispider） | `dispider_run.py` | 16 s 一段、每段 16 帧（1 fps）；对齐使一段恰好在 query_time 结束，之后每 16 s 决策一次 | 提问前 480 s |
| VideoLLM-online-8B-v1+ | `videollm_online_run.py` | 2 fps，每帧后决定沉默（`,`）或回答；问题在 query_time 的帧后插入并必定回答一次 | 主干每 120 s 起一条，提问前 360–480 s；在 query_time 分叉 KV |

（以下是 2026-11 holdout 评测的规则。超声 benchmark 从 2026-12-14 起在判对窗结束后 10 s 截止，见 `docs/BENCHMARK_RULES_zh.md` 第 3 节；在线模型还没有按新口径重跑。）

共同规则：回放到 answer_time + 30 s（视频结束更早则到结束）；标注时刻没回答时强制生成一次答案（GT-point 诊断）。Dispider 的 `timing` 按精确秒计，`timing_window` 把“答案时刻之后的第一次决策就触发”记为准时。

帧缓存：`cluster_data/experiments/online_baseline/frame_cache_2fps384/`（2 fps，384×384 保持比例补边，`<id>.npy` + `<id>.json`）。

环境（scratch）：`/dss/mcmlscratch/04/ge75vid2/haoyu/envs/{dispider,vllmonline}`；第三方代码：`/dss/mcmlscratch/04/ge75vid2/haoyu/third_party/`。VideoLLM-online 的基座用 NousResearch/Meta-Llama-3-8B-Instruct（官方 meta-llama 权重的未加锁镜像）；LoRA `chenjoya/videollm-online-8b-v1plus` 需要 HF token。

检查：`python online_baseline/test_online.py`（CPU，无模型）。
