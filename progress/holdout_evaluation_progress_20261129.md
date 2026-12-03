# Holdout 评测进展（截至 2026-11-29 UTC 19:30）

## 一句话结论

在 16 个 holdout 视频、464 道题上，我们训练的 Event Retrieval 模型（2B 和 4B）主指标都在 73–77%。原始的 offline 和 online 模型最好也只有 32%（Qwen3.5-9B）。差距主要来自作答时机：延迟题上我们的模型约 70% 准时答对，原始模型都在 4% 以下。

对比网页（随评测更新）：https://claude.ai/artifact/5HbZCD2FCnhx1LtbtLQa8t

## 一、已完成的评测

| 模型 | 类型 | 准时且语义≥2（全部） | 95% CI | 延迟题 准时且≥2 | 标注时刻答案≥2 |
|---|---|---:|---:|---:|---:|
| **ER Qwen3.5-4B epoch 1** | 我们训练的 | **76.9%** | 72.5–81.3% | 160/228 | 83.0% |
| ER Qwen3.5-2B（GA4，epoch 1） | 我们训练的 | 73.1% | 67.0–78.4% | 160/228 | 79.3% |
| Qwen3.5-9B | offline，原始 | 31.9% | 27.6–37.8% | 8/228 | 59.1% |
| Qwen3.5-4B | offline，原始 | 29.3% | 25.2–34.3% | 7/228 | 58.4% |
| Qwen3.5-2B | offline，原始 | 22.8% | 18.6–28.6% | 2/228 | 41.2% |
| Qwen2-VL-7B | offline，原始 | 16.2% | 13.3–19.3% | 0/228 | 19.6% |
| Dispider | online，原始 | 0.7% | 0.0–1.5% | 0/228 | 10.6% |

CI 为按视频重采样的 bootstrap 95% 区间（2000 次）。全部 464 题，其中即时题 236、延迟题 228。

### 主要发现

1. **训练的作用远大于加大模型**：原始模型从 2B 加到 9B，答案质量明显变好（标注时刻答案 41%→59%），但延迟题准时答对仍是个位数。训练后的 2B 达到 160/228。
2. **4B 比 2B 的提升主要在答案质量**：语义=3 从 54.7% 升到 63.8%，作答时机基本一样。和 2B 逐题配对比较，高 3.9 个百分点，95% CI 为 −0.6 到 +9.1，还不算显著。
3. **4B 的 epoch 2 不如 epoch 1**：主指标 73.9% 对 76.9%，而且更爱抢答，WAIT 点误触发从 0.4% 升到 9.8%，延迟题提前作答从 1.8% 升到 18.4%。只报 epoch 1。epoch 2 的评分保留在 `judge_er4b/raw/`。
4. **现有的 online 模型在超声上几乎失效**：Dispider 94% 的题从不主动回答，在提问之前反而触发了 336 次。强制作答时又常常只给时间范围（“The event happens in X – Y seconds”，OVO-Bench 的答题模板）。
5. **原始 offline 模型的常见错误**：只输出时间戳、方向说反、器官认错、比较题一律回答“和之前一样”。退化输出（只给时间戳或时间范围、原样复述问题）的条数：Qwen3.5-2B 144、Qwen2-VL-7B 162、Dispider 242，Qwen3.5-4B/9B 只有 2 和 4 条。

## 二、评测协议

- **数据**：GA4 holdout，16 个视频、464 道题、994 个标注决策点（530 个 WAIT 点、464 个 ANSWER 点）。
- **offline 模型**：
  - 每次调用 64 帧：最近 4 秒全保留，更早的秒均匀采样，256×256。
  - prompt 让模型自己决定输出 WAIT 还是直接回答；greedy 解码，最多生成 256 个 token，关闭 thinking。
  - 从提问时刻起每秒调用一次，直到第一次作答或回放截止。
  - 另外在标注答案时刻、提问时刻各做一次强制作答。
- **online 模型**：按各自的原生流式方式接入。
  - **Dispider**：每 16 秒一段、每段 16 帧（1 fps），对齐使一段恰好在提问时刻结束，此后每 16 秒决策一次。提问前 480 秒历史；提问前的触发不算作答。另列一个按决策窗口宽松计算的准时版本。
  - **VideoLLM-online**：2 fps，每帧后决定沉默还是回答。问题在提问时刻那一帧之后插入，模型必定回答一次。主干回放每 120 秒起一条，提问前历史 360–480 秒（模型训练时视频最长 10 分钟），在提问时刻分叉 KV cache。
- **回放截止**：标准答案时刻 +30 秒，届时仍未回答记为未回答（失败）。GA4 原本回放到视频结束，按同一规则事后截断。
- **主指标**：准时（首次作答恰在标注时刻）且语义≥2，分母为全部题。
- **其他指标**：都分全部、即时题、延迟题三列，包括：
  - 准时、提前、迟答、未回答四个比例；
  - 作答答案和标注时刻答案的语义分；
  - 提问时刻强制作答的语义分（只有 offline 模型做了）；
  - ANSWER 点触发率、WAIT 点误触发率（后者只有延迟题有）。
- **训练模型的标注时刻答案**：取 fit 评测在标注 ANSWER 点的强制作答，与 GA4 judge_v2 的定义一致；决策点指标取 fit 的 994 个标注点。

## 三、语义评分

- 由 Claude 按协议 v2 的 0–3 分标准盲评，只看问题、参考答案和候选答案的文本。
- 按（问题、参考答案、候选答案）去重；与之前评过的答案一字不差的直接沿用原分。
- 每个评分池混入之前评过的答案作隐藏锚点，按“是否≥2”和原评分的一致率：

| 评分池 | 锚点一致率 |
|---|---|
| Qwen3.5-2B | GA4 113/120 |
| Qwen3.5-4B/9B | GA4 55/60，2B 60/60 |
| Qwen2-VL-7B | GA4 26/30，4B/9B 27/30 |
| Dispider | GA4 24/30，Qwen2-VL 30/30 |
| ER Qwen3.5-4B（epoch 1、2） | GA4 27/30，Qwen2-VL 30/30 |

- Dispider 池中 GA4 锚点的 6 条不一致里，有 5 条是这次给得偏宽，都是“先描述较早一帧、再和现在比较”的题。
- 画面依据抽查（盲抽 50 条准时答案，看帧判断关键视觉事实是否有画面支持）目前只做了 Qwen3.5-2B（30/50 有依据）和 GA4（41/50 有依据）。

## 四、正在进行

| 任务 | GPU 分配 | 状态（UTC 19:30） |
|---|---|---|
| VideoLLM-online | A100，5973316 | 464 题完成 42 道，约 8 秒一题，预计 UTC 21:00 前后跑完 |
| InternVL3.5-8B | H100，5972498 | 已调用 7,091 次，仍在逐秒回放，预计还要 1–2 小时 |
| 9B LoRA 训练（另一个会话） | A100，5972256 | 776 步里的第 87 步，每步约 16 秒，训练还要约 3 小时 |

三个分配都会在维护 m2026-3（11-30 本地 06:30）之前到期。

## 五、待办

1. VideoLLM-online 和 InternVL 跑完后评分，加进对比网页。最终是 9 个模型：5 个原始 offline、2 个原始 online、2 个我们训练的。
2. 需要的话，补做 4B 和其他模型的画面依据抽查。
3. 9B 训练完成后，如需评测，按同样流程接入。
4. 作废对话中出现过的 Hugging Face token。集群上缓存的那份已删除。
5. 新代码（`offline_baseline/`、`online_baseline/`）尚未提交。

## 六、限制

- QA 由 GPT6 Astra 生成，没有经过专家审核；语义评分只由 Claude 评了一次，没有人工复核。
- 只有 16 个视频，置信区间偏宽；4B 和 2B 的差距需要更多数据才能下结论。
- Judge 只看文本，不看画面；画面依据只抽查了两个模型。
- online 模型的历史长度受其原生上下文限制（约 6–8 分钟），超出范围的回忆题对它们不利。

## 七、文件位置

基础路径 `X=/dss/mcmlscratch/04/ge75vid2/haoyu/live-ultrasound-video-understanding/cluster_data/experiments`。

| 内容 | 路径 |
|---|---|
| offline 评测代码 | `offline_baseline/`（run.py、probe_batch.py、make_run.sh、test_run.py） |
| online 评测代码 | `online_baseline/`（common.py、dispider_run.py、videollm_online_run.py、test_online.py） |
| offline 运行结果 | `$X/offline_baseline/<model>_f64r4_t256_cap30_holdout16_<UTC>/` |
| online 运行结果 | `$X/online_baseline/{dispider_h480_*,videollm_online_h360s120_*}/` |
| 评分池 | `$X/offline_baseline/judge_*/raw/`（uniq.jsonl、semantic_raw.tsv、source_key.json、pool.py） |
| 对比网页数据 | `$X/offline_baseline/model_comparison/`（build_rows.py、metrics.json、models.json、index.html） |
| 第三方代码与环境 | `/dss/mcmlscratch/04/ge75vid2/haoyu/third_party/`、`/dss/mcmlscratch/04/ge75vid2/haoyu/envs/{dispider,vllmonline}` |
| 运行日志 | `programs.md` |
