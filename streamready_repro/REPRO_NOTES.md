# StreamReady 复现：来源与改动记录

这个目录用于在流式超声数据集上复现 StreamReady（CVPR 2026，[arXiv 2603.08620](https://arxiv.org/abs/2603.08620)，原文 `docs/papers/StreamReady.pdf`）。它从上游的干净代码开始，不沿用仓库里 `StreamReady/`、`endtoend/` 的旧改动。

## 来源

- 上游：https://github.com/sacrcv/StreamReady.git（与 https://github.com/shehreen3764azad/StreamReady.git 内容相同）
- 基线版本：`a5af28b44e3ac92095980dface1be0d58d442eab`（2026-10-10，截至 2026-12-16 上游没有更新）
- 拷入方式：`git archive a5af28b`，去掉上游误提交的 `__pycache__/*.pyc`。其余文件与上游逐字节相同，除下面列出的改动。
- 上游克隆（只读参考）：`/dss/mcmlscratch/04/ge75vid2/haoyu/upstream/sacrcv_StreamReady`

## 已做的改动

| # | 日期 | 文件 | 改动 | 原因 |
|---|---|---|---|---|
| 1 | 2026-12-16 | `lavis/models/streamready/module.py` | 新增 `_short_term_live()`；三处 `self.memory.short_term()` 改为从投影后的实时特征取最近 `frame_capacity` 帧 | 上游 bug：`vision_proj` 的输出只进入 `VisualMemoryTree.update()`，该函数在 `no_grad` 下运行并 `detach` 输入，短期分支读的又是这个缓冲区，所以 `vision_proj` 收不到梯度，一直停在随机初始化。修复后数值与原读法完全相同，M_V2/M_V3 仍不回传梯度。CPU 小测试：40 步逐步比较差值为 0，修复后投影层梯度非零 |
| 2 | 2026-12-16 | `lavis/models/blip2_models/hf_compat.py`（新）、`Qformer.py`、`fusion.py` | transformers 5 兼容：`apply_chunking_to_forward` 等改从兼容模块导入（内容取自 transformers 4.45）；`BertPreTrainedModel` 补回 `get_head_mask`；三处 `self.init_weights()` 改为 `self.post_init()` | Qwen3.5 需要 transformers 5，上游锁定 4.45 |
| 3 | 2026-12-16 | `Qformer.py` `BertEmbeddings.forward` | 位置编号在前向时用 `arange` 生成，不再读 `position_ids` 缓冲区；数值相同 | transformers 5 加载权重时不会给检查点里没有的缓冲区赋 `arange` 值，缓冲区是垃圾值，导致越界 |
| 4 | 2026-12-16 | `lavis/models/streamready/backbone_qwen3_5.py`（新） | Qwen3.5 backbone：帧先缩放成 256×256 方图（同上游 `ResizeVideo((s, s))`），再用 Qwen3.5 自带图像处理器（均值、方差 0.5）；每帧取视觉塔合并后的输出，64 个 2560 维 token | 底座换成 Qwen3.5-4B |
| 5 | 2026-12-16 | `ultrasound/`（新） | 数据转换、k = 4 采样、联合训练、在线推理、计时指标；复用上游 `StreamReadyModule`，每秒推理照搬上游 `_reason_once` 的计算（逐元素比对的单测已写好，2026-12-16 尚未在计算节点上跑通：登录节点内存上限会杀掉加载完整 Q-Former 的测试），只是多个问题共享一棵记忆树，只需要 readiness 的秒上短期分支不建计算图 | 我们的数据格式和协议（见下方计划） |
| 6 | 2026-12-16 | `ultrasound/model.py` `_reasoning_loss` | 上游拼接答案时丢掉 `output_ids[0]`（LLaMA 分词器的 BOS）；Qwen 不加 BOS，所以保留完整答案 | 否则每个答案的第一个词被删掉 |
| 7 | 2026-12-16 | `ultrasound/model.py` `answer` | 逐题生成，不批量 | 上游批量时左填充会落在前缀和问题之间 |
| 8 | 2026-12-16 | `ultrasound/train.py` | warmup 步数按上游占第 0 个 epoch 的比例换算（500 / 3,875 ≈ 13%）；bf16 autocast 代替 fp16 AMP；其余（AdamW 0.9/0.999、lr 2e-5、wd 0.05 只加在权重矩阵、按 epoch 的余弦、5 个 epoch）同上游 | 我们每个 epoch 只有约 100 次更新，上游 500 步 warmup 会超过整个 epoch |

## 计划中的改动（尚未实施）

- 底座换成 Qwen3.5-4B（需要新的 backbone 和 transformers 5.x 兼容）。
- 帧缩放到 256×256（Qwen3.5 图像处理器的最小尺寸），每帧 64 个视觉 token。
- 关闭上下文记忆（我们每道题都是独立的单轮问题）。
- 训练和评测都逐秒送帧；答案 loss 算在作答时刻（Reactive 为 `query_time`，主动题为 `t_ready` / `t_appear`）。
- 数据：`cluster_data/benchmark_sbs/splits.json` 的 train / val / test（70 / 10 / 20）。
- 训练方式：联合训练（`train_stage: joint`，用户 2026-12-16 决定），答案 loss 和 readiness loss 同一步算，readiness loss 只更新 `<RDY>` token 和 readiness head（上游 `_readiness_surrogate`）。
- readiness 采样（用户 2026-12-16 定，第一版 k = 4）：记作答时刻 `t0`（proactive / 需等待的 multi_event 为 `t_ready`，notification 为 `t_appear`）。
  - 每道题的样本数 n = min(k, 可用负样本秒数, 可用正样本秒数)，正负各取 n 个，保持平衡（用户 2026-12-16）。可用负样本秒数 = `t0 − query_time`，至少为 1；可用正样本秒数受答对窗口末尾限制。
  - 每道主动题的帧流截到 `t0 + n − 1`；`query_time` 之前只更新记忆。
  - 负样本：在 `[query_time, t0)` 里取 n 个秒，`query_time` 必取，其余 n − 1 个每个 epoch 随机抽，不放回。
  - 正样本：`t0, t0+1, …, t0+n−1`，共 n 个秒。
  - 对比项用全部正负组合（n × n 对，最多 16 对）；时间平滑项覆盖 `[query_time, t0+n−1]` 的每一秒。
  - 答案 loss 算在 n 个正样本秒中随机一秒；Reactive 题算在 `query_time`，不算 readiness loss。
- readiness 两个版本只差标签来源，帧流、候选秒范围、k 和其余设置相同：
  - **伪标签版**（原版方法）：在 `[query_time, t0+n−1]` 内，长期分支输出与 M_V2 中心最大相似度最高的 n 个秒为正、最低的 n 个秒为负。
  - **真实标签版**（我们的方法）：按上面的时间规则取正负样本。

每做一项，在上表登记。
