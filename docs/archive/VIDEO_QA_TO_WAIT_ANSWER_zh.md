# 从已有视频 QA 构建 WAIT、等待理由和 ANSWER 样本

适用于 ActivityNet-QA、MSRVTT-QA、MSVD-QA、MovieChat-1K 等带原视频和参考答案的数据。输入是已有 QA，输出是有视觉依据的英文流式 QA，供 Event Retrieval 辅助训练。参考超声 QA v4 中的事件定位、问题指代、等待理由和帧来源记录。这里用训练模型在 1 fps 输入上**首次可答的整秒**监督首答。[QA v4 规则](../QA_EVENT_RULES_zh.md) · [Event Retrieval 评测协议](../../event_retrieval/EVALUATION_PROTOCOL_zh.md)

## 1. 先找答案证据，再选提问时刻

标注者先读原问答，把答案拆成必须看见的事实。例如“右手”要求能确认人物、对应的拿取动作和解剖学左右。粗看整段视频找到候选事件，再回查更早的镜头，寻找重复动作、镜面反射或其他已经揭示答案的线索。原 QA 与画面矛盾、指代无法唯一确定、答案只能从音频或文字读出时，记录原因并跳过。

在候选事件附近查看与训练一致的静音、1 fps、256×256 画面。每个整数秒取源时间戳不晚于该秒的最后一帧，保留决策秒到实际 PTS 的映射。高帧率原片可辅助理解动作；训练时不可见的瞬间不能充当唯一证据。依次确定：

| 字段 | 判据 |
|---|---|
| `evidence_windows` | 按答案事实标注可回看的视觉片段。用闭区间 `[start, end]` 记录首末采样秒，单帧证据可用 `[t,t]`。比较题可有多个窗口，分别记录历史依据和补齐答案的事件。 |
| `answer_time` | 只看到该秒，累计画面首次足以支持全部答案事实。触发可能早于事件结束，例如手仍在拿起物体，但左右手已经可辨。 |
| `query_time` | 回到决定性证据出现**之前**找自然问点。人物、对象或任务在当时已有明确指代，问题可由当时画面提出。历史比较可以先看到第一段依据，等待第二段。 |

延迟题应满足 `0 ≤ query_time < 决定性窗口.start ≤ answer_time ≤ 决定性窗口.end`。复核时若发现早期已经可以作答，先重新定位证据。自然问点已经可答时可保留为即时题，此时 `query_time = answer_time`。定义上必须看完整段的总数、全程有无等题，只有观察范围和结束信号在画面中都可辨认时才有可靠的首次可答点。找不到合适的问点或可靠边界，可以舍弃；记录舍弃原因以统计可转换率。

## 2. 用截断视频验证时机，并写理由

1. **提问。** 尽量保留原 QA。涉及尚未发生的动作时，可做最小改写，使其在 `query_time` 问起来自然。保留原问答、改写后的问句和参考答案，核对人物、动作、问题范围和答案含义一致。去掉具体秒数；未来才会出现的身份、结果、颜色等细节不能进入问句。
2. **盲看前缀。** 每个候选时点开独立标注上下文。输入同一个最终问句和从视频起点到该时点的实际可见画面。隐藏原答案、未来帧、整片摘要、证据窗、触发条件以及其他轮次的回答。请标注者自由选择 WAIT 或 ANSWER 并指出画面依据；另一步才对照原答案。回答碰巧猜对、但给不出视觉依据，仍需复核。
3. **检查边界。** 在提问秒验证 WAIT，在 `answer_time` 验证有依据的正确 ANSWER。检查中间前缀，尤其是触发前一秒、较早的相似事件和已有线索。只在检查过的时点给监督。边界模糊的秒记入 `uncertain_times`，从二元监督中排除。若多个候选秒都可能是首次可答且无法裁定，整题留待复核，不纳入严格秒级评测。
4. **生成等待理由。** 选提问时、画面发生变化的等待中段和触发前仍明确不可答的时点；短等待可只有一个点。每条理由来自该时点的独立前缀，写出当下看见了什么、哪条关键事实仍缺。例如“刷子还在架子上，两只手都没有接近它”。避免笼统的“信息不足”、预告最终答案、复制同一句理由到整段。已确认 WAIT、但没有合格正文的时点只监督动作。

## 3. 一题一行的标注格式

`qa.jsonl` 保存复核通过的记录。视频登记表用 `video_id` 关联原文件、源视频身份、时长、文件哈希、数据版本和帧索引。毫秒级源 PTS 留在索引中，以下时间字段均在同一条视频时间轴上，以秒为单位。自然语言训练字段沿用英文。

下面是**虚构示例**，用于演示字段与监督展开。数字和画面不代表任何真实视频标注。

```json
{
  "qa_id": "demo/brush/q1",
  "video_id": "demo/brush",
  "source": {"dataset": "demo", "split": "train", "question_id": "q1"},
  "original_question": "Which hand does the man use to pick up the brush?",
  "original_answer": "Right hand.",
  "question": "Which hand does he use to pick up the brush from the rack?",
  "reference_answer": "He picks it up with his right hand.",
  "answer_key_facts": ["the man's right hand"],
  "stream_start": 0,
  "query_time": 6,
  "decision_at_query": "WAIT",
  "answer_time": 10,
  "evidence_windows": [
    {"role": "decisive", "start": 9, "end": 11, "fact": "The man's reaching hand can be identified as his right as he takes the brush."}
  ],
  "trigger_criterion": "The hand taking the brush can be identified relative to the man's body.",
  "wait_reasons": [
    {"t": 6, "reason": "The brush is on the rack and neither hand is reaching for it."},
    {"t": 9, "reason": "A hand is reaching toward the brush, but the arm is hidden behind the rack."}
  ],
  "confirmed_wait_times": [6, 7, 8, 9],
  "uncertain_times": [],
  "review_horizon": 11,
  "provenance": {"frame_index": "frames/demo/brush.jsonl", "prefix_checks": "reviews/demo/brush/q1.jsonl"},
  "verified": "model_reviewed"
}
```

- `source` 与原问答用于回溯。后续按原视频而非 QA 行划分数据，同一原片的不同剪辑归到同一组。辅助训练取来源训练集；若与自留评测有同源视频，排除重叠。模型审核和人工复核分别记为 `model_reviewed`、`human_reviewed`，审核记录保存模型版本或审核者、实际看过的 PTS、盲看回答和依据。
- 延迟题有一个 `decisive` 窗口，必要的早期证据用 `context` 表示。已审核的 WAIT 秒按升序去重，每个有理由的秒都属于 `confirmed_wait_times`。即时题的证据在提问前或当时已足够，`decision_at_query` 为 `ANSWER`，两组 WAIT 字段为空，`trigger_criterion` 可空。
- 自动校验标识唯一、视频和引用帧可解析、窗口有序、各端点在视频内、`query_time ≤ answer_time ≤ review_horizon`、WAIT 秒在 `[query_time, answer_time)`。不确定秒与监督秒互斥。人工或模型看帧负责判定事实、指代和因果性；单靠字段校验无法验收这些内容。

## 4. 展开为训练目标

同一题各时点使用相同问句。每行只向模型提供问句、提问秒、当前秒以及截至当前秒可检索的画面。证据窗、原答案、触发条件和审核记录仅供构造目标与复核。

| 上例决策秒 | 训练目标 |
|---|---|
| 6 | `<WAIT> The brush is on the rack and neither hand is reaching for it.` |
| 7、8 | 各一条 `<WAIT>` |
| 9 | `<WAIT> A hand is reaching toward the brush, but the arm is hidden behind the rack.` |
| 10 | `<ANSWER> He picks it up with his right hand.` |

当前全量训练通过 `load_split → load_examples` 读取 `tasks.jsonl`、`samples.jsonl`、`video_map.json`。该加载器只接受裸 WAIT，且返回的训练行没有 WAIT 正文。十视频 overfit 加载器仅在提问秒拼上理由。接入这份标注时需要导出或扩展加载器，按 `(qa_id, current_time)` 把每个经核验的理由传入训练行的 `target`。`prepare_decision` 已支持显式 `target`。验收用上例走实际加载入口，核对得到 2 条带理由 WAIT、2 条裸 WAIT、1 条 ANSWER，未来字段均未进入提示。[全量加载器](../../endtoend/data.py) · [overfit 加载器](../../event_retrieval/overfit_data.py) · [训练目标入口](../../event_retrieval/train.py)

试点可先从 ActivityNet-QA train 抽 100 道原题、覆盖多个视频。以原题数为分母报告延迟、即时、待复核与舍弃数；对保留的延迟题抽看问点、中间 WAIT 理由及首个 ANSWER 的证据帧，记录“其实早已可答”“问句或理由泄露结果”“首次可答秒偏早或偏晚”的数量，再决定是否扩大到其他来源。
