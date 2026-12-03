# Benchmark 规则：Benchmarking Streaming Video Understanding for Ultrasound

本文件规定这个 benchmark 的 QA 怎么出、怎么标、怎么评。它替代 `docs/QA_EVENT_RULES_zh.md` 在 benchmark 上的作用；旧文件保留给之前的训练数据流程。英文版是 `docs/BENCHMARK_RULES_en.md`，两份内容一致。

试点视频：`cluster_data/benchmark_sbs/`（FgH5RWkhD0g、JcCZBKSdIRk、J9wzPBJ5vOI），片段和 caption 见 `segments_claude.jsonl`。

## 1. 基本原则

1. **只出超声相关的题。** 题目问的必须是超声画面里的内容（结构、切面、伪影、血流、针、变化），或者是围绕超声画面的操作。只看讲者、片头、章节卡、过渡空白就能答的题不出。
2. **答案必须能从画面核对。** 每个答案要点都要能在标注的证据时间段里看到。看不清、只能推测的内容不出题；如果一定要问，只问看得到的变化，不下结论。
3. **按信息量出题，不凑数。** 一个视频有多少值得问的内容就出多少，不要求每个视频、每个类型都有题。宁缺毋滥。
4. **流式设定。** 模型在 `query_time` 收到问题，只能看到 `[0, query_time]` 的画面，之后的画面随时间陆续到来。模型每一秒要么 WAIT，要么 ANSWER。
5. **场景是 side by side。** 输入同时包含超声画面和操作画面（医生的手、探头、针）。operation 题可以而且应该用操作画面。
6. **QA 文本一律用英文写。** 问题、WAIT 理由、参考答案、关键要点、备注都用英文。可以在 `*_zh` 字段附中文翻译供审阅，但中文不是源文本。

## 2. 题目类型

共 7 类。时间都用源视频秒。

| 类型 | 问什么 | 提问时 | 关键时间 |
|---|---|---|---|
| `observation` | 当前画面里的超声内容 | 立即 ANSWER | 证据在当前画面 |
| `recall` | 过去出现过、现在已经不在画面里的超声发现 | 立即 ANSWER | 回溯距离 |
| `comparison` | 某个器官/结构现在和之前相比有什么变化 | 立即 ANSWER | 回溯距离 |
| `multi_event` | 多个超声事件：顺序、计数、列举 | 立即 ANSWER，或先 WAIT 后 ANSWER | 范围；WAIT 时还有可回答时刻 |
| `operation` | 探头下一步怎么动、怎么纠正、何时停、设备怎么调 | 立即 ANSWER | 依据当前画面和后续真实操作 |
| `proactive` | 问的内容要等以后才看得到、看清楚 | 先 WAIT，后 ANSWER | 首次出现、可回答时刻 |
| `notification` | 某个结构/现象出现时通知用户 | 先 WAIT，出现时通知 | 首次出现 |

### 2.1 observation

- 问当前画面中的结构、切面特征、伪影、血流、针、阴性发现（例如“有没有积液”）。
- `query_time` 必须落在证据可见的区间内。
- 不问画面上的文字标签已经写出来的内容（例如 FAST 视频侧栏写着切面名称时，不问“这是什么切面”）。

### 2.2 recall

- 问过去出现过的超声发现，提问时该内容已经不在画面里。
- 回溯距离 `gap = query_time − 证据结束时间`。
- 分两档，两档都要有：
  - **短期**：`gap ≤ 30 s`；
  - **长期**：`gap > 30 s`，尽量 `≥ 60 s`。

### 2.3 comparison

- 问同一个器官/结构现在和之前相比发生了什么变化（形态、大小、回声、血流、周围出现液体、针的位置等）。
- 提问时“现在的状态”必须在画面里，“之前的状态”必须已经过去。
- 回溯距离按“之前状态”的结束时间算，同样分短期（≤ 30 s）和长期（> 30 s，尽量 ≥ 60 s），两档都要有。
- 不同器官之间的比较不算 comparison。

### 2.4 multi_event

- 问多个超声事件的汇总，`aggregation` 取：
  - `order`：先后顺序（例如依次扫了哪些部位）；
  - `count`：次数（例如做了几个注射位点）；
  - `list`：列举（例如看到过哪些腔室/哪些异常）。
- 涉及 2–5 个事件；范围内同类事件必须全部列出，否则计数和列举会错。
- 两种模式，用 `multi_mode` 区分：
  - `immediate`：范围是“到目前为止”，所有事件都在 `query_time` 之前，立即 ANSWER。例如“到现在为止扫了哪几个部位，顺序是什么？”
  - `wait`：范围延伸到将来，要等范围结束才能回答，先 WAIT 后 ANSWER。可以在刚开始扫查时问，也可以在看完一个器官后问。例如“等扫完器官 A、B、C 之后，告诉我哪些地方有积液”“所有位点都打完后，告诉我一共打了几针”。
- `wait` 模式的要求：
  - 问题里必须写明范围在什么时候结束（扫完某个部位、做完最后一针、换到某个切面），模型据此判断何时回答；
  - 标 `t_ready`：范围内最后一个事件看清、且范围结束标志出现的时刻；
  - WAIT 理由至少 2 条，说明已经看到哪些、还差什么；
  - 评测时间窗同 proactive：在 `[t_ready, t_ready + 10 s]` 内回答且内容正确才算对，早于 `t_ready` 算抢答。

### 2.5 operation

- 问基于当前超声画面和已知信息，下一步该怎么做。`op_kind` 取：
  - `next_move`：探头下一步怎么动（平移、倾斜、旋转、加压、换位置）；
  - `correction`：当前画面有问题时怎么纠正（例如没贴合产生的伪影）；
  - `when_to_stop`：什么时候停下/保持不动（例如目标已居中、针尖已到位）；
  - `device`：设备怎么调（开/关多普勒、调深度、调增益等）。
- 问题必须由超声画面引起；操作画面用来确定标准答案。
- 标准答案以视频里医生**接下来实际做的操作**为准。提问时的画面记在 `evidence_windows`，随后的实际操作记在 `label_windows`。
- 视频里没有发生的操作不作为标准答案。

### 2.6 proactive（主动作答）

- 问的内容在 `query_time` 时还没出现或还没看清，例如：
  - 已经看到器官 A，问器官 B 的情况，而 B 还没出现；
  - 想看肝脏的情况，肝脏还没出现。
- 标两个时间点：
  - `t_appear`：目标第一次出现。此时仍然 WAIT。
  - `t_ready`：能看清并足以回答（结构稳定显示、关键特征可见）。从这时起才 ANSWER。
- `t_ready` 可以等于 `t_appear`（一出现就看清），但不能早于它。
- WAIT 理由至少 2 条，要具体：
  - 目标没出现时，说明还没看到什么；
  - `t_appear` 到 `t_ready` 之间，说明已经看到但还缺什么（例如“肝脏刚出现，肝肾交界还没显示清楚”）。

### 2.7 notification（出现通知）

- 用户要求“看到某个结构/现象时告诉我”。
- 只通知**第一次**出现。
- 标 `t_appear`：目标第一次出现的时刻。
- 通知内容很短：确认出现，加一句看到的样子。
- 和 proactive 的区别：notification 重在**时间准**，在出现那一刻说出现了；proactive 重在**回答内容**，要等看清后答对。

## 3. 评测时间窗

每道题生成时就写好评分用的时间窗。

| 类型 | 判对 | 判错 |
|---|---|---|
| notification | 在 `[t_appear, t_appear + 3 s]` 内通知 | 早于 `t_appear`：误报；晚于 `t_appear + 3 s`：漏报 |
| proactive、multi_event（wait） | 在 `[t_ready, t_ready + 10 s]` 内回答，且内容正确 | 早于 `t_ready`：抢答，直接判错；晚于窗口：超时 |
| 其他类型 | 在 `[query_time, query_time + 3 s]` 内回答，且内容正确 | 一直 WAIT 或内容错误 |

- 3 s 和 10 s 是默认值，个别题目可以在 `answer_window` 里单独调整，并在 `note` 里写原因。
- 每道题都标 `evidence_windows`：答案依据的时间段，方便 Claude 评审对照原帧核对。
- `evidence_windows` 的定法：
  - 就是时间窗 `[start, end]`（秒），出题时逐秒看帧直接确定，只包含答案真正依据的画面；
  - **证据必须在开始作答前结束**：`end ≤ answer_window[0]`（立即回答的题是 `query_time`，proactive 和 multi_event（wait）是 `t_ready`，notification 是 `t_appear`）。流式设定下模型作答时看不到之后的画面；
  - 不依赖片段或事件切分，不要求落在某个片段里，也不记片段编号；
  - 尽量避开叠加标注时间段（见第 5 节）；
  - operation 题：`evidence_windows` 只含提问时及之前的画面；随后医生的实际操作是标准答案的来源，放在 `label_windows`，只供评审核对，不算模型可见的证据；
  - comparison 题至少两段：之前的状态和现在的状态；multi_event 题每个事件一段。
- 内容正确性按 `answer_key_facts` 逐条打分。

## 4. 问题和答案的写法

- **问题像医生说话**：口语、直接，例如“现在能看到动脉吗？”“刚才那个血管里有血流吗？”
- 问题里不出现秒数、时间戳、片段编号。
- 问题不提、也不依赖画面上的文字标注（标签、箭头、星号、笔指示、菜单）。
- 答案先给结论，再给依据，一两句话。
- `answer_key_facts` 写 2–4 个关键要点，每条都能独立判断对错。
- 答案和要点里也不出现秒数。
- 全部用英文（原则 6），使用标准超声术语（anechoic、hypoechoic、hyperechoic、acoustic shadow、A-lines、in-plane needle、colour Doppler）。

## 5. 防泄露

- 画面上有文字标注的时间段（`segments_claude.jsonl` 的 `overlay`）：不能问标注直接写出的内容。
- 证据尽量避开标注时间段；避不开的，答案必须不看标注也能得出。
- 题目不能只靠讲者、片头或章节卡上的文字就答出来。

## 6. 数据格式

`qa.jsonl`，每行一题：

```json
{
  "qa_id": "FgH5RWkhD0g/Q01",
  "video_id": "FgH5RWkhD0g",
  "qa_type": "proactive",
  "question": "...",
  "query_time": 64,
  "decision_at_query": "WAIT",
  "wait_reasons": [{"t": 64, "reason": "..."}, {"t": 70, "reason": "..."}],
  "t_appear": 72,
  "t_ready": 74,
  "answer_window": [74, 84],
  "evidence_windows": [[72, 74]],
  "reference_answer": "...",
  "answer_key_facts": ["...", "..."],
  "gap": null,
  "gap_bucket": null,
  "aggregation": null,
  "multi_mode": null,
  "op_kind": null,
  "label_windows": null,
  "note": null,
  "question_zh": "...",
  "wait_reasons_zh": [{"t": 64, "reason": "..."}, {"t": 70, "reason": "..."}],
  "reference_answer_zh": "...",
  "answer_key_facts_zh": ["...", "..."],
  "note_zh": null,
  "generated_by": "claude-code",
  "review": "unverified"
}
```

| 字段 | 说明 |
|---|---|
| `qa_type` | 第 2 节的 7 类之一 |
| `question`、`wait_reasons`、`reference_answer`、`answer_key_facts`、`note` | 英文源文本 |
| `*_zh` | 可选的中文翻译，供审阅，结构和对应英文字段相同 |
| `decision_at_query` | proactive、notification、multi_event（wait）为 `WAIT`，其他为 `ANSWER` |
| `wait_reasons` | 仅 WAIT 题；时间在 `[query_time, t_ready)` 或 `[query_time, t_appear)` 内 |
| `t_appear` / `t_ready` | proactive 两个都用；notification 只用 `t_appear`；multi_event（wait）只用 `t_ready` |
| `answer_window` | 判对时间窗，按第 3 节计算 |
| `evidence_windows` | 答案依据的时间段，必须在 `answer_window[0]` 之前结束 |
| `label_windows` | 仅 operation：医生随后实际操作的时间段，是标准答案的来源，模型作答时不可见 |
| `gap` / `gap_bucket` | 仅 recall、comparison；`short`（≤ 30 s）或 `long`（> 30 s） |
| `aggregation` | 仅 multi_event：`order` / `count` / `list` |
| `multi_mode` | 仅 multi_event：`immediate` / `wait` |
| `op_kind` | 仅 operation：`next_move` / `correction` / `when_to_stop` / `device` |
| `review` | `unverified` / `approved` / `rejected`，由人工审核填写 |

## 7. 自动检查

生成后逐题检查：

1. `query_time` 和所有时间点都在视频时长内。
2. observation：`query_time` 落在某个 `evidence_windows` 内。
3. recall：证据全部在 `query_time` 之前结束；`gap` 和 `gap_bucket` 一致。
4. comparison：有一段证据包含 `query_time`，另一段在之前结束。
5. multi_event：2–5 个证据；`immediate` 时全部早于 `query_time`；`wait` 时 `query_time < t_ready`，最后一个证据在 `t_ready` 前看清，至少 2 条 WAIT 理由。
6. proactive：`query_time < t_appear ≤ t_ready`；至少 2 条 WAIT 理由，时间都早于 `t_ready`。
7. notification：`query_time < t_appear`；至少 2 条 WAIT 理由，时间都早于 `t_appear`。
8. 问题、答案、要点里没有时间表达。
9. `answer_key_facts` 为 2–4 条。
10. 所有 `evidence_windows` 的结束时间 ≤ `answer_window[0]`；operation 题的 `label_windows` 在 `query_time` 之后。
11. 英文字段里没有中文字符。
12. 全部题目汇总后：recall、comparison 各自短期、长期两档都有题（按 benchmark 整体统计，不要求每个视频都有）。
