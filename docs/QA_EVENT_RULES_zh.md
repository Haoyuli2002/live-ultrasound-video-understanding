# QA v4：事件优先的流式超声 QA 生成规则与数据格式

2026-11-29 · 本文定义的数据集称为 **QA v4**，用于新建的流式超声视频理解 benchmark。旧版 Stage3 QA 和 [QA v3（11 字段）](archive/QA_GENERATION_RULES_zh.md) 保留原样，不按本文改写。

## 0. 目标与原则

QA v4 测流式超声视频理解的三种能力：识别当前画面、判断证据何时足够，以及从长历史中找回并比较超声发现。原则如下：

1. **先有事件，再有问题。** 先把视频整理成带时间边界和语义标签的事件，再从事件派生 QA。题型比例由视频内容决定，不按视频分配配额。
2. **每道题都必须是超声视频理解。** 判断标准：把超声画面遮掉之后，这道题就答不出来。
3. **问句和答案里不写具体时间。** 下游使用者不会问"第 10 秒发生了什么"，只会问"之前某个组织长什么样"。历史内容用描述指代，例如"加压前的那个短轴切面"。
4. **全流程由 Claude Code 执行。** 机械字段由脚本生成；片段打标、事件整理和 QA 撰写由 Claude 读取抽帧完成，不调用外部 LLM API。每条记录都保留看过的帧，便于追溯。
5. **训练集与测试集分开要求。** 训练集可以只有 Claude 单一来源的标注；测试集需要人工复核，审核级别如实记录在 `verified` 字段。

## 1. 总流程

| 步骤 | 产出 | 执行方式 |
|---|---|---|
| 1. 视频登记 | `videos.jsonl` | 脚本读取 ffprobe、哈希和 yt-dlp 元数据；Claude 看抽帧判断解剖部位和临床场景；人工确认许可证 |
| 2. 自动切分 | `segments.jsonl`（仅边界） | 复用 `event_retrieval` 的视觉切分 |
| 3. 片段打标 | `segments.jsonl`（补全标签） | Claude 看每段的抽帧，写出这段是关于什么的 |
| 4. 事件整理 | `events.jsonl` | Claude 合并、拆分片段，再看逐秒帧精修边界 |
| 5. 派生 QA | `qa.jsonl` | Claude 按事件抽取 1 fps 帧查看，再按第 3、4 节撰写 |
| 6. 自动校验 | 校验报告和派生字段 | 脚本 |
| 7. 测试集复核 | `annotations`、`adjudicated`、`verified` | 人工，至少一人有临床背景 |

## 2. 步骤详解

### 2.1 视频登记

- **脚本生成**：`video_id`、`source`（频道、URL、许可证）、`source_sha256`、`fps`、`duration`。所有时间统一使用源视频 PTS 秒数（`time_base = source_pts_seconds`）。
- **Claude 判断**：`anatomy` 和 `clinical_context`，依据抽帧，以及标题、简介和讲解语音。
- **数据划分**：按频道分组，同一频道不能同时出现在训练集和测试集。
- **人工确认**：许可证是否允许公开发布标注和视频 ID。
- **出题资格**：视频不删除，只标记。完成片段打标后，脚本计算原始超声含量；满足以下全部条件时 `qa_eligible = true`，否则为 false，并填写 `exclusion_reason` 和 `exclusion_note`：
  - `native_us_seconds` ≥ 120；
  - `longest_native_us_run` ≥ 30。

  `native_us_ratio` 只作统计量记录，不参与判定：讲座类视频 PPT 多、占比低，但其中的连续扫查段可能质量很好，而出题本来就只在原始超声区间内进行。

  门槛为暂定值，在全部视频的统计分布出来后校准。`qa_eligible = false` 的视频不进入第 4、5 步；`qa_eligible = true` 的视频也只在 `native_us` 区间内出题。被排除的视频保留在数据集中，可用于预训练、检索或遮字后重新出题，论文中按原因报告排除数量。

### 2.2 自动切分

在整段视频上运行 `event_retrieval/segment.py` 的切分：1 fps，256×256，冻结的 Qwen3.5-2B 视觉特征，余弦距离阈值 0.02，连续两次超过阈值、且最短 3 秒时确认边界。区间为左闭右开。

标注阶段可以使用完整视频，不要求因果切分。**切分结果只作为候选单元**，事件边界以第 2.4 步看帧后的结果为准。原因有两点：自动切分既有过碎的片段，也有没切开的长片段，而且部分边界来自切镜而非临床变化；另外，事件边界直接沿用模型切分的话，用它评估检索就会循环论证。

### 2.3 片段打标

每个片段抽取起点、中点和终点三帧；片段长于 20 秒时，每 10 秒补一帧，拼成一张网格图。Claude 逐段填写：

| 字段 | 含义 |
|---|---|
| `content_kind` | `native_us`（原始超声）、`us_with_overlay`（超声上叠加了标注或字幕）、`operator_view`（手和探头的外部镜头）、`presenter`、`slide`、`diagram`、`other` |
| `anatomy` | 可辨认的解剖结构；无法可靠命名时留空，在 `findings` 里描述可见特征 |
| `view` | 可辨认的切面，例如 `PLAX`、`apical 4-chamber`、`IJV short axis` |
| `findings` | 图像特征：回声、声影、伪影、液性暗区、形态 |
| `doppler` | `none`、`color`、`power`、`spectral`；有血流信号时说明颜色分布 |
| `instrument` | 针、导丝等器械，以及它们与目标的关系 |
| `probe_action` | 在 `operator_view` 或讲解中可以确认的探头动作 |
| `caption` | 一句英文概括这段在讲什么 |
| `uncertain` | 拿不准的地方 |

`content_kind` 为 `native_us` 或 `us_with_overlay` 的片段合起来，就是有效超声区间 `valid_us_intervals`。`us_with_overlay` 片段同时记入 `text_overlay_intervals`，`operator_view` 片段记入 `operator_view_intervals`。

### 2.4 事件整理

**合并与拆分**
- 相邻片段只是同一切面的轻微抖动时，合并为一个事件。
- 一个长片段内出现了临床上有意义的变化时，拆开。例如同一切面里打开了彩色多普勒、加压后静脉塌陷、针尖进入目标。
- 切镜、讲者画面和 PPT 不形成事件。`operator_view` 片段只形成 `probe_action` 事件。

**事件类型**使用受控词表：`structure_appear`、`structure_disappear`、`view_change`、`doppler_on`、`doppler_off`、`needle_at_target`、`compression_collapse`、`artifact_appear`、`finding_change`、`probe_action`。需要新增类型时，先在本文登记。

**精修边界**：在候选边界前后各 5 秒内看逐秒帧；快速变化处（针尖、加压塌陷）再看更高帧率的帧，然后确定：

| 时间点 | 含义 | 是否必填 |
|---|---|---|
| `t_start` | 画面开始变化，但还不能确定 | 可选，只在有明显渐变时填写 |
| `t_clear` | 证据明确，可以判断 | 必填 |
| `t_end` | 状态结束，例如切面被换走、结构消失 | 必填 |

同时确定 `evidence_windows`：能支持判断的最短画面片段，通常是 `t_clear` 前后几秒。

**指代短语**：每个事件写一个 `reference_phrase`，即以后提到这个事件时使用的英文短语，例如 `the short-axis view before compression`。它在被引用的时刻必须只对应一个事件。

### 2.5 派生 QA：按事件抽帧查看

每道题都先确定依据哪些事件，再按 1 fps 抽出相关帧查看，最后撰写。抽帧范围要比事件本身稍宽：

| 题型 | 要看的帧（以事件 E1 = 10–20 秒为例） |
|---|---|
| `observation` | 事件内的帧（10–20 秒）；问句只依据提问时刻之前的帧 |
| `delayed_trigger` | 从提问时刻到事件结束（如 0–20 秒），以便写出等待期间缺什么 |
| `recall` | 被回忆事件的帧，加上提问时刻附近几帧，确认指代在提问时唯一 |
| `comparison`、`multi_event` | 每个引用事件各自的帧 |
| `operation` | 动作前后的超声帧，以及外部镜头的帧 |
| `unanswerable` | 从提问时刻到 `review_horizon` 的帧 |
| 所有题型 | 触发边界前后再多看 3–5 秒 |

事件长于 60 秒时，先看降采样的网格图粗定位，再在关键位置看逐秒帧。看过的帧记入 `provenance`。

`event_ids` 只列答案所依赖的事件，**不是**提问前的全部事件。主动题（提问时先 WAIT 的题）的触发事件，是 `event_ids` 中在提问时刻尚未出现的那一个（`t_clear > query_time`），不另设字段标注。

### 2.6 自动校验

校验脚本检查下列条件，不合格的记录退回重写：

1. 除 `probe_action` 外，所有事件都落在 `valid_us_intervals` 内。
2. `t_start ≤ t_clear ≤ t_end`；`stream_start ≤ query_time`。
3. 各题型的时间关系符合第 3 节。
4. 主动题的 `event_ids` 中恰好有一个事件满足 `t_clear > query_time`；其余题型引用的事件在提问时刻都已出现。例外：`operation` 题的 `next_action`、`correction` 可以引用提问之后的探头动作及其结果事件，它们是答案的依据。
5. 所有 `wait_reasons[].t` 都早于 `answer_window[0]`；`unanswerable` 题的不晚于 `review_horizon`。
6. `comparison` 引用两个不同的事件，且触发事件不与任何 `delayed_trigger` 题重复。
7. 同一事件在同一题型中只出现一次；同一对事件在 `comparison` 中只出现一次。
8. `question`、`reference_answer`、`answer_key_facts`、`wait_reasons`、`trigger_criterion` 中没有具体时间。匹配规则："数字 + 秒、分钟、s、sec、min"，以及 `mm:ss` 格式。
9. `multi_event` 题：`scope` 内同类事件全部列入 `event_ids`，且不超过 5 个（超过的归入压力测试）。

脚本同时计算派生字段，见 5.4 节。

### 2.7 测试集复核

- 两人独立标注 `answer_window` 和答案，其中一人有超声或影像临床背景。
- 报告一致性：时间用中位绝对差，答案正确性用 Cohen's κ。分歧由第三人裁定。
- 只经 Claude 标注的测试题标记为 `verified: single`，不按已复核报告。

## 3. QA 类型

| 题型 | 考什么 | 提问时 | 时间要求 | 事件数 | 目标占比 |
|---|---|---|---|---|---|
| `observation` | 识别当前画面中的结构、切面、伪影、血流 | ANSWER | `query_time ∈ [t_clear, t_end]` | 1 | 20–25% |
| `delayed_trigger` | 判断证据何时足够，并说明在等什么 | WAIT → ANSWER | `query_time < answer_window[0]` | 1 | 20–25% |
| `recall` | 从历史中找回过去的超声发现 | ANSWER | `query_time > t_end` | 1 | 15% |
| `comparison` | 比较两个不同事件的超声表现 | 两个都已出现时 ANSWER；还缺第二个时 WAIT | 先 WAIT 时同 `delayed_trigger` | 2 | 10–15% |
| `multi_event` | 计数、顺序、汇总、趋势（`aggregation`） | ANSWER | 所有事件都在 `scope` 内，并在提问时已出现 | 2–5 | 5–10% |
| `operation` | 探头下一步怎么动、怎么纠正、何时停、设备怎么调（`op_kind`） | ANSWER；`stop_signal` 为 WAIT → ANSWER | 答案与视频中实际的操作和切面变化一致 | 1–3 | 10–15% |
| `unanswerable` | 证据始终不出现时，能否一直不乱答 | 一直 WAIT | 到 `review_horizon` 都不满足 `trigger_criterion` | 0 | 5–10% |

- 占比是目标范围，以视频实际内容为准。先 WAIT 的题（`delayed_trigger`、先 WAIT 的 `comparison`、`stop_signal`、`unanswerable`）合计至少占 30%。
- `recall` 的回忆间隔分三档：小于 1 分钟、1–5 分钟、超过 5 分钟，三档都要有。
- `multi_event` 在主测试集中最多引用 5 个事件，因为模型检索只取 Top-5；超过 5 个的单独列为压力测试。

**比较题的两种情况**（以心脏视频为例：E05 为短轴切面，E09 为之后出现的心尖切面）
- 在 E09 显示期间提问，"Compare the shape of the ventricular cavity in this view with how it looked in the earlier cross-sectional view."，即时 ANSWER，测检索加比较。
- 在 E05 显示期间提问，"When the ventricle is shown along its length, compare its shape with the current cross-section."，先 WAIT，到 E09 出现再 ANSWER，测时机加比较。这道题占用了 E09 的触发角色，因此 E09 不再出 `delayed_trigger` 题。

## 4. 撰写规则

### 4.1 内容范围

| 允许 | 例子 |
|---|---|
| 解剖识别 | 器官、血管、神经、心腔、骨性标志 |
| 切面识别 | 短轴与长轴、心尖四腔、肋间切面 |
| 图像特征与伪影 | 回声强弱、声影、A 线和 B 线、混响、后方增强 |
| 多普勒 | 有无血流、颜色分布、方向 |
| 动态发现 | 加压塌陷、心腔收缩、肺滑动、管腔张开或闭合 |
| 操作相关 | 针尖或导丝的位置、探头动作与切面变化、设备设置的效果 |

**排除**
- 剪辑事件：画中画小窗出现或消失、切镜、切到 PPT。
- 非超声内容：讲者、体表、示意图、PPT 上的文字。
- 只靠画面文字就能答的题：字幕、箭头标签、测量数值直接给出了答案。
- 只靠常识就能答的题。
- 与视频中实际操作不一致的操作题。

### 4.2 问句

- 用英文，只依据 `query_time` 之前可见的画面撰写，不泄露未来的答案。
- 不写具体时间。历史内容用解剖、切面、操作、顺序或模糊的相对时间指代，例如 earlier、at the start、before compression、the previous view。
- 引用历史时优先使用事件的 `reference_phrase`，并确认它在提问时刻只对应一个事件。
- 措辞自然多样，避免模板句式（如 "Recall the ultrasound frame at…"、"Notify me when…"）。

### 4.3 WAIT 理由与触发条件

- 每道先 WAIT 的题写 2–3 个时点的理由：提问时、等待中段、触发前一秒附近。`unanswerable` 题至少写提问时和 `review_horizon` 附近两个时点。
- 每条理由都要说清当前缺什么证据，例如 "the long axis of the ventricle is not shown yet"，不能只写"证据不足"。
- 理由只依据该时刻之前的画面。
- `trigger_criterion` 写画面怎样变化才算可以回答，必须能从画面上判定。

### 4.4 答案

- `reference_answer` 是完整的英文答案。
- `answer_key_facts` 把答案拆成评分时必须包含的要点，供 Judge 逐条核对。例如比较题拆成 `["earlier: round cavity", "now: elongated cavity", "narrow end toward the sector tip"]`。
- 能可靠辨认的解剖名称要写出来；无法可靠命名时，描述可见特征。
- 比较题分别描述两个事件；`multi_event` 题的关键事实与事件一一对应。
- 操作题优先使用以图像为参照的方向，例如"让血管移向屏幕中央"；只有讲解明确说出解剖方向时，才写解剖方向。撰写时参考讲解、外部镜头和前后切面，不凭常识编写动作。

### 4.5 证据与 event window

一道题的证据由两部分组成，都能从现有字段得到，不另设字段：

1. **答案证据**：`event_ids` 所引用事件的 `evidence_windows`。
2. **等待证据**：从 `query_time` 到触发之前这段画面里缺少某种东西。主动题用 `wait_reasons` 的各个时刻说明；`unanswerable` 题对应 `[query_time, review_horizon]` 整段。

主动题输出 `event_window`，表示触发事件在视频中出现的时间段。它和 `answer_window` 都由脚本根据触发事件的时间计算，不手工填写，以免与事件表不一致：

```
event_window  = [t_start 或 t_clear, t_end]                触发事件出现到结束
answer_window = [t_start 或 (t_clear − 2), t_clear + 2]   可接受的首次回答区间
```

`event_window` 用于复核和检索评估，`answer_window` 用于时机评分。

## 5. 数据格式

每个发布版本一个目录，含 `videos.jsonl`、`segments.jsonl`、`events.jsonl`、`qa.jsonl`，每行一条记录。抽帧和网格图保存在 scratch 上，路径记在 `provenance` 中。所有时间字段都是源视频 PTS 秒数；自然语言字段中不出现时间。

### 5.1 videos.jsonl

| 字段 | 类型 | 来源 | 说明 |
|---|---|---|---|
| `video_id` | str | 脚本 | |
| `source` | obj | 脚本 | `{channel, url, license}` |
| `source_sha256` | str | 脚本 | |
| `time_base` | str | 脚本 | 固定为 `source_pts_seconds` |
| `fps`, `duration` | float | 脚本 | |
| `split` | enum | 脚本 | `train` / `test`，按频道划分 |
| `anatomy` | list[str] | Claude | |
| `clinical_context` | enum | Claude | 诊断扫查、穿刺引导、FAST 等 |
| `valid_us_intervals` | list[[s,e]] | 脚本 | 由片段的 `content_kind` 汇总 |
| `text_overlay_intervals` | list[[s,e]] | 脚本 | 同上 |
| `operator_view_intervals` | list[[s,e]] | 脚本 | 同上；用于撰写操作题 |
| `native_us_seconds` | float | 脚本 | 无文字的原始超声总秒数（`content_kind = native_us` 的区间之和） |
| `native_us_ratio` | float | 脚本 | `native_us_seconds / duration` |
| `longest_native_us_run` | float | 脚本 | 最长连续原始超声段的秒数 |
| `qa_eligible` | bool | 脚本 | 是否参与出题，判定见 2.1 |
| `exclusion_reason` | list[enum] | 脚本或 Claude | 不出题的原因：`text_overlay`、`little_ultrasound`、`distant_monitor`、`slides_only`、`presenter_only` |
| `exclusion_note` | obj | Claude | `{zh, en, details:[{t:[s,e], zh, en}]}`：说明及对应时间段 |

### 5.2 segments.jsonl

| 字段 | 类型 | 来源 | 说明 |
|---|---|---|---|
| `seg_id`, `video_id` | str | 脚本 | 如 `CW3TLabogko/S014` |
| `start`, `end` | float | 脚本 | 自动切分边界，左闭右开 |
| `content_kind`, `anatomy`, `view`, `findings`, `doppler`, `instrument`, `probe_action`, `caption`, `uncertain` | | Claude | 见 2.3 |
| `provenance` | obj | 脚本 | 切分配置、网格图路径 |

### 5.3 events.jsonl

| 字段 | 类型 | 必填 | 来源 | 说明 |
|---|---|---|---|---|
| `event_id`, `video_id` | str | ✓ | 脚本 | 如 `CW3TLabogko/E09` |
| `seg_ids` | list[str] | ✓ | Claude | 由哪些片段整理而来 |
| `event_type` | enum | ✓ | Claude | 见 2.4 |
| `description` | str | ✓ | Claude | 英文，有模糊过渡时一并说明 |
| `anatomy`, `view` | | | Claude | |
| `t_start` | float | | Claude | 可选 |
| `t_clear`, `t_end` | float | ✓ | Claude | |
| `evidence_windows` | list[[s,e]] | ✓ | Claude | 支持判断的最短证据窗 |
| `reference_phrase` | str | ✓ | Claude | 指代短语 |
| `action` | obj | `probe_action` 必填 | Claude | `{motion, direction, magnitude}`；`motion` 取 `slide` / `rotate` / `tilt` / `rock` / `compress` / `hold` |
| `result_event_id` | str | | Claude | 该动作产生的结果事件 |
| `provenance` | obj | ✓ | Claude | 精修边界时看过的帧 |

### 5.4 qa.jsonl

**由 Claude 撰写**

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `qa_type` | enum | ✓ | 见第 3 节 |
| `aggregation` | enum | `multi_event` | `count` / `order` / `summary` / `trend` |
| `op_kind` | enum | `operation` | `next_action` / `correction` / `stop_signal` / `setting` |
| `event_ids` | list[str] | ✓ | 答案依赖的事件；`unanswerable` 为空 |
| `scope` | [s,e] | `multi_event` | 题目统计覆盖的时间范围 |
| `question` | str | ✓ | 英文问题 |
| `query_time` | float | ✓ | 提问时刻 |
| `decision_at_query` | enum | ✓ | `WAIT` / `ANSWER` |
| `wait_reasons` | list[{t, reason}] | WAIT 时 | 见 4.3 |
| `trigger_criterion` | str | 先 WAIT 时 | 画面怎样变化才算可以回答 |
| `reference_answer` | str/null | ✓ | `unanswerable` 为 null |
| `answer_key_facts` | list[str] | ✓ | 见 4.4；`unanswerable` 为空 |
| `review_horizon` | float | ✓ | Claude 核查画面到了哪一秒；在此之前触发条件是否满足已经确认 |
| `provenance` | obj | ✓ | 撰写这道题时看过的帧：事件内帧、提问前帧、边界附近帧 |

**由脚本生成或计算**

| 字段 | 说明 |
|---|---|
| `qa_id`, `video_id` | 如 `CW3TLabogko/Q012` |
| `stream_start` | 模型从哪一秒开始接收视频，默认 0；保证所有模型按同一起点回放 |
| `event_window` | 主动题触发事件的 `[t_start 或 t_clear, t_end]`，其余为 null |
| `answer_window` | 主动题见 4.5；即时题为 `[query_time, query_time]`；`unanswerable` 为 null |
| `earliest_valid_time` | 等于 `answer_window[0]`，早于它回答算抢答 |
| `delay` | `answer_window[0] − query_time`，即提问后要等多久；即时题为 0 |
| `recall_gap` | 仅 `recall`：`query_time − t_end`，即事件结束后多久才提问 |
| `recall_gap_bin` | `recall_gap` 分档：`<1min` / `1–5min` / `>5min` |
| `replay_end` | 评测回放截止时刻：`answer_window[1] + 30` 与 `review_horizon` 中较大者 |
| `leakage_check` | `{text_only_correct, overlay_dependent}`：只给文本能否答对，答案是否依赖画面文字。任一为真即退回重写 |
| `generated_by` | 固定为 `claude-code` |

**由人工填写（测试集）**

| 字段 | 说明 |
|---|---|
| `annotations` | 每位标注者独立给出的答案时刻、答案和是否同意 |
| `adjudicated` | 是否经过第三人裁定 |
| `verified` | `unverified` / `single` / `double`；Claude 生成时先填 `unverified` |

### 5.5 示例

```json
{
  "qa_id": "CW3TLabogko/Q012",
  "video_id": "CW3TLabogko",
  "qa_type": "comparison",
  "event_ids": ["CW3TLabogko/E05", "CW3TLabogko/E09"],
  "question": "When the ventricle is shown along its length, compare its shape with the current cross-section.",
  "query_time": 180,
  "stream_start": 0,
  "decision_at_query": "WAIT",
  "wait_reasons": [
    {"t": 180, "reason": "Only the short-axis ring is visible; no view shows the cavity along its length."},
    {"t": 196, "reason": "The probe is rotating and the cavity is stretching, but its tapering end is not visible yet."}
  ],
  "trigger_criterion": "An apical view shows the cavity along its length with a tapering end.",
  "reference_answer": "The cross-section was roughly round inside a ring of muscle; the long-axis view shows an elongated cavity tapering toward the sector tip.",
  "answer_key_facts": ["cross-section: round cavity", "long axis: elongated cavity", "tapers toward the sector tip"],
  "review_horizon": 210,
  "event_window": [203, 240],
  "answer_window": [201, 205],
  "earliest_valid_time": 201,
  "delay": 21,
  "replay_end": 235,
  "generated_by": "claude-code",
  "verified": "unverified"
}
```

示例中的时间和措辞仅用于说明格式，不是真实标注。

## 6. 评测口径

- **准时**：首次 ANSWER 落在 `answer_window` 内。
- **提前**：首次 ANSWER 早于 `earliest_valid_time`。
- **迟答**：晚于 `answer_window[1]`，但不晚于 `replay_end`。
- **未回答**：到 `replay_end` 仍未回答。`unanswerable` 题则以到 `review_horizon` 都没有回答为正确。
- **内容**：Judge 按 `answer_key_facts` 打 0–3 分，并抽取子集做人工评分以校准。
- **检索**（`recall`、`comparison`、`multi_event`）：模型检索到的历史片段是否覆盖引用事件的 `evidence_windows`。
- **分组报告**：按题型、解剖部位、`delay`、`recall_gap_bin` 分组，置信区间按视频做 bootstrap。

## 7. 待定事项

- `t_start` 是否保留，看试点结果再定。
- `answer_window` 的容差暂定为 ±2 秒，试点后根据边界的可判定程度调整。
- 各题型占比在试点后校准。
- 试点视频：2–3 个未用于 overfit 的视频，覆盖心脏、血管穿刺和肺；其中至少一个有讲解和外部镜头，用于试做操作题。
