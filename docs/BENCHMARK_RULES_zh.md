# Benchmark 规则：Benchmarking Streaming Video Understanding for Ultrasound

本文件规定这个 benchmark 的 QA 怎么出、怎么标、怎么评。它替代 `docs/QA_EVENT_RULES_zh.md` 在 benchmark 上的作用；旧文件保留给之前的训练数据流程。英文版是 `docs/BENCHMARK_RULES_en.md`，两份内容一致。

试点视频：`cluster_data/benchmark_sbs/`（FgH5RWkhD0g、JcCZBKSdIRk、J9wzPBJ5vOI），片段和 caption 见 `segments_claude.jsonl`。

## 1. 基本原则

1. **只出超声相关的题。** 题目问的必须是超声画面里的内容（结构、切面、伪影、血流、针、变化），或者是围绕超声画面的操作。只看讲者、片头、章节卡、过渡空白就能答的题不出。
2. **答案必须能从画面核对。** 每个答案要点都要能在标注的证据时间段里看到。看不清、只能推测的内容不出题；如果一定要问，只问看得到的变化，不下结论。
3. **尽量七类都有、每类 3 道以上，但不凑数。** 每个视频都尽量出齐七种题型，每种最好 3 道及以上。某类信息量不够时就少出或不出，并在 `videos.jsonl` 该视频的 `qa_coverage` 里记下：凡不足 3 道的类型写 `{类型: {"n": 题数, "reason": 不足的原因}}`。宁缺毋滥。
4. **流式设定。** 模型在 `query_time` 收到问题，只能看到 `[0, query_time]` 的画面，之后的画面随时间陆续到来。模型每一秒要么 WAIT，要么 ANSWER。
5. **场景是 side by side。** 输入同时包含超声画面和操作画面（医生的手、探头、针）。operation 题可以而且应该用操作画面。
6. **QA 文本一律用英文写。** 问题、WAIT 理由、参考答案、关键要点、备注都用英文。可以在 `*_zh` 字段附中文翻译供审阅，但中文不是源文本。
7. **所有时间都是模型采样序列上的决策秒。** 模型按 1 fps 取帧：在整数秒 `t` 收到源视频中 PTS ≤ `t` 的最后一帧（`event_retrieval/replay.py`）。标注时看同一组帧：`frames/{video_id}/{t:05d}.jpg` 就是模型在第 `t` 秒收到的画面，`manifest.jsonl` 记录每张图的决策秒、源帧号和实际 PTS（`tools/extract_aligned_frames.py`）。所有时间字段（`query_time`、`t_appear`、`t_ready`、WAIT 时间、证据窗、标注依据窗、判对窗）都按这组帧读取。不要统一平移固定秒数，每个时间以模型实际看到的画面为准。

8. **语音只作出题辅助，不作证据。** 2026-12-10 起出题的视频，先转写讲解语音（`tools/asr_transcribe.py`，faster-whisper large-v3；输出 `asr/<video_id>.json`，分段和逐词时间都按源视频时钟）。出题时转写与画面一起看，用来定位事件、确认结构名称、理解操作者在做什么和为什么。被测模型只收到画面、没有声音，所以每条关键要点仍必须能在画面上看到（原则 2）：只有讲解提到、画面上看不出的内容不出题；转写中的时间要先换算成决策秒再使用。烧录在画面上的字幕仍按屏幕文字处理（第 5 节）。此前已完成的视频不重新出题。

## 2. 题目类型

分 4 个大类（2026-12-14 统一；原来的第 3 类“感知与记忆问答”拆成两类）；每个大类下有 1 个或多个子类型，共 7 个子类型。时间都用源视频秒。

| 大类 | 模型要做什么 | 子类型 | 题数（2026-12-14） |
|---|---|---|---|
| 1. 主动问答（Proactive QA） | 提问时还答不了，要等到画面出现答案再主动作答 | `proactive`；需要等待的 `multi_event` | 139 + 27 = 166 |
| 2. 主动交互（Proactive Interaction） | 目标第一次出现时主动提醒 | `notification` | 204 |
| 3. 当前画面感知（Current-view Perception） | 提问时就回答，靠当前画面 | `observation`、`operation` | 262 + 132 = 394 |
| 4. 记忆问答（Memory QA） | 提问时就回答，靠之前看过的内容 | `recall`、`comparison`；立即作答的 `multi_event` | 174 + 158 + 106 = 438 |

`multi_event` 按作答方式归入第 1 或第 4 类（`decision_at_query` 为 WAIT 或 ANSWER）。器官检查（第 8 节）是单独的任务线，不属于这 4 类。

作答方式只用一套叫法。**Reactive** 题在提问时就要回答（`decision_at_query` 为 ANSWER）：当前画面感知和记忆问答，共 832 道。**Proactive** 题需要先等待（`decision_at_query` 为 WAIT）：主动问答和主动交互，共 370 道。

7 个子类型：

| 大类 | 子类型 | 问什么 | 提问时 | 关键时间 |
|---|---|---|---|---|
| 1 | `proactive` | 问的内容要等以后才看得到、看清楚 | 先 WAIT，后 ANSWER | 首次出现、可回答时刻 |
| 1 / 4 | `multi_event` | 多个超声事件：顺序、计数、列举 | 立即 ANSWER，或先 WAIT 后 ANSWER | 范围；WAIT 时还有可回答时刻 |
| 2 | `notification` | 某个结构/现象出现时通知用户 | 先 WAIT，出现时通知 | 首次出现 |
| 3 | `observation` | 当前画面里的超声内容 | 立即 ANSWER | 证据在当前画面 |
| 4 | `recall` | 过去出现过、现在已经不在画面里的超声发现 | 立即 ANSWER | 回溯距离 |
| 4 | `comparison` | 某个器官/结构现在和之前相比有什么变化 | 立即 ANSWER | 回溯距离 |
| 3 | `operation` | 探头下一步怎么动、怎么纠正、何时停、设备怎么调 | 立即 ANSWER | 依据当前画面和后续真实操作 |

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
  - WAIT 理由至少 1 条（2026-12-10 起；之前是 2 条），说明已经看到哪些、还差什么；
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
  - `t_appear`：采样序列中第一次看见目标的决策秒。此时仍然 WAIT。
  - `t_ready`：采样序列中第一次有足够证据回答的决策秒（结构稳定显示、关键特征可见）。从这时起才 ANSWER。
  - 如需记录原视频中亚秒级的出现时间，单独存为 `t_appear_source_pts`、`t_ready_source_pts`，不替代决策秒。
- `t_ready` 可以等于 `t_appear`（一出现就看清），但不能早于它。
- WAIT 理由至少 1 条（2026-12-10 起；之前是 2 条），要具体：
  - 目标没出现时，说明还没看到什么；
  - `t_appear` 到 `t_ready` 之间，说明已经看到但还缺什么（例如“肝脏刚出现，肝肾交界还没显示清楚”）。

### 2.7 notification（出现通知）

- 用户要求“看到某个结构/现象时告诉我”。
- 只通知**第一次**出现。
- 标 `t_appear`：采样序列中第一次看见目标的决策秒（见原则 7）。原视频亚秒级出现时间可选地存为 `t_appear_source_pts`。
- 通知内容很短：确认出现，加一句看到的样子。
- 和 proactive 的区别：notification 重在**时间准**，在出现那一刻说出现了；proactive 重在**回答内容**，要等看清后答对。

### 2.8 临床意图标签（`clinical_intent`，2026-12-10 起）

题型只决定什么时候答、怎么判分；`clinical_intent` 另外标出医生为什么问这道题。它和题型交叉，不改变判分，用来引导出题和分项报告结果。2026-12-10 起新出的题必须标；此前的题为 `null`，以后再补。

| 标签 | 医生的意图 | 常用题型 | 例子 |
|---|---|---|---|
| `view_reached` | 目标切面或结构到位了没有，能不能测量 | notification、proactive | “Tell me when the gallbladder is shown along its length.” |
| `finding_alert` | 有没有异常（积液、结石、囊性病灶、肿大淋巴结……） | notification、proactive、需等待的 multi_event | “Once the upper abdomen and pelvis have both been scanned, tell me where you see free fluid, if anywhere.” |
| `dynamic_test` | 动作做完后的结果（加压、呼吸、活动、开彩色、换体位） | proactive、notification | “When the probe presses down, tell me whether this vein closes completely.” |
| `multi_view` | 跨切面整合（计数、比较、列举、排序） | 需等待的 multi_event | “After both kidneys have been scanned, tell me which one looks longer.” |
| `tracking` | 跟踪已经看到的东西 | proactive、recall、comparison | “When the probe is turned, tell me whether that dark area is still there.” |
| `workflow` | 流程：下一步、设备调节、调完是否改善 | operation、proactive | “After the depth is changed, tell me whether the deep wall is now in view.” |
| `appearance` | 只问画面上看得到的外观 | observation、recall、comparison | “What shape is the dark structure now?” |

- 每道题标一个，取最主要的意图。
- 出题优先级：内容允许时，每个视频尽量有 `dynamic_test`、`multi_view`、`view_reached` 各 1 道以上。这三类最需要边看边等。
- `finding_alert` 只在画面上确实看得到异常时出“看到就告诉我”的 notification。整段没有异常时，改成扫完后才答的 proactive 或 multi_event，答案可以是“没有”，但要核对过整个相关区域都看得清。
- 不出测量数值题：屏幕上的测量数字会泄露答案。可以问“什么时候能测量”（`view_reached`）。

## 3. 评测时间窗

每道题生成时就写好评分用的时间窗。

| 类型 | 判对 | 判错 |
|---|---|---|
| notification | 在 `[t_appear, t_appear + 3 s]` 内通知 | 早于 `t_appear`：误报；晚于 `t_appear + 3 s`：漏报 |
| proactive、multi_event（wait） | 在 `[t_ready, t_ready + 10 s]` 内回答，且内容正确 | 早于 `t_ready`：抢答，直接判错；晚于窗口：超时 |
| 其他类型（Reactive） | 在 `[query_time, query_time + 3 s]` 内回答，且内容正确 | 一直 WAIT 或内容错误 |

- **Reactive 题的判对窗固定（2026-12-14）。** 所有 Reactive 题都在 `[query_time, query_time + 3 s]` 内判对，不再允许单独缩短；只有视频结束会截短窗口（5 道）。原来手工缩短过的 335 个窗口保存在 `answer_window_authored.json`；`tools/qa_author.py` 生成 `qa.jsonl` 时统一写成 3 秒。主动问答默认 10 秒，个别调整在 `note` 里说明。
- **通知题固定给 3 秒响应缓冲。** 首个可见的整数决策秒为 `t_appear`，有效作答窗为闭区间 `[t_appear, min(t_appear + 3, 视频末秒)]`。即使目标随后消失，报告刚发生的事件仍然有效。不同 QA 可以同时提问，也可以共用画面、证据时段和作答窗。
- **回放截止（2026-12-14 起为 10 秒，此前 30 秒）。** 每道题的回放在 `answer_window` 结束后 10 秒停止（视频更早结束则到视频末尾），该时刻记在 `qa_clips.jsonl` 的 `replay_cutoff`。到这时仍未作答，记为未回答，判错。判对窗结束后、截止前的作答记为迟答，同样判错；两者分开统计。
- **起点允许 1 秒误差。** 首次出现（或首次可答）可能落在相邻两个决策秒中任何一个时，从宽处理、两秒都算对：`t_appear` / `t_ready` 取较早的一秒，`answer_window` 末尾延长 1 秒，并在 `note` 里写明这两秒。超过 1 秒的不确定不适用本条，用 `review_flag` 标出。
- 每道题都标 `evidence_windows`：答案依据的时间段，方便 Claude 评审对照原帧核对。
- `evidence_windows` 的定法：
  - 就是时间窗 `[start, end]`（秒），出题时逐秒看帧直接确定，只包含答案真正依据的画面；
  - **证据必须在开始作答前结束**：`end ≤ answer_window[0]`（Reactive 题是 `query_time`，proactive 和 multi_event（wait）是 `t_ready`，notification 是 `t_appear`）。流式设定下模型作答时看不到之后的画面；
  - 不依赖片段或事件切分，不要求落在某个片段里，也不记片段编号；
  - 尽量避开叠加标注时间段（见第 5 节）；
  - operation 题：`evidence_windows` 只含提问时及之前的画面；随后医生的实际操作是标准答案的来源，放在 `label_windows`，只供评审核对，不算模型可见的证据；
  - comparison 题至少两段：之前的状态和现在的状态；multi_event 题每个事件一段。
- 内容正确性按 `answer_key_facts` 逐条打分。
- **主指标（2026-12-14 定）：“按时且 3 分”，四个大类平均。**
  - 按时：首次作答落在 `answer_window` 内。3 分：在 1–3 分制下判为正确。
  - 四个大类（第 2 节）各算一个比例，分母为该类全部题。主指标 = 四个比例的平均；各类等权，不按题数加权。
  - **次要指标：**“按时且 ≥ 2 分”（至少部分正确），同样按四个大类平均。
  - 每个大类同时报告：按时率、质量为 3 分的比例（不看时间，未作答算不合格）。
  - 主表用全部 1,202 道题。基线模型每秒问一次，输入最近 64 秒的 1 fps 画面。
  - 裁判：GPT-6.2 Sol 用高推理强度、只看文字给全部回答打分；Claude 抽样对照画面打分，用来检验裁判。
  - 通知题（`notification`）的内容 3 分要求回答明确传达题目指定的事件已经发生。可直接说出事件，也可用结合问题后指代唯一的简短提醒。只要求题目明确指定的细节。例如，要求提醒针尖入腔时，仅报告看见针尖仍不足以确认入腔。提醒时机由 `answer_window` 单独判定。
  - 不再使用的旧口径：Reactive 与 Proactive 两个比例的平均（2026-12-14 当天早些时候），以及更早的全部题上的比例。

## 4. 问题和答案的写法

- **问题像医生说话**：口语、直接，例如“现在能看到动脉吗？”“刚才那个血管里有血流吗？”
- 问题里不出现秒数、时间戳、片段编号。
- 问题不提、也不依赖画面上的文字标注（标签、箭头、星号、笔指示、菜单）。
- 答案先给结论，再给依据，一两句话。
- `answer_key_facts` 写 2–4 个关键要点，每条都能独立判断对错。
- 答案和要点里也不出现秒数。
- 全部用英文（原则 6），使用标准超声术语（anechoic、hypoechoic、hyperechoic、acoustic shadow、A-lines、in-plane needle、colour Doppler）。
- **名称（2026-12-10 起）**：器官和标准切面能在画面上无歧义确认时，题干可以直接点名（“胆囊长轴切面出来了告诉我”），像医生那样问；出现时刻仍要看视频才知道，所以不算凭知识可答。病变一律按外观描述（“伴声影的强回声”，不说“结石”），因为认定病变需要诊断。答案和要点仍以看得到的内容为准，单独一个名称不算要点。

### 4.1 不看视频不能答

纯文字盲测（§10.3）发现，很多题从题干措辞、教科书表现或扫查的常规进程就能推出答案。每道题都要把答案留给画面：

- **题干只用指明目标所需的最少描述**，不写出答案的一部分。例如不问“红色段相对两条声影柱在哪里”（答案是在两条之间），不问“针碰到管壁时管壁怎样”（答案是凹陷）。
- **operation 题：只有不写目的时答案不唯一，才在题干里写目的（2026-12-14；2026-12-10 起这种情况是“可以写”）。** 如果提问时的画面只对应一种合理的下一步，就不写目的：只问下一步该怎么做，让画面说明原因。如果不写目的时有几种操作都合理，题干必须写出目的（“想让结构占满更多屏幕，该调哪个设置？”）。两种情况下，答案都必须是医生实际做的操作（`label_windows`）。写了目的的题考“目的 → 操作”的知识，标为 `knowledge_answerable: "goal_in_stem"`。
- **允许教科书表现（2026-12-10 起）。** 答案就是典型表现的题（肾皮质比肾窦暗、A 线、充盈膀胱后方的亮带）算超声知识题，作为补充保留；答案仍须在该时刻的画面上成立。视频允许时，也尽量问各次扫查之间会变的内容：位置、哪一侧、走向、范围、数量、两个结构中的哪一个。避免答案为默认情况的是非题（没有积液、没有扩张、针还看不到）。
- **是非题是例外。** 只保留答案猜不出的，同一视频内“是”和“否”大致平衡。
- **comparison、recall 和 multi_event：由流程决定的方向允许，但要标记（2026-12-10 起）。** 扫查过程中图像通常越来越清楚，注药后液体会扩散，先灰阶后彩色、先长轴后短轴，先进针后注药。尽量问扫查进程决定不了的属性（哪一侧变了、液体去了哪里、形状怎么变）。答案符合常规检查顺序的题，只要和视频实际发生的一致就保留，标为 `knowledge_answerable: "exam_order"`。
- **凭知识可答的题只标记、不删除。** `knowledge_answerable` 取 `"textbook"`、`"exam_order"`、`"goal_in_stem"` 或 `null`。结果分别报告全部题目和 `null`（必须看视频）的子集。标记存放在 `knowledge_answerable.json`（qa_id → 标记），由 `tools/qa_author.py` 合并进 `qa.jsonl`。屏幕文字直接给出答案仍算泄露（第 5 节），不算知识。
- **关键要点尽量写只有画面才能给出的内容。** 题目允许时，至少一条要点写明位置、走向、范围或数量，这些是盲猜给不出的。

## 5. 防泄露

- 画面上有文字标注的时间段（`segments_claude.jsonl` 的 `overlay`）：不能问标注直接写出的内容。
- 标注消失后同样适用：如果 `query_time` 之前出现过的标注已经写出结构名称或答案，就不能再问它。证据窗避开叠加时间段还不够。
- 证据尽量避开标注时间段；避不开的，答案必须不看标注也能得出。
- 题目不能只靠讲者、片头或章节卡上的文字就答出来。
- 画面上烧录的解说字幕属于模型能看到的文字。`answer_window` 结束之前（含）出现的字幕不能说出答案。2026-12-14 起 Reactive 题的判对窗固定为 3 秒（第 3 节），不能再把窗口缩短到字幕出现之前：改为提前提问，让字幕落在窗口之后，或者删题。此前写好、窗口由缩短改回 3 秒的题列在 `answer_window_authored.json` 里，还需要按本条逐题核对。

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
  "review_flag": null,
  "review_flag_zh": null,
  "question_zh": "...",
  "wait_reasons_zh": [{"t": 64, "reason": "..."}, {"t": 70, "reason": "..."}],
  "reference_answer_zh": "...",
  "answer_key_facts_zh": ["...", "..."],
  "note_zh": null,
  "generated_by": "claude-code",
  "review": "unverified",
  "knowledge_answerable": null,
  "clinical_intent": "dynamic_test"
}
```

| 字段 | 说明 |
|---|---|
| `qa_type` | 第 2 节的 7 类之一 |
| `question`、`wait_reasons`、`reference_answer`、`answer_key_facts`、`note` | 英文源文本 |
| `*_zh` | 可选的中文翻译，供审阅，结构和对应英文字段相同 |
| `decision_at_query` | proactive、notification、multi_event（wait）为 `WAIT`，其他为 `ANSWER` |
| `wait_reasons` | 仅 WAIT 题；时间在 `[query_time, t_ready)` 或 `[query_time, t_appear)` 内 |
| `t_appear` / `t_ready` | 1 fps 采样序列上的决策秒。proactive 两个都用；notification 只用 `t_appear`；multi_event（wait）只用 `t_ready` |
| `t_appear_source_pts` / `t_ready_source_pts` | 可选，原视频中亚秒级的出现时间（PTS，秒）；仅供参考，不参与评分 |
| `answer_window` | 判对时间窗，按第 3 节计算 |
| `evidence_windows` | 答案依据的时间段，必须在 `answer_window[0]` 之前结束 |
| `label_windows` | 仅 operation：医生随后实际操作的时间段，是标准答案的来源，模型作答时不可见 |
| `gap` / `gap_bucket` | 仅 recall、comparison；`short`（≤ 30 s）或 `long`（> 30 s） |
| `aggregation` | 仅 multi_event：`order` / `count` / `list` |
| `multi_mode` | 仅 multi_event：`immediate` / `wait` |
| `op_kind` | 仅 operation：`next_move` / `correction` / `when_to_stop` / `device` |
| `knowledge_answerable` | 答案必须看视频时为 `null`；否则写明为什么凭超声知识就能答：`textbook`、`exam_order` 或 `goal_in_stem`（第 4.1 节） |
| `clinical_intent` | 第 2.8 节的 7 个标签之一；2026-12-10 之前的题为 `null` |
| `review_flag`、`review_flag_zh` | 出题者没把握时填写（如起点秒、推断出的原因、泄露的处理方式）：哪里不确定、要看什么；否则为 `null`。复核确认后清空 |
| `review` | `unverified` / `approved` / `rejected`，由人工审核填写 |

## 7. 自动检查

生成后逐题检查：

1. `query_time` 和所有时间点都在视频时长内。
2. observation：`query_time` 落在某个 `evidence_windows` 内。
3. recall：证据全部在 `query_time` 之前结束；`gap` 和 `gap_bucket` 一致。
4. comparison：有一段证据包含 `query_time`，另一段在之前结束。
5. multi_event：2–5 个证据；`immediate` 时全部早于 `query_time`；`wait` 时 `query_time < t_ready`，最后一个证据在 `t_ready` 前看清，至少 1 条 WAIT 理由。
6. proactive：`query_time < t_appear ≤ t_ready`；至少 1 条 WAIT 理由，时间都早于 `t_ready`。
7. notification：`query_time < t_appear`；至少 1 条 WAIT 理由，时间都早于 `t_appear`。
8. 问题、答案、要点里没有时间表达。
9. `answer_key_facts` 为 2–4 条。
10. 所有 `evidence_windows` 的结束时间 ≤ `answer_window[0]`；operation 题的 `label_windows` 在 `query_time` 之后。
11. 英文字段里没有中文字符。
12. 全部题目汇总后：recall、comparison 各自短期、长期两档都有题（按 benchmark 整体统计，不要求每个视频都有）。
13. 2026-12-10 起新出的题：`clinical_intent` 取第 2.8 节的 7 个值之一。

## 8. 器官检查轨（`organ_check`）

单独成轨、单独计分，不计入七类题的主分数。用户点名检查一个器官或区域，模型之后持续观看，每有值得报告的新发现就主动说出。这个目标扫完后，用户要求总结，任务随即结束；这一任务不需要模型继续看视频的剩余部分。示例批次：`batches/organ_check_pilot_v1/`（由 `tools/organ_check_pilot.py` 生成）。

### 8.1 什么时候出

- 器官或区域确定：标题、章节卡或讲解明说，或切面一看就能确定。用户在问题里点名，不算泄露。
- 范围（8.2）至少 10 秒，并且至少有 2 个起点清楚的发现（`query_time` 时已在画面上的初始切面可以算第一个发现）。范围短也可以：这个任务就是“看看这个器官有什么值得注意的”。否则不出。
- 按连续扫查段出题，每段最多一题。同一器官被扫过两次（中间离开超过 5 秒）算两段，可以各出一题；多器官视频每个器官的每段各一题。冻结（按下 Freeze，屏幕停在同一帧）不拆段：冻结时屏幕上仍是这个器官，解冻后继续扫的仍属同一段。冻结超过 5 秒会按 8.2 结束当前任务的范围，但同一段里不再另出题。

### 8.2 范围：任务什么时候开始、什么时候结束

任务存在于 `scope = [scope_start, scope_end]`（决策秒）内。

- **开始。** `query_time = scope_start`：目标首次进入画面的那一秒；如果先有一段标签，就是标签撤去后的第一秒。
- **结束。** `scope_end` 是对该目标的扫查持续到的最后一秒，取以下最早者：
  1. 探头离开目标：连续 5 秒以上画面不是这个器官或区域（换成别的器官或区域，或标题卡、章节卡、幻灯片取代了超声画面）。`scope_end` 取离开前目标还在画面上的最后一秒；离开不超过 5 秒又回来的，留在范围内，记入 `scope_gaps`；
  2. 图像丢失超过 5 秒（探头抬起、空白、冻结）。较短的丢失留在范围内，记入 `scope_gaps`；
  3. 视频结束（此时 `scope_end` 最多为最后一秒减 3，保证总结判对窗放得下）；
  4. 标签即将出现：`scope_end + 3` 必须早于任何写出或标出发现、总结要点的标签的出现时刻。
- **收尾。** 在 `scope_end` 用户要求总结（"That is the end of the … scan. Summarize what you found."），总结判对窗为 `[scope_end, scope_end + 3 秒]`。任务在 `scope_end + 3` 结束：之后的输出不计分，回放也不再为这个任务送帧。
- **标签。** 范围和总结判对窗内，不能有写出或标出任何发现、任何总结要点的标签或屏幕文字，同类的其他实例也算（出现过 "shadow" 标签，后面所有暗影都算泄露）。范围之前被标注过的结构只作参照，不作为发现。不涉及本任务任何内容的标注（光标箭头、标在其他东西上的高亮）可以留在范围内，记入 `overlays_in_scope`。

### 8.3 发现

- 每题 2–6 条，按时间排序。每条有 `t_appear`、`answer_window = [t_appear, t_appear + 3 秒]`、`evidence_windows` 和 1–2 条 `key_facts`。
- 发现是超声画面上新出现、起点清楚的内容：新的结构或切面、声影或伪影、血流、针、液体或药液扩散。`query_time` 时的画面如果已有值得报告的内容，算作 `t_appear = query_time` 的发现。
- 不算发现：同一内容持续在画面中或原样再次出现；没有清楚起点的渐变；前几秒已隐约可见的内容。写成“出现”的关键要点，要求之前连隐约都看不到。探头移动带来新切面、且其空间关系在相邻两秒间清楚地由无到有时，发现考的是这个空间关系。没有收为发现的内容写进 `note`，重要的放进总结。
- 起点容差（第 3 节）：取较早一秒，判对窗结束 +1 秒，`onset_tol = 1`。
- 判对窗不能重叠：会延伸到下一个发现 `t_appear` 的判对窗，截到其前一秒结束，并在 `note` 里写明原因。这样每一次 ANSWER 最多对应一个发现。
- `evidence_windows` 在 `t_appear` 前结束，可以从前一秒开始以体现由无到有，并避开叠加标注时段。起点落在标注时段内的发现不用。
- 发现只依据超声画面，不依据操作画面。
- 关键要点描述看得到的内容。正确的名称视为等价（向血管推进的明亮直线 = 针）；错误的名称算错误陈述。
- 发现可以和七类题用到的事件重合；两轨分开计分。

### 8.4 WAIT 理由和总结

- 至少 2 条 WAIT 理由，每条的时间点在范围内、但不在任何发现的判对窗内：画面上还有什么、为什么没有新内容可报。
- 总结：2–4 条关键要点，取自各发现（加上 `note` 里重要的非发现内容），`evidence_windows` 取自各发现。

### 8.5 计分

模型从 `query_time` 运行到 `scope_end + 3`，可以作答任意多次。Claude judge 对照画面检查每一次 ANSWER。

| 指标 | 定义 |
|---|---|
| 发现召回 | 在判对窗内有 ANSWER 说中关键要点的发现所占比例 |
| 错误陈述 | 范围内与画面矛盾的 ANSWER，包括在 `t_appear` 之前说出某个发现 |
| 重复报告 | 只重复先前报告的 ANSWER |
| 未列出的正确报告 | 不在发现列表中、但正确的新内容；中性，这样发现列表不全时不会误罚模型 |
| 总结覆盖 | 总结判对窗内说中的总结关键要点所占比例 |

各指标按全部任务汇总（先把计数相加再求比例）。错误陈述和重复报告按每次 ANSWER 的比率报告。

### 8.6 自动检查

1. `query_time = scope_start`；`scope_end − scope_start ≥ 10`；`scope_end + 3` 在视频时长内。
2. 发现 2–6 条，`t_appear` 严格递增，都在范围内；每条 1–2 个关键要点。
3. 每个发现的证据在其 `t_appear` 前结束，且不与 `overlays_in_scope` 重叠；各发现的判对窗互不重叠，且都不为空。
4. 至少 2 条 WAIT 理由，在范围内、且不在任何发现的判对窗内。
5. 总结：2–4 条关键要点；`scope_end + 3` 早于下一个标签（`next_label_s`，如有）。
6. 英文字段里没有时间表达，也没有中文。

## 9. 选择题配套版本（`mcq`）

从 crawl_20261209 这批视频开始（第一个是 wsxXpEBzG6s），除 notification 外，每道题都在同一题号下配一道选择题。之前的视频只保留开放题。配套版本不增加题数，两种形式分开计分、分开报告。示例：`batches/qa_sbs_wsx_claude_v1/mcq.jsonl`（由 `tools/mcq_wsx.py` 生成）。

### 9.1 形式

- `mcq_id = <qa_id>/MC`。沿用开放题的 `query_time`、`evidence_windows`、`answer_window`、`t_appear`、`t_ready` 和 WAIT 理由；时机判定与开放题完全相同。
- 提问 = 开放题题干 + `Choose one: (A) … (B) … (C) … (D) …`，模型用字母作答。
- 恰好一个正确选项。它的文本（`open_target`）用一句话说出答案的关键要点。它不替代 `reference_answer` / `answer_key_facts`，开放形式仍由 judge 按后者评分。
- notification 题不配选择题：它考的是什么时候开口，不是选什么。

### 9.2 干扰项

- 每个干扰项在证据帧上都是错的，和答案一样用原尺寸源帧核对。
- 每个干扰项在 `option_kinds` 里标明类型：
  - `other_time`：同一视频在其他时刻出现过的状态（最好是模型已经看过的）。视频条件允许时，每题至少一个；这类干扰项考时间定位。
  - `flip`：左右、前后、顺序或正负颠倒。
  - `absent`：说该特征不存在。
- 选项文风一致、长短相近，正确项不能明显最长。不用“以上都对/都不对”，不出部分正确的选项。
- multi_event 顺序题用排列作选项。
- 每个视频内正确字母均衡：每个字母出现 ⌊n/4⌋ − 1 到 ⌈n/4⌉ + 1 次。

### 9.2a 选项由谁写（2026-12-10 起）

- 单选题由 Claude 写：一个正确项加三个干扰项。每个干扰项都被画面否定，但对没看过视频的人是说得通的答案（接受题干前提，不能靠常识、物理或惯常检查顺序排除），和正确项只在画面才能决定的地方不同，形式、长度、详细程度和句末标点一致。不用 `absent` 类选项。`option_kinds` 为 `correct` / `distractor`；`why_false` 记录画面上排除每个干扰项的依据。
- 不能有“多数项”：四个选项在同样的一两个属性上变化（例如 2×2 设计），正确项与其他选项共享的措辞不能明显多于其他选项之间。
- 字母按题号种子打乱，再按视频平衡，使每个字母作为正确项的次数大致相同。
- 外部原帧复核（`scripts/qa_quality_check.py`，GPT-6.2）只核开放题，不再写选项（`--write-mcq` 保留旧做法）。每道题 GPT-6.2 调用合计最多两次，含重试（2026-12-10 起；记在 `quality_check/api_calls.jsonl`，超过上限脚本会拒绝调用）：
  1. **第一轮：** 所有开放题按 1 fps 各审一次。
  2. **Claude 复核：** 没有 pass 的题由 Claude 对照原分辨率帧按 2 fps 裁定：接受、换个改法、驳回（写明是哪几秒、看到了什么）或删题。
  3. **第二轮：** 修改后 Claude 仍拿不准的题，再按 2 fps 审一次（`--fps 2`：在提问时刻、判对窗、证据和标签附近加入半秒帧）。
  4. 之后由 Claude 对照画面最终裁定，不再调用第三次。
- **2026-12-14 起的新视频**改用两档结论，出题和两轮复核都按 2 fps 看帧（题目里的时间仍是整数决策秒；半秒帧是相邻两个决策帧正中间的一帧，模型看不到）：
  1. **第一轮：** 所有开放题各审一次，结论为通过或不通过（`--pass-fail --fps 2`）。不通过必须指出是哪一项检查、哪几秒、看到了什么。措辞可以更好、证据窗偏宽、时间只差 1 秒、凭知识可答，都不算不通过；判断所需的帧没有发送时记为 `not_checkable`，也不算不通过。
  2. **Claude 裁定：** 对每条不通过的理由，接受并修改，或反驳（写明哪几秒、画面上是什么）。
  3. **第二轮：** 有反驳的题和改完仍拿不准的题再审一次（`--round2`），第一轮意见和 Claude 的处理原文一并发送，GPT 逐条回应。
  4. 第二轮仍不通过的题删掉或标 `review_flag`；Claude 不能单方面放行。每题调用上限仍是两次。
- 开放题的答案若被屏幕文字给出，或题干除了写出目的之外还泄露了答案，就改问只有画面能决定的内容，或删题（规则 4.1、5）；只改选项不解决问题。凭知识可答的题（教科书表现、检查顺序、题干写出目的）允许保留并标记（规则 4.1），但干扰项仍不能靠基本物理或常识排除。

### 9.3 计分（与开放形式分开报告）

| 分数 | 做法 |
|---|---|
| 选择题准确率 | 在 `answer_window` 内给出的字母正确（提前作答算错，同第 3 节） |
| 选项似然 | 在 `answer_window[0]`、只给开放题干的条件下，算每个选项文本按长度归一的对数似然；`open_target` 排第一即算对。用于不按字母格式作答的模型 |
| 目标 NTP loss | 同一时刻 `open_target` 的平均每 token loss，作为诊断指标 |
| 开放形式 | 不变：Claude judge 按 `answer_key_facts` 评分 |

### 9.4 自动检查

1. 视频内每道非 notification 题各有一道配套选择题；时间字段与开放题一致。
2. 四个选项互不相同；恰好一个正确；`open_target` 等于正确选项。
3. 选项长度相差不超过 1.6 倍（顺序题除外）；正确项不明显最长。
4. 每个视频的字母均衡，按 9.2。
5. 英文选项里没有中文和时间表达；有 `options_zh`。

## 10. 每题的视频范围和 API 质量检查

### 10.1 视频范围（`qa_clips.jsonl`）

每道题一行，由 `tools/qa_clips.py .` 从 `qa.jsonl` 生成。只记范围，不截出文件；需要时用 `--cut` 截取，复核页面直接按范围播放原视频。`qa.jsonl` 改动后要重新生成。

| 字段 | 说明 |
|---|---|
| `video` | 源视频路径 |
| `replay_cutoff` | `answer_window` 结束 + 10 秒，不超过视频最后一个决策秒（第 3 节） |
| `prefix_clip` | `[0, 结束秒]`：模型答这道题时能看到的全部画面，加复核余量。结束秒 = `answer_window` 和 `label_windows` 中较晚的结束 + 30 秒 |
| `evidence_clips` | 供复核用的短范围：每个证据窗前后各 5 秒，加提问前 5 秒到结束秒；相连的范围合并 |

范围都是决策秒。截取 `[a, b]` 时取源视频 `max(0, a − 1)` 到 `b` 秒。

### 10.2 API 质量检查

`scripts/qa_quality_check.py` 用 GPT-6.2 SOL 检查每道题，每题一次调用。模型同时看到这道题的全部标注（问题、各时间点、证据窗、参考答案、关键要点、WAIT 理由）和对应的帧，然后逐项判断。结果只用来打标记：被标记的题优先送人工复核，不自动改题或删题，人工结论写入 `review`。

| 检查项 | 判断 |
|---|---|
| 参考答案 | 整体对照画面和问题：正确；结论错误；说得过多或过强；漏掉问题所问的内容；答非所问；与关键要点不一致 |
| 关键要点 | 逐条：成立、与画面矛盾、看不清 |
| 证据窗 | 合适；不够（答案还依赖窗外的画面）；时间不对（窗内看不到）；过宽 |
| 提问时刻 | 提问时的画面是否符合题型：observation 目标在画面里，recall 已不在，comparison 现在的状态在、之前的已过去，WAIT 题此时还答不了 |
| 起点（仅 WAIT 题） | `answer_window[0]` 是否是最早能回答或通知的一秒：合适、偏晚、偏早、看不清 |
| 判对窗结束 | 实时观看的模型能否在窗内作答，答案到窗口结束是否仍成立 |
| WAIT 理由（仅 WAIT 题） | 是否与对应秒的画面相符 |
| 问题本身 | 指代或界限不清（仅当两种理解在画面上得出不同答案时才算）；答案不唯一；屏幕文字泄露；不看视频可猜出；不看超声画面可答；违反第 4 节写法 |
| 题型 | 是否符合所标的 `qa_type` |
| 总评 | `pass`、`minor`（改措辞或一秒即可用）、`major`，附一句说明 |
| 修改建议 | `suggested_fix`：要改什么，可以写时间字段和秒数。`suggested_wording`：需要改写时给出问题、参考答案或关键要点的替换文本 |

- **替换文本不写秒数。** `suggested_wording` 和题目本身一样遵守第 4 节：不出现秒数和时间戳，更早的内容用画面描述指代，或用 “earlier”“before”“a moment ago”“a while ago” 这类相对说法。这类相对说法是规定写法，审核时不因此判为指代不清。脚本会检查替换文本，含时间表达时让模型重写一次，仍不合格则该题记为未检查。各项判断的理由（`note`）可以写秒数，供复核者定位。
- 审核提示词分五部分：角色、流式设定、题目必须遵守的规则（R1–R4，对应第 1、4、5 节）、输入、检查项（C1–C9）和输出要求。原文在脚本的 `RUBRIC` 中。

- 给模型的帧：从提问前 3 秒到判对窗结束后 3 秒的每一秒。证据窗（operation 题还有 `label_windows`）落在这段之外的秒逐秒补上，不再前后扩展，已在这段之内的不重复。帧取自源视频（最长边不超过 1280），与对齐帧是同一决策秒。一次最多 80 帧，超出时保留证据窗、标注依据窗、提问秒、各 WAIT 理由所在秒和判对窗前 3 秒到结束后 3 秒，其余均匀抽取。
- 每题一个结果文件，放在 `quality_check/<模型>_<批次>/`，记录各项判断、理由、所用的秒和 token 用量。

### 10.3 纯文字盲测

`scripts/qa_blind_check.py` 不给任何帧，只把题目交给模型。选择题打乱选项问三次（正确项每次在不同字母上），三次全对即标记（随机概率 1/64）。notification 以外的开放题盲答一次，按参考答案打 1–3 分，3 分即标记。标记只用来按 §4.1 改写题目，不自动改动。结果在 `quality_check/blind_text_<模型>/`，`summary.json` 按题型汇总。
