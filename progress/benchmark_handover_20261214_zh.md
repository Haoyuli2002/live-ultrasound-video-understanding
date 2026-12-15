# 超声 benchmark 交接文档（2026-12-14）

本文记录 2026-12-14 这次会话结束时超声 benchmark 的状态，供接手的人或下一个 Claude Code 会话使用。

这次会话是用一个临时账号推进的。仓库和 scratch 上的文件对所有会话可见；Claude 的 artifact 归属不同账号，见第 7 节。

所有改动都没有提交到 Git。

## 1. 现行口径（2026-12-14 统一）

用户当天分两条消息确定，已写进 `docs/BENCHMARK_RULES_en.md` 和 `_zh.md`（第 2、3、5、10 节）以及 `event_retrieval/EVALUATION_PROTOCOL_zh.md` 0.2。

| 项目 | 规定 |
|---|---|
| 四大类 | Proactive QA（主动问答，166）、Proactive Interaction（主动交互，204）、Current-view Perception（当前画面感知，394）、Memory QA（记忆问答，438） |
| 题型归属 | Proactive QA = `proactive` + 等待的 `multi_event`；Proactive Interaction = `notification`；Current-view Perception = `observation` + `operation`；Memory QA = `recall` + `comparison` + 立即作答的 `multi_event` |
| 作答方式 | 只用 Reactive / Proactive。Reactive = Current-view Perception + Memory QA（832 题）；Proactive = Proactive QA + Proactive Interaction（370 题） |
| 主指标 | “按时且 3 分”：四大类各算一个比例，等权平均 |
| 次要指标 | “按时且 ≥ 2 分”，同样按四类平均（汇总方式是 Claude 定的，用户没有明说） |
| Reactive 判对窗 | `[query_time, query_time + 3 s]`，全部强制，不再逐题缩短 |
| Proactive QA 判对窗 | `[可回答时刻, 可回答时刻 + 10 s]` |
| Proactive Interaction 判对窗 | 目标出现后 3 秒 |
| 未作答 | 判对窗结束后 10 秒仍未回答（此前为 30 秒） |
| 基线输入 | 每秒问一次，最近 64 秒、1 fps |
| 主表 | 全部 1,202 题 |
| 选择题 | 还没验收，暂时不管 |
| 裁判 | GPT-6.2 Sol 高推理强度、只看文字，全量打分；Claude 抽样带视频打分 |

类别名里的 Current-view Perception 和 Memory QA 是用户带问号提出、Claude 建议采用的，用户没有再确认。

## 2. 数据状态

位置：`cluster_data/benchmark_sbs/`（在 scratch 上，不进 Git）。

- 89 个视频、约 7.0 小时、1,202 道开放题、770 道配套选择题、23 个器官检查任务。
- 全部 `review: unverified`，没有任何人工复核；42 道带 `review_flag`；183 道标为知识可答。
- `qa.jsonl` 由 `tools/qa_author.py` 从各批次文件生成，可完全复现。
- 这次改动：
  - `tools/qa_author.py` 在生成时把所有 Reactive 题的窗口写成 3 秒。335 题的窗口因此变化，5 题被视频结尾截短。原窗口存在 `answer_window_authored.json`。
  - `tools/qa_clips.py` 新增 `CUTOFF = 10`，`qa_clips.jsonl` 已重建。
- 改动前的 `qa.jsonl`、`qa_check.json`、`qa_clips.jsonl` 和两个脚本备份在 `backups/pre_unify_20261214/`。
- 没有改动的：Proactive QA 和 Proactive Interaction 里逐题调整过的窗口（166 道 Proactive QA 里 81 道短于 10 秒，204 道通知题里 53 道短于 3 秒）；`mcq.jsonl` 的时间字段。

## 3. 评测结果

5 个模型的全量结果，输入为最近 64 秒、1 fps。没有重跑模型，也没有重新打分：用现有的 GPT-6.2 Sol 中等推理强度打分，按新窗口和新截止重算时机。

| 模型 | 主指标 | 次要指标 | Proactive QA | Proactive Interaction | Current-view Perception | Memory QA |
|---|---|---|---|---|---|---|
| Qwen3.5-4B | 10.0 | 25.4 | 1.8 | 12.3 | 11.7 | 14.4 |
| Qwen3.5-9B | 9.6 | 26.2 | 0.6 | 8.3 | 14.2 | 15.3 |
| EchoVLM 2.0（9B） | 9.6 | 26.9 | 1.2 | 6.9 | 17.5 | 12.8 |
| Qwen2-VL-7B | 4.0 | 15.5 | 0.0 | 0.5 | 7.4 | 8.0 |
| Qwen3.5-2B | 3.1 | 16.5 | 0.0 | 0.0 | 5.8 | 6.4 |

- 计算脚本：`cluster_data/benchmark_site/tools/build_eval1202.py`，输出 `eval1202.json`。
- 打分和回答的原始文件：`cluster_data/experiments/benchmark_offline/judge_full_win64/gpt_text_full_claude_visual100/`。
- Hulu-Med-7B 只跑了 748/1,202 题就超时，没有结果。
- 在线流式模型和我们自己的 ER 模型只有早期 281/282 题上的结果，口径和窗口都是旧的。

## 4. 这次会话做的 QA 复核

对象：第一轮 GPT 审核没通过、由 Claude 改完定稿、没有送第二轮的题，共 283 道。按第一轮结论分层抽了 100 道（major 24、minor 76），用 GPT-6.2 Sol 按 2 fps 复核，不发送 `note` 字段。

- 结果：pass 56、minor 34、major 10（只被标“证据窗过宽”的算 pass）。花费约 7.9 美元。
- 第一轮 major 的 24 道：现在 pass 11、minor 6、major 7。
- Claude 当时驳回意见、没有改的 6 道里，4 道再次被判 major。
- operation 题最差（16 道里 4 道 major、8 道 minor），observation 10 道全部 pass。
- 10 道 major：`Dj80q8PGea8/Q06`、`FOwGynbxnx8/Q02`、`IsJeMgxTFMU/Q08`、`J5gRFeZ7cZU/Q17`、`LfsIFvQ7a74/Q12`、`P8cYLMHjqY8/Q12`、`PnoPvJXhanI/Q13`、`gN9VOlRfNag/Q16`、`gesaL7eqWpE/Q21`、`p4qTMQZW4sk/Q06`。都没有对照画面核实，`qa.jsonl` 没有因此改动。
- Claude 对照源视频帧（2 fps）复核了其中 6 道（仍为 major 的 3 道、仍为 minor 的 3 道，随机抽取）：1 道确实需要改（`FOwGynbxnx8/Q02`），2 道只有措辞问题（`LfsIFvQ7a74/Q12`、`eUkzZ6BmzWI/Q10`），3 道没有问题（`P8cYLMHjqY8/Q12`、`J5gRFeZ7cZU/Q03`、`EUPi7bannio/Q16`）。6 道里有 3 道的 GPT 意见是因为它没有收到相关秒的帧。逐题结论在 `worklists/recheck100_claude6_20261214_review.json`，题目没有改。
- 这 100 道题的两次 GPT 调用额度已用完。
- 文件：`cluster_data/benchmark_sbs/quality_check/worklists/recheck100_20261214.json`（抽样）、`recheck100_20261214_result.json`（逐题对比）、`quality_check/gpt-6.2-sol_recheck100_20261214/`（原始结果）。
- `scripts/qa_quality_check.py` 新增 `--drop-note` 开关。

## 5. 本地网页

位置：`cluster_data/benchmark_site/`，服务在 login-03 的 8765 端口，地址在该目录的 `serve.log` 第一行。

```bash
ssh -L 8765:localhost:8765 ge75vid2@login-03.ai.lrz.de
```

这次加的四个补丁脚本（都在 `tools/` 下，可重复运行，各自留有 `index.pre_*.html` 备份）：

| 脚本 | 作用 |
|---|---|
| `qa_browser_20261214.py` | “全部 QA”页加“按题目”视图：跨视频列出 1,202 题，可筛选，点题目跳到视频对应时刻 |
| `taxonomy4_20261214.py` | “QA 生成流程”页加四大类表 |
| `method_flow_20261214.py` | 流程步骤改为与 `docs/qa_pipeline/README.md` 一致的 6 步 |
| `unify_20261214.py` | 去掉 3 大类卡片，Reactive / Proactive 统一叫法，评测页主表改为四类平均 |

页面从 artifact 副本重建时，按 README 里的顺序重新运行这些脚本，最后四个依次是上表的顺序。先运行 `build_eval1202.py`。

集群上没有浏览器，所有页面改动只用 jsdom 做了功能测试，没有人看过实际渲染效果。测试脚本在本次会话的临时目录里，可能已被清理。

评测页下方早期 281 题的榜单没有改，仍是旧口径。

## 6. 未决事项

**交接后已确认。** 通知题（`notification`）的内容 3 分要求回答明确传达题目指定的事件已经发生。可直接说出事件，也可用结合问题后指代唯一的简短提醒。只要求题目明确指定的细节。例如，要求提醒针尖入腔时，仅报告看见针尖仍不足以确认入腔。提醒时机由 `answer_window` 单独判定。 第 3 节的榜单仍使用此前的评分。

仍需用户决定的：

1. **是否运行高推理强度的全量重新打分。** 5 个模型共 5,414 个回答；中等强度那次用了约 201 万输入、32 万输出 token，高强度估计 10–17 美元。用户还没有同意。
2. **Proactive QA 的逐题窗口是否也强制为 10 秒。** 交接后确认，通知题固定给出现后 3 秒响应缓冲，目标可以提前消失。第 3 节历史分数仍使用当时的窗口。
3. **次要指标按四类平均是否合适。**

已知问题：

- **强制 3 秒带来的泄露。** 132 道 operation 题里有 108 道，医生的真实动作在判对窗内就开始了。被加宽的题里有 116 道的原备注提到字幕或标注。这些题要逐题核对，提前提问或删掉。清单见 `answer_window_authored.json`。
- **没有人工复核。** 建议按题型和批次分层抽 200 题左右请超声医生判对错，同一批抽样上做裁判一致性。
- **纯文字盲测没有重跑。** 2026-12-10 那次选择题单次盲答正确率 81%，之后改了题但没有在 1,202 题上重测。
- **前三名分不开。** 主指标 10.0 / 9.6 / 9.6。
- **基线少。** 在线流式模型、医疗模型和 ER 模型都没有新口径下的全量结果。
- **早期 44 个视频（546 题）只经过 Codex 一轮复核**，没有 GPT 审核记录。
- **数据来源。** 全部是 YouTube 教学视频，25 个来自同一频道，`license` 字段为空，病变很少。

## 7. Artifact

- 仓库文档里记录了 6 个 artifact（链接在 `progress/README.md`、`progress/benchmark_qa_progress_20261204.md` 等处），属于原来的账号。这次会话的账号打不开它们，也没有改动。
- 这次会话的账号能读到 3 个从别的组织共享过来的项目页面（Benchmark、进展汇报、Offline VLM Evaluation），但保存不了修改。
- 所以 artifact 上的 benchmark 页面仍是 2026-12-12 的状态，这次的全部改动只在本地网页上。要同步，需用原账号按第 5 节的脚本重建后发布。
- 用户想删除“holdout 对比网页”和“超声视频切分对比”两个 artifact，这次没能删。仓库里指向它们的三处链接也没有动。

## 8. 约束

- 没有用户明确同意，不运行任何调用 GPT / OpenAI API 的脚本。每道题的 GPT 审核最多 2 次，台账在 `cluster_data/benchmark_sbs/quality_check/api_calls.jsonl`。
- 在 home 下只动 `~/haoyu`，不碰其他人的目录。
- 训练提交和 Git 提交之前先更新 `programs.md`。这次会话的记录在该文件末尾，日期 2026-12-14。
- 两份规则文档保持同步；QA 正文用英文，中文只放在 `*_zh` 字段。

## 9. 这次会话改过的仓库文件

- `docs/BENCHMARK_RULES_en.md`、`docs/BENCHMARK_RULES_zh.md`
- `event_retrieval/EVALUATION_PROTOCOL_zh.md`
- `scripts/qa_quality_check.py`（`--drop-note`）
- `offline_baseline/run.py`（只改了一处帮助文字：截止为窗口结束后 10 秒）
- `programs.md`
- `progress/benchmark_handover_20261214_zh.md`（本文）、`progress/README.md`（索引）

工作区里其他未提交的改动是这次会话之前就有的。

## 10. 12-14 晚：新流程（2 fps、通过 / 不通过）和新一批视频

用户确认的三点：复核结论只分通过 / 不通过；第二轮把 Claude 的处理理由一起发给 GPT；出题和两轮复核都按 2 fps 看帧。

- **2 fps 取哪两帧**：整秒 s 是模型在决策秒 s 看到的帧（PTS ≤ s 的最后一帧，`frames/<vid>/manifest.jsonl` 的 `frame_index`）；半秒 s.5 是决策帧 s 与 s+1 正中间的那一帧（两者帧号的平均）。模型看不到半秒帧，题目里的时间仍是整数决策秒。
- **审核脚本** `scripts/qa_quality_check.py`：新增 `--pass-fail`（新提示词 `RUBRIC_PF`，不通过必须指出检查项、秒数和所见；`not_checkable` 不算不通过；多发证据窗前后 2 秒、`context_windows` 和提问前的小尺寸概览帧）和 `--round2 <json>`（第一轮意见和 Claude 的逐条回应原文发送）。不带这两个参数时行为和以前一样。只做了空跑，没有调用 API。
- **工具**（`cluster_data/benchmark_sbs/tools/pipeline/`）：`srcsheet.py` 支持半秒（`12.5`、`40-46@2`）；`extract_half_frames.py` 生成 `frames_half/`；`check_window.py` 检查 Reactive 窗口和 operation 动作是否落在判对窗内；`make_worklist.py` 支持两档结论。
- **文档**：`docs/qa_pipeline/README.md`（新流程 7 步）、`author_brief.md`、`fix_brief.md`、`dispatch_templates.md`、规则 9.2a（中英）、`gpt_review_prompt.md`（重新导出）。
- **新一批视频**：`cluster_data/video_layout/youtube_discovery/crawl_20261214/`。26 个检索词得到 966 个视频，去重和过滤后 397 个，取了 327 个的预览图，看图入围 19 个（`shortlist_ids.txt`：7 个操作加超声同屏，12 个纯超声病例）。下载时 YouTube 对这台机器返回“确认不是机器人”，`tools/download_retry.sh` 每 15 分钟探测一次、通了再逐个下载。没有用任何账号或 cookies。
- 现有 1,202 题没有按新流程重审。
- **复核不走 API（用户 12-14 晚改定）**：出题子代理用 Claude Opus 5.5 高推理强度；GPT-6.2 Sol 的复核由用户在 Codex 里跑。主会话用 `--export` 导出复核包（`PROMPT.md`、`schema.json`、`items/`、`frames/`），Codex 把结果写到 `results/`，再用 `--import-results` 导入；GPT 的意见送回原出题子代理处理。命令见 `docs/qa_pipeline/README.md`。
