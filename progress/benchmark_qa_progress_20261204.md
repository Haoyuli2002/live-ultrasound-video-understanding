# 流式超声 Benchmark QA 进展（2026-12-04 起，更新于 2026-12-12）

MICCAI 投稿 *Benchmarking Streaming Video Understanding for Ultrasound* 的测试集 QA 构建进度。数字由 `qa.jsonl`、`videos.jsonl`、`video_order.jsonl` 和网页数据（选择题）重新统计。

> 2026-12-14：大类划分（改为 4 类）、主指标、判对窗和出题复核流程已更新，以[交接文档](benchmark_handover_20261214_zh.md)和[规则](../docs/BENCHMARK_RULES_zh.md)为准。下文的“3 个大类”和“流程”一节是这批题制作时的做法。

## 概况

| 项目 | 数量 |
|---|---|
| 候选视频（按 rank 逐个处理） | 106 |
| 保留出题 | 89（全部定稿合并） |
| 跳过 | 17 |
| 待处理 | 0 |
| 保留视频总时长 | 7.04 小时（平均 285 秒） |
| 主集开放题（`qa.jsonl`） | **1202**（每视频 4–23 道） |
| 其中配套选择题 | 770 |
| 提问时刻应当等待（`decision_at_query = WAIT`） | 370 |
| 标为知识可答（`knowledge_answerable`，仍在主集内） | 183 |
| 带 `review_flag` 的题 | 42 |
| `review` 字段 | unverified 1202 |
| 器官检查轨 | 23 个任务，暂停新增（用户 2026-12-10、12-12） |

- 浏览：本地站点 `cluster_data/benchmark_site`（全部视频，SSH 隧道）；artifact 只放部分视频：https://claude.ai/artifact/MizM5pu1sEGmnRJVnj9qiA
- 2026-12-12 起超声 benchmark 与 OneStreamer（通用领域）独立：3 个大类为“主动问答 / 主动交互 / 感知与记忆问答”，不再对应 OneStreamer 大类。

## 题型

| 题型 | 题数 | 说明 |
|---|---|---|
| 观察（observation） | 262 |  |
| 回忆（recall） | 174 | 短期 87、长期 87 |
| 比较（comparison） | 158 | 短期 113、长期 45 |
| 多事件（multi_event） | 133 | immediate 106、wait 27 |
| 操作（operation） | 132 |  |
| 主动（proactive） | 139 |  |
| 通知（notification） | 204 |  |
| **合计** | **1202** | |

回溯间隔：短期 ≤ 30 秒，长期 > 30 秒。

临床意图标签（`clinical_intent`，后期新增题才有）：appearance 125、workflow 85、tracking 80、view_reached 71、multi_view 55、dynamic_test 24、finding_alert 2。

## 流程

1. **出题：Claude Code。** 新视频每个由一个独立子代理出题（先看 480p 总览，引用的秒再看原分辨率帧），依据 [`docs/BENCHMARK_RULES_en.md`](../docs/BENCHMARK_RULES_en.md)（与 `_zh.md` 同步）。第 t 秒显示 PTS ≤ t 的最后一帧；有解说时读 `asr/<id>.json` 作辅助，答案仍须能在画面上核对。
2. **一轮外部复核。** Codex 一轮，或 GPT-6.2（每题最多 2 次调用，有台账）。Claude 回到帧上逐条决定采纳、调整或拒绝。
3. **选择题。** 开放题定稿后由 Claude 写配套选择题，GPT-6.2 两轮核对（第一轮全部 1 fps，第二轮只送不确定的题 2 fps）。
4. **合并。** 用户同意后合并进主集（`tools/qa_author.py .`），每次合并前留备份目录 `backup_<日期>_merge*`。
5. **出题约束：** 每视频目标 7 类 × ≥ 3 道，不凑数，不足原因写进 `videos.jsonl` 的 `qa_coverage`；起点 1 秒歧义标较早一秒、判对窗延长 1 秒；证据窗不与文字、标注、激光点等叠加区间重叠；问答和 key facts 不含时间表达；QA 原文英文，中文只放 `*_zh`。
6. **知识可答题保留。** 教科书常识、检查顺序、题干已含目标的题保留，标 `knowledge_answerable`；只有屏幕文字泄露答案的题删除。设备上只显示当前状态的读数（深度读数、未亮的软键）不算泄露。
7. **结构点名。** 新题可点名器官或标准切面；画面无法可靠识别时只描述形态（不按彩色多普勒颜色断言动脉 / 静脉）。

## 已处理的视频

| rank | 视频 | 主题 | 版式 | 时长 (s) | 状态 | 开放题 | 选择题 | WAIT | 观察 | 回忆 | 比较 | 多事件 | 操作 | 主动 | 通知 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 3X0o1-V1jtE | urinary tract (kidneys, bladder) | split_screen | 269 | 完成 | 14 | 0 | 5 | 3 | 2 | 2 | 0 | 2 | 2 | 3 |
| 2 | FgH5RWkhD0g | supraclavicular brachial plexus block | split_screen | 280 | 完成 | 14 | 0 | 3 | 4 | 2 | 2 | 1 | 2 | 1 | 2 |
| 3 | JcCZBKSdIRk | FAST exam | us_main_operator_inset | 262 | 完成 | 18 | 0 | 7 | 3 | 2 | 2 | 2 | 3 | 3 | 3 |
| 4 | J9wzPBJ5vOI | genicular nerve block (knee) | operator_main_us_overlay | 255 | 完成 | 13 | 0 | 3 | 3 | 1 | 3 | 2 | 1 | 1 | 2 |
| 5 | v-Wb_N98h1Q | popliteal sciatic block | split_screen | 151 | 完成 | 10 | 0 | 4 | 2 | 1 | 2 | 1 | 0 | 2 | 2 |
| 6 | 0WAV2h2N6MY | genicular nerve block (same narration as J9wz;… | split_screen | 282 | 跳过 | — | — | — | — | — | — | — | — | — | — |
| 7 | CW3TLabogko | cardiac POCUS | split_screen | 330 | 完成 | 14 | 0 | 4 | 3 | 2 | 2 | 1 | 2 | 1 | 3 |
| 8 | SWzpcc4ZR-U | inguinal / femoral hernia | split_screen | 334 | 跳过 | — | — | — | — | — | — | — | — | — | — |
| 9 | h14Ee2yAmUU | anterior sciatic block | split_screen | 418 | 完成 | 6 | 0 | 1 | 3 | 1 | 1 | 0 | 0 | 0 | 1 |
| 10 | PfxxVXsQsfY | appendix | split_screen | 419 | 跳过 | — | — | — | — | — | — | — | — | — | — |
| 11 | FpJFkPOfNHM | subclavian vein access | split_screen | 439 | 完成 | 5 | 0 | 2 | 2 | 0 | 1 | 0 | 0 | 1 | 1 |
| 12 | qYM2sft8R2I | popliteal nerve block | split_screen | 492 | 完成 | 7 | 0 | 3 | 2 | 1 | 0 | 1 | 0 | 1 | 2 |
| 13 | BwSJCkTBN0c | shoulder | split_screen | 545 | 跳过 | — | — | — | — | — | — | — | — | — | — |
| 14 | vmmrjy1bhEc | IVC / abdominal vasculature | us_main_operator_inset | 114 | 跳过 | — | — | — | — | — | — | — | — | — | — |
| 15 | P3FoSFIrfQA | cardiac apical 4-chamber | us_main_operator_inset | 123 | 跳过 | — | — | — | — | — | — | — | — | — | — |
| 16 | m9s5AD_lBkY | cardiac parasternal long axis | us_main_operator_inset | 134 | 跳过 | — | — | — | — | — | — | — | — | — | — |
| 17 | ClZOJGWUbKo | vascular access: staying centred | us_main_operator_inset | 140 | 完成 | 9 | 0 | 3 | 2 | 1 | 1 | 1 | 1 | 1 | 2 |
| 18 | i53LOORRHW8 | subclavian central line | us_main_operator_inset | 231 | 完成 | 6 | 0 | 2 | 1 | 0 | 1 | 1 | 1 | 1 | 1 |
| 19 | -2RMojgpkuc | lung (curvilinear) | us_main_operator_inset | 233 | 跳过 | — | — | — | — | — | — | — | — | — | — |
| 20 | e255Gus4v5Q | thoracic scan | us_main_operator_inset | 234 | 跳过 | — | — | — | — | — | — | — | — | — | — |
| 21 | ltEmNQ6yzi4 | transvaginal pelvic | us_main_operator_inset | 252 | 完成 | 4 | 0 | 1 | 1 | 1 | 0 | 0 | 1 | 0 | 1 |
| 22 | tMpjaozbegU | in-plane needle guidance tip | us_main_operator_inset | 274 | 完成 | 16 | 0 | 5 | 3 | 2 | 2 | 2 | 2 | 2 | 3 |
| 23 | DwtvZ0tC9ng | femoral nerve block | us_main_operator_inset | 358 | 跳过 | — | — | — | — | — | — | — | — | — | — |
| 24 | WrsrvingZGI | VExUS | us_main_operator_inset | 494 | 完成 | 19 | 0 | 6 | 3 | 3 | 3 | 2 | 2 | 3 | 3 |
| 25 | 7zLJdQSOFvM | femoral central line (Clarius) | operator_main_us_overlay | 159 | 完成 | 14 | 0 | 5 | 3 | 1 | 2 | 1 | 2 | 2 | 3 |
| 26 | CzLE1i4NSoU | subclavian landmarks (Clarius) | operator_main_us_overlay | 201 | 完成 | 15 | 0 | 4 | 3 | 2 | 2 | 2 | 2 | 2 | 2 |
| 27 | OKtdZVXtZ0M | cervical / occipital nerve injection | operator_main_us_overlay | 241 | 跳过 | — | — | — | — | — | — | — | — | — | — |
| 28 | VvOMojTqv04 | lung zones | operator_main_us_overlay | 246 | 完成 | 8 | 0 | 3 | 1 | 1 | 1 | 2 | 0 | 1 | 2 |
| 29 | YYk6NP0n6Cs | selected procedure (emergency) | operator_main_us_overlay | 392 | 完成 | 10 | 0 | 2 | 2 | 1 | 1 | 1 | 3 | 1 | 1 |
| 30 | TlckvYhqaFE | full abdominal scan | us_main_operator_inset | 898 | 完成 | 9 | 0 | 2 | 3 | 2 | 1 | 1 | 0 | 1 | 1 |
| 31 | WXlavlEFIaU | vascular access lecture | split_screen | 996 | 跳过 | — | — | — | — | — | — | — | — | — | — |
| 32 | i73ovcEL3OI | abdominal scan windows | operator_main_us_overlay | 1156 | 完成 | 12 | 0 | 4 | 3 | 1 | 2 | 1 | 1 | 2 | 2 |
| 33 | Cg8Mzbc4TBY | simulator echo (ICU) | us_main_operator_inset | 1785 | 跳过 | — | — | — | — | — | — | — | — | — | — |
| 34 | agjYuidgF1I | biceps / elbow (MSK) | us_main_operator_inset | 410 | 完成 | 13 | 0 | 5 | 3 | 1 | 1 | 1 | 2 | 3 | 2 |
| 35 | 3KU5M5DP7n8 | gallbladder location | us_main_operator_inset | 157 | 完成 | 6 | 0 | 3 | 1 | 1 | 0 | 1 | 0 | 2 | 1 |
| 36 | n1mBWAfssWU | distal biceps tendon, ventral approach (Clarius) | tablet_us_probe_closeup | 303 | 跳过 | — | — | — | — | — | — | — | — | — | — |
| 37 | BFYTQ2LQhQo | lower extremity DVT (Clarius) | tablet_us_probe_closeup | 324 | 完成 | 7 | 0 | 2 | 2 | 2 | 0 | 1 | 0 | 1 | 1 |
| 38 | uGVotAFk3uY | gallbladder via kidney | us_operator_side_by_side | 156 | 完成 | 8 | 0 | 3 | 2 | 1 | 1 | 1 | 0 | 2 | 1 |
| 39 | PHcS5lpftaY | DVT compression technique (Clarius) | operator_main_us_overlay | 84 | 跳过 | — | — | — | — | — | — | — | — | — | — |
| 40 | xuIcltzKkSY | gallbladder scanning technique (Clarius) | operator_main_us_overlay | 106 | 完成 | 10 | 0 | 3 | 3 | 1 | 1 | 1 | 1 | 1 | 2 |
| 41 | 2nyZ-As-Mfs | infraspinatus tendon (shoulder) | us_main_operator_inset | 168 | 跳过 | — | — | — | — | — | — | — | — | — | — |
| 42 | mpFGdgvzKAI | distal biceps tendon, lateral approach (Clarius) | tablet_us_probe_closeup | 137 | 跳过 | — | — | — | — | — | — | — | — | — | — |
| 43 | 7TT1lTv83Fc | bedside gallbladder (Stanford) | operator_us_split | 226 | 完成 | 9 | 0 | 3 | 3 | 1 | 1 | 1 | 0 | 1 | 2 |
| 44 | wsxXpEBzG6s | superficial chest / pleura and ribs (Minardi) | operator_inset_us_split | 72 | 完成 | 12 | 10 | 3 | 5 | 2 | 1 | 1 | 0 | 1 | 2 |
| 45 | 4lbJ6IrgY2Y | tarsal tunnel structures (SMUG) | us_main_operator_inset | 95 | 完成 | 12 | 9 | 4 | 4 | 1 | 2 | 1 | 0 | 1 | 3 |
| 46 | _lp1rKuqzsk | adductor canal block (Practical Anesthesia Tec… | us_main_operator_inset | 158 | 完成 | 11 | 8 | 3 | 3 | 2 | 2 | 1 | 0 | 0 | 3 |
| 47 | XgWN-ACbHPE | transversus abdominis plane (TAP) block (Pract… | operator_us_split | 156 | 完成 | 14 | 12 | 4 | 4 | 2 | 3 | 1 | 0 | 2 | 2 |
| 48 | 8zsVpzMDNg0 | radial nerve, upper arm to elbow (Peter, Butte… | split_screen | 512 | 完成 | 23 | 20 | 6 | 4 | 5 | 2 | 3 | 3 | 3 | 3 |
| 49 | sIYPHKlFcwY | supraclavicular brachial plexus block (InterAn… | us_operator_side_by_side | 218 | 完成 | 11 | 9 | 3 | 4 | 2 | 1 | 1 | 0 | 1 | 2 |
| 50 | r8egrNqH2YU | carotid and vertebral artery Doppler protocol… | split_screen | 694 | 完成 | 21 | 18 | 6 | 4 | 4 | 1 | 3 | 3 | 3 | 3 |
| 51 | 3ILSwhP0oGE | anterior hip, iliopsoas and rectus femoris (MS… | us_operator_side_by_side | 328 | 完成 | 18 | 15 | 5 | 5 | 3 | 3 | 2 | 0 | 2 | 3 |
| 52 | axb43FislWo | eFAST protocol: abdomen, pelvis and chest wind… | us_main_operator_inset | 769 | 完成 | 20 | 17 | 5 | 4 | 3 | 4 | 2 | 2 | 2 | 3 |
| 53 | Sk28k_od8fk | thyroid ultrasound protocol (Educational Ultra… | split_screen | 283 | 完成 | 18 | 15 | 5 | 4 | 3 | 1 | 3 | 2 | 2 | 3 |
| 54 | 9R9EDOborTI | shoulder: long head of biceps and supraspinatu… | us_operator_side_by_side | 490 | 完成 | 18 | 15 | 6 | 5 | 4 | 1 | 1 | 1 | 3 | 3 |
| 55 | 0Em45XUe2AM | thoracic paravertebral block, transverse in-pl… | operator_us_split | 254 | 完成 | 9 | 7 | 3 | 3 | 1 | 2 | 0 | 0 | 1 | 2 |
| 56 | kR_SY3E8rPE | obstetric third trimester: locate fetus and pl… | operator_main_us_overlay | 104 | 完成 | 11 | 9 | 3 | 3 | 2 | 1 | 1 | 1 | 1 | 2 |
| 57 | mWaveK-ajn0 | first trimester fetal viability (Clarius) | operator_main_us_overlay | 86 | 完成 | 16 | 14 | 4 | 3 | 2 | 2 | 2 | 3 | 2 | 2 |
| 58 | jaOdUB2OPkM | cardiac parasternal short axis scanning techni… | operator_inset_us_split | 117 | 完成 | 14 | 11 | 5 | 3 | 1 | 2 | 2 | 1 | 2 | 3 |
| 59 | Xc5l6AO1C5U | transabdominal ovaries (Kheang Koy) | us_operator_side_by_side | 79 | 完成 | 19 | 16 | 6 | 3 | 2 | 3 | 2 | 3 | 3 | 3 |
| 60 | _SMy4k98-LA | abdominal aorta and pancreas scanning techniqu… | operator_inset_us_split | 247 | 完成 | 13 | 11 | 3 | 4 | 2 | 1 | 1 | 2 | 1 | 2 |
| 61 | n_esn8lMxKw | PENG block for hip pain (NYSORA - Education) | operator_main_us_overlay | 247 | 完成 | 8 | 8 | 1 | 3 | 1 | 2 | 1 | 0 | 1 | 0 |
| 62 | 0fJU-vB3cJU | wrist extensor compartments, intersection synd… | us_main_operator_inset | 345 | 完成 | 14 | 11 | 5 | 3 | 2 | 1 | 2 | 1 | 2 | 3 |
| 63 | 4rXFEk9KUTE | kidney and bladder scanning technique (Joseph… | operator_inset_us_split | 205 | 完成 | 16 | 13 | 5 | 3 | 2 | 3 | 2 | 1 | 2 | 3 |
| 64 | 3FY_ceCDm7o | ankle block: tibial, deep peroneal, superficia… | us_operator_side_by_side | 428 | 完成 | 13 | 12 | 2 | 5 | 2 | 4 | 0 | 0 | 1 | 1 |
| 65 | e7KBjzsFFG8 | transabdominal pelvis scanning technique (Jose… | operator_inset_us_split | 137 | 完成 | 14 | 11 | 3 | 3 | 2 | 3 | 1 | 2 | 1 | 2 |
| 66 | -RrN2G9YBjA | cardiac parasternal long- and short-axis scann… | operator_main_us_overlay | 128 | 完成 | 12 | 10 | 3 | 3 | 2 | 2 | 1 | 1 | 1 | 2 |
| 67 | 2F54SVismNY | left kidney ultrasound (Clarius) | tablet_us_probe_closeup | 78 | 完成 | 7 | 6 | 2 | 2 | 0 | 1 | 1 | 1 | 1 | 1 |
| 68 | 5btyrsWv8WA | POCUS of the abdominal aorta (Clarius Mobile H… | operator_main_us_overlay | 394 | 完成 | 7 | 7 | 0 | 4 | 1 | 1 | 0 | 1 | 0 | 0 |
| 69 | Dj80q8PGea8 | rectus femoris tendon ultrasound (Clarius) | operator_main_us_overlay | 198 | 完成 | 12 | 10 | 3 | 3 | 2 | 2 | 1 | 1 | 1 | 2 |
| 70 | m4UH3WN9Wtk | gastrointestinal tract survey scan (Medmastery) | operator_us_split | 239 | 完成 | 12 | 9 | 4 | 4 | 2 | 1 | 1 | 0 | 1 | 3 |
| 71 | gN9VOlRfNag | renal ultrasound for microhematuria (Clarius) | operator_main_us_overlay | 201 | 完成 | 17 | 14 | 6 | 3 | 3 | 1 | 1 | 3 | 3 | 3 |
| 72 | IsJeMgxTFMU | pancreas ultrasound exam (Medmastery) | operator_us_split | 179 | 完成 | 18 | 14 | 6 | 3 | 3 | 3 | 2 | 1 | 2 | 4 |
| 73 | eUkzZ6BmzWI | knee effusion check, suprapatellar sagittal vi… | operator_main_us_overlay | 180 | 完成 | 12 | 11 | 2 | 3 | 2 | 2 | 1 | 2 | 1 | 1 |
| 74 | YR-fj6WJtf8 | Achilles tendon assessment for primary care (C… | operator_main_us_overlay | 280 | 完成 | 15 | 13 | 3 | 3 | 3 | 2 | 1 | 3 | 1 | 2 |
| 75 | J5gRFeZ7cZU | liver ultrasound survey (Medmastery) | operator_us_split | 336 | 完成 | 19 | 16 | 6 | 3 | 3 | 3 | 2 | 3 | 2 | 3 |
| 76 | PnoPvJXhanI | first trimester pregnancy scan on a model (Cla… | operator_main_us_overlay | 151 | 完成 | 18 | 15 | 5 | 3 | 3 | 3 | 2 | 2 | 2 | 3 |
| 77 | oFthY2lo53Q | appendix ultrasound scan (Clarius) | operator_main_us_overlay | 172 | 完成 | 10 | 9 | 2 | 3 | 1 | 2 | 1 | 1 | 1 | 1 |
| 78 | 7xxUhQs_Vss | appendix ultrasound scan (Clarius) | operator_main_us_overlay | 110 | 完成 | 12 | 11 | 3 | 4 | 2 | 1 | 2 | 1 | 1 | 1 |
| 79 | EUPi7bannio | renal and bladder ultrasound for primary care… | operator_main_us_overlay | 509 | 完成 | 16 | 13 | 6 | 2 | 2 | 2 | 2 | 3 | 2 | 3 |
| 80 | OXkp2zjdeew | lung ultrasound in a primary care setting (Cla… | operator_main_us_overlay | 552 | 完成 | 20 | 17 | 7 | 3 | 3 | 2 | 3 | 3 | 3 | 3 |
| 81 | GTcUCF9svso | right kidney scan (Clarius) | operator_main_us_overlay | 70 | 完成 | 7 | 6 | 2 | 2 | 1 | 2 | 0 | 0 | 1 | 1 |
| 82 | HkegFQhONO8 | pancreas scanning technique, long section then… | us_operator_side_by_side | 112 | 完成 | 12 | 10 | 4 | 3 | 2 | 1 | 1 | 2 | 1 | 2 |
| 83 | KhOMw_x5JgY | Achilles tendon scanning, lengthwise and cross… | operator_main_us_overlay | 89 | 完成 | 16 | 14 | 4 | 3 | 3 | 3 | 2 | 2 | 1 | 2 |
| 84 | ZARLJu9ouqg | first-trimester gestational age scan, bladder… | operator_main_us_overlay | 88 | 完成 | 13 | 11 | 4 | 3 | 2 | 1 | 1 | 3 | 1 | 2 |
| 85 | tsV1xiQUQoE | Gallbladder scanning, lengthwise and cross-sec… | operator_main_us_overlay | 87 | 完成 | 13 | 11 | 4 | 3 | 1 | 3 | 2 | 1 | 1 | 2 |
| 86 | eJDnGh8f87U | Medial knee ultrasound: MCL over the joint gap… | operator_main_us_overlay | 256 | 完成 | 14 | 11 | 5 | 2 | 2 | 1 | 3 | 2 | 1 | 3 |
| 87 | co0F5_HewXU | First-trimester intrauterine pregnancy: bladde… | operator_main_us_overlay | 91 | 完成 | 12 | 9 | 5 | 2 | 2 | 1 | 2 | 1 | 1 | 3 |
| 88 | in9jysNSU5o | Right kidney ultrasound: supine and side-lying… | operator_main_us_overlay | 112 | 完成 | 14 | 11 | 5 | 3 | 2 | 1 | 2 | 2 | 1 | 3 |
| 89 | vEEQgToysqk | Lateral hip POCUS: greater trochanter, gluteus… | operator_main_us_overlay | 410 | 完成 | 13 | 10 | 5 | 3 | 2 | 1 | 2 | 1 | 1 | 3 |
| 90 | qs0_Z5iODnk | Point-of-care compression ultrasound of the le… | us_operator_side_by_side | 183 | 完成 | 15 | 13 | 5 | 2 | 2 | 2 | 2 | 3 | 2 | 2 |
| 91 | gesaL7eqWpE | Upper extremity DVT protocol: jugular, subclav… | split_screen | 570 | 完成 | 21 | 17 | 8 | 3 | 3 | 2 | 3 | 3 | 3 | 4 |
| 92 | FOwGynbxnx8 | Renal artery duplex protocol: aorta and renal… | split_screen | 577 | 完成 | 21 | 18 | 8 | 3 | 3 | 2 | 3 | 3 | 4 | 3 |
| 93 | uQO6DxfHTkw | Ultrasound-guided glenohumeral joint injection… | us_main_operator_inset | 203 | 完成 | 16 | 13 | 6 | 3 | 3 | 3 | 2 | 0 | 2 | 3 |
| 94 | fX_uupfw-Lw | Interscalene brachial plexus block scanning: s… | us_main_operator_inset | 350 | 完成 | 16 | 13 | 6 | 3 | 2 | 2 | 2 | 2 | 2 | 3 |
| 95 | kdJ1kciLsn4 | Apical four-chamber view on a volunteer: findi… | split_screen | 381 | 完成 | 16 | 13 | 5 | 3 | 2 | 2 | 2 | 3 | 1 | 3 |
| 96 | YY9-0iG6YAo | AC joint injection on a shoulder specimen: vie… | operator_main_us_overlay | 104 | 完成 | 13 | 10 | 4 | 3 | 2 | 2 | 1 | 1 | 1 | 3 |
| 97 | Qjcvfm1yb5Y | Finger flexor tendons over the MCP, PIP and DI… | us_main_operator_inset | 189 | 完成 | 22 | 17 | 9 | 3 | 3 | 3 | 3 | 2 | 3 | 5 |
| 98 | ueHYcf_-L_U | Femoral nerve block scanning demonstration: sl… | us_main_operator_inset | 299 | 完成 | 17 | 14 | 6 | 3 | 3 | 2 | 2 | 2 | 2 | 3 |
| 99 | izxn8kXvUGk | subxiphoid cardiac view (POCUS 101) | us_main_operator_inset | 105 | 完成 | 10 | 9 | 2 | 2 | 2 | 2 | 1 | 1 | 1 | 1 |
| 100 | p4qTMQZW4sk | abdominal aorta scan, transverse proximal to d… | us_main_operator_inset | 175 | 完成 | 11 | 9 | 2 | 2 | 2 | 2 | 1 | 2 | 0 | 2 |
| 101 | LfsIFvQ7a74 | Diagnostic shoulder ultrasound protocol (POCUS… | operator_us_split | 502 | 完成 | 19 | 16 | 7 | 3 | 3 | 2 | 3 | 2 | 3 | 3 |
| 102 | xTeaKkcuzEk | lumbar midline and interspace for neuraxial bl… | us_operator_side_by_side | 79 | 完成 | 11 | 9 | 3 | 2 | 1 | 1 | 1 | 3 | 1 | 2 |
| 103 | k-NBUrXIeKY | Thyroid and trachea POCUS: transverse thyroid… | us_main_operator_inset | 153 | 完成 | 18 | 15 | 6 | 3 | 3 | 2 | 2 | 3 | 2 | 3 |
| 104 | P8cYLMHjqY8 | Ocular ultrasound basics (POCUS 101): gel stan… | us_main_operator_inset | 223 | 完成 | 15 | 12 | 6 | 2 | 1 | 2 | 3 | 3 | 1 | 3 |
| 105 | UgXIFgn_vu8 | Elbow MSK scanning (SMUG): distal biceps, medi… | us_operator_side_by_side | 746 | 完成 | 20 | 17 | 7 | 3 | 3 | 2 | 3 | 3 | 3 | 3 |
| 106 | MqEDUAFaPDI | Adult lateral hip tendons, probe positioning:… | us_operator_side_by_side | 753 | 完成 | 19 | 16 | 6 | 3 | 3 | 3 | 2 | 3 | 2 | 3 |
| **合计** | | | | 25359 | 89 完成 / 17 跳过 | **1202** | **770** | **370** | **262** | **174** | **158** | **133** | **132** | **139** | **204** |

## 跳过的视频

| 序号 | 视频 | 原因 |
|---|---|---|
| 6 | 0WAV2h2N6MY | 与 J9wzPBJ5vOI 是同一手术素材的重剪版：解说稿相同，场景相同，另加了文字标注、箭头和 X 光幻灯片。 |
| 8 | SWzpcc4ZR-U | Radiology Nation 版式：操作指引文字几乎连续，超声图有结构标注，控制按钮高亮，病例片段带疝类型标题；只凭画面仅能出约 3–4 道弱题。 |
| 10 | PfxxVXsQsfY | Radiology Nation 版式：结肠示意图全程标出探头位置，结构标注和涂色，病例段带 “Appendicitis” 标题。 |
| 13 | BwSJCkTBN0c | Radiology Nation 版式：解剖动画带标注，说明文字几乎连续，超声图有结构标注，病例片段标有左右侧和撕裂类型。 |
| 14 | vmmrjy1bhEc | 每帧有写明探头、模式和切面的文字框，超声图大部分时间标着 “IVC”；超声只有约 75 秒。 |
| 15 | P3FoSFIrfQA | 同系列版式：每次换切面都由文字宣布，有心脏示意图、方法提示和 RV/LV/RA/LA 等结构标注。 |
| 16 | m9s5AD_lBkY | 同系列版式：切面文字框、探头方向箭头、检查要点提示和 LV/RV/AO/LA 等结构标注；超声约 70 秒，大部分有标注。 |
| 19 | -2RMojgpkuc | 超声标注几乎覆盖所有结构；无标注片段多为重复的肋间切面或探头离皮画面，只能出约 3–5 道弱题。 |
| 20 | e255Gus4v5Q | 前胸肺部表现、膈肌等全程标注，另有带文字的 B 线示例和信息框；只有一小段侧胸扫查可用。 |
| 23 | DwtvZ0tC9ng | 手机斜拍显示器，红色激光笔在 77–118 秒和 138–277 秒几乎持续指点；287–291 秒幻灯片标出动脉、神经、筋膜和进针路径。 |
| 27 | OKtdZVXtZ0M | 平板超声叠加画面小，只有平直低对比度的肌层；针只在 55–62 秒隐约可见，无药液扩散，也无清楚的解剖事件；只剩显示状态变化可考。 |
| 31 | WXlavlEFIaU | 讲课版式，一半以上是标题页和示意图；超声片段大多带红/蓝色血管轮廓、鼠标指针或 “BASILIC” 标注，且多为短循环；干净可用的题只有约 4–5 道。 |
| 33 | Cg8Mzbc4TBY | 一半以上是模拟器合成的线条画面，旁边始终显示 3D 探头模型；真实心超多为存档回放，带频谱和测量数值框，切面跳换、非连续扫查，答案多可直接读自文字。 |
| 36 | n1mBWAfssWU | Clarius 平板版式，讲者的红色触摸标记几乎全程停在超声图上（49–294 秒），只有 39–48 秒和零星单秒无红点；按现行规则只剩 1–2 道弱题，切面变化也少。讨论过对指针类提示放宽规则，暂未采纳。 |
| 39 | PHcS5lpftaY | 84 秒短片，超声只有约 41 秒；探头几乎一直移动，切面每 1–3 秒就变，分不清压迫和探头移动；平板超声区小且对比度低，只能出 3–4 道单一切面的弱观察题。 |
| 41 | 2nyZ-As-Mfs | 讲者用彩色涂色和文字标注了两种主要切面的关键结构（31–36、45–56、77–82、93–95、116–118 秒），45–82 秒还有显示探头位置的骨骼模型示意图；其余是相似的层状肌肉纹理、探头缓慢漂移，几乎没有可定起点的事件，只能出 2–3 道弱题。 |
| 42 | mpFGdgvzKAI | 与第 36 个同一系列；红色触摸标记几乎全程在超声图上（49–57、59–88、100–128 秒），只有 58 秒和 89–99 秒无红点，切面几乎不变，只能出 1–2 道弱题。 |

跳过的 17 个都在 2026-12-07 前处理完；之后新增的视频全部保留出题。

## 观察与问题（2026-12-07 前的总结）

- **题量随版式和内容下降。** 没有字幕、只有音频解说的视频，可核对的事件少；正常解剖的连续扫查（如第 30 个，近 15 分钟只出 9 题）稳定切面很少。不足的原因都写在 `qa_coverage` 里。
- **叠加泄露是删改题的主要原因。** Clarius 系列（第 25–29 个）的讲者频繁用触摸标记指点，第 30 个有轨迹球指针；题目要么提前到标记出现之前，要么改问标记没指过的特征。
- **多事件题最少（21 道）。** 计数常因“空白 / 较暗”“闪现大小”等界定不清而无法干净计数；按“不凑数”原则，这类不出题。
- **Codex 复核常改的地方：**
  - 起点秒和 WAIT 理由（例如第 29 个蓝色“充满大部分”从 204 改到 205 秒）；
  - 答案窗在下一个标记前结束；
  - 显示 / 设备变化不算同一结构的比较（§2.3），读屏幕数字或幻灯片不算超声发现（§2.2）；
  - 操作题必须由当前图像驱动（§2.5）；
  - 过强或说反的描述（例如第 30 个中央圆形暗点与周围暗区的大小关系）。

## 待处理

- 候选视频已全部处理，没有待出题的视频。
- 42 道题带 `review_flag`，需要再看帧的地方写在各题的 `review_flag` 里，留待人工复核时一起看。
- 全部 1202 道题仍为 `review: unverified`，尚无人工复核。
- 选择题只覆盖后加的 63 个视频：最早的 26 个视频（276 道开放题）还没有选择题；63 个视频中也有部分开放题没有配套选择题（共 770 / 926）。
- 器官检查轨暂停，用户要求先不做。

## 文件位置

根目录：`/dss/mcmlscratch/04/ge75vid2/haoyu/live-ultrasound-video-understanding/cluster_data/benchmark_sbs/`

| 文件 | 内容 |
|---|---|
| `qa.jsonl` | 主集开放题（由 `tools/qa_author.py .` 合并生成） |
| `videos.jsonl` | 保留视频的信息、叠加区间、`qa_coverage` |
| `video_order.jsonl` | 全部候选视频的 rank、状态 |
| `knowledge_answerable.json` | 知识可答题的标注依据 |
| `clinical_intent.json` | 临床意图标签 |
| `organ_check.jsonl` | 器官检查轨（暂停） |
| `asr/<id>.json` | 解说转写（出题辅助） |
| `frames/{vid}/{t:05d}.jpg` | 1 fps 对齐帧 |
| `batches/qa_sbs_<x>_claude_v1/` | 每个视频的批次：`qa.jsonl`、`mcq.jsonl`、`README.md`（复核记录） |
| `quality_check/` | GPT-6.2 复核请求与结果、worklist |
| `tools/qa_author_<x>.py`、`tools/mcq_<x>.py` | 每个视频的出题和选择题脚本 |
| 网页数据 `cluster_data/benchmark_site/data*.json` | 浏览站点数据，含选择题 `mcq` |

出题提示和子代理说明见 `docs/qa_pipeline/`。操作日志见根目录 [`programs.md`](../programs.md)。
