# 流式超声 benchmark：出题流程、prompt 和规则

这个目录放出题流程用到的全部 prompt 和说明。规则本身仍以 `docs/BENCHMARK_RULES_zh.md` / `_en.md` 为准（两份同步）。

| 文件 | 用途 |
|---|---|
| `../BENCHMARK_RULES_zh.md`、`../BENCHMARK_RULES_en.md` | 出题规则：题型、时间窗、写法、防泄露、数据格式、选择题、API 审核 |
| `author_brief.md` | 出题子代理的说明（第 1 步） |
| `gpt_review_prompt.md` | GPT-6.2 审核的系统 prompt 和输出格式快照（第 2、4 步），由 `export_gpt_prompt.py` 从 `scripts/qa_quality_check.py` 生成 |
| `fix_brief.md` | 复核修正子代理的说明（第 3 步） |
| `dispatch_templates.md` | 主会话派给子代理的短消息模板 |

辅助脚本在数据目录 `$B/tools/pipeline/`（`$B` = `cluster_data/benchmark_sbs`）：`srcsheet.py`（原帧裁剪拼图）、`check_intent.py`（检查每题的临床意图标签）、`make_worklist.py`（整理没通过的题）、`merge_registry.py`（并入主集）。子代理的工作文件放 `cluster_data/qa_work/`。

每道题除了 7 种题型之一，还要标一个临床意图 `clinical_intent`（规则 §2.8：切面到位、异常提醒、动态检查、跨切面整合、跟踪、流程、纯外观）。标签不改变判分，用来引导出题和分项报告；出题子代理写在批次目录的 `clinical_intent.json`，合并时 `merge_registry.py` 自动并入 `$B/clinical_intent.json`。

## 流程（2026-12-10 起）

1. **出题**：每个视频一个新子代理，按 `author_brief.md` 在 1 fps 决策秒、原分辨率帧上出开放题，并自己写选择题。不调用 API。
2. **GPT-6.2 第一轮**：主会话运行 `scripts/qa_quality_check.py`，所有开放题按 1 fps 各审一次。
3. **Claude 复核修正**：`python $B/tools/pipeline/make_worklist.py <tag>` 整理没 pass 的题（只有 `evidence_not_minimal` 的算 pass），交给新子代理按 `fix_brief.md` 以 2 fps 裁定：接受、换个改法、驳回或删题，同步改选择题；拿不准的写进 `gpt_r2_request.json`。
4. **GPT-6.2 第二轮**：只审 `gpt_r2_request.json` 里的题，加 `--fps 2`。
5. **Claude 定稿**：第二轮仍有问题的，主会话对照画面最终裁定，不再调用。
6. **合并**（需用户同意）：见下。

每题 GPT 调用最多 2 次（含重试，`max_retries=0`），记在 `$B/quality_check/api_calls.jsonl`，超过上限脚本拒绝调用。只有主会话调用 API，子代理不调用。

## 命令

```bash
source /dss/dsshome1/04/ge75vid2/miniconda3/etc/profile.d/conda.sh; conda activate ultrasound
cd /dss/dsshome1/04/ge75vid2/haoyu/live-ultrasound-video-understanding; export PYTHONPATH=$PWD
B=cluster_data/benchmark_sbs; STAGE=<任意临时目录>/<tag>

# 审核前准备：qa.jsonl + frames 链接 + qa_clips.jsonl
mkdir -p $STAGE && ln -sfn $(realpath $B)/frames $STAGE/frames && cp $B/batches/qa_sbs_<tag>_claude_v1/qa.jsonl $STAGE/
(cd $B && python tools/qa_clips.py $STAGE)

# 第一轮（1 fps）/ 第二轮（2 fps，只审指定题）
python scripts/qa_quality_check.py --root $STAGE --output $B/quality_check/gpt-6.2-sol_<tag> --workers 10
python scripts/qa_quality_check.py --root $STAGE --output $B/quality_check/gpt-6.2-sol_<tag>_r2 --fps 2 --qa-id=<VID>/Q05
```

## 合并进主集

1. `python $B/tools/pipeline/merge_registry.py $B <tag> <rank>`（rank 接着 `video_order.jsonl` 往后排）。
2. 把这个视频的知识类标记从 `knowledge_answerable_pending.json` 移进 `knowledge_answerable.json`。
3. 视频若在 `video_layout/youtube_discovery/crawl_20261209/train_ids.txt`，移到 `bench_ids.txt`。
4. 在 `$B` 里重建：`tools/claude_segments.py .`、`claude_captions.py .`、`qa_author.py .`（errors 必须为 []）、`qa_clips.py .`。
5. 本地网站：在 `cluster_data/benchmark_site/tools/build_local.py` 的 `NEW` 里加一条，运行它；网页底稿和 artifact 同步的方法见 `cluster_data/benchmark_site/README.md`。
6. 更新统计：规则 §2（中英）、artifact 的分类卡片（只改数字，用 edit_version）、本地 index.html。
7. 记到 `programs.md`。

## 复核记录放在哪

每个批次 `<tag>` 的中间过程都留档，路径相对 `$B`：

| 内容 | 位置 |
|---|---|
| 第一轮 GPT 结果（每题一个 JSON，含逐项 verdict、summary、suggested_fix） | `quality_check/gpt-6.2-sol_<tag>/` |
| 第一轮送审时的题目原文 | `quality_check/gpt-6.2-sol_<tag>/reviewed_input_qa.jsonl` |
| 待处理清单 | `quality_check/worklists/<tag>.json` |
| 逐条处理决定（接受/调整/驳回/删除及理由）和主会话定稿 | `batches/qa_sbs_<tag>_claude_v1/gpt_review_r1.md` |
| 修改前的出题脚本 | `../qa_work/<tag>_gptfix/` |
| 第二轮请求和结果 | `batches/qa_sbs_<tag>_claude_v1/gpt_r2_request.json`、`quality_check/gpt-6.2-sol_<tag>_r2/`（含 `reviewed_input_qa.jsonl`） |
| 每题调用次数 | `quality_check/api_calls.jsonl` |
| 定稿版本 | `batches/qa_sbs_<tag>_claude_v1/qa.jsonl`、`mcq.jsonl` |

送审时，把 `qa.jsonl` 复制到 `gpt-6.2-sol_<tag>[_r2]/reviewed_input_qa.jsonl`。不要只留在会话 scratch 里。
