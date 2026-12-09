# 通用流式视频训练和评测

通用实验使用 `general_video.train` 和 `general_video.ovo_bench`。两者复用 Event Retrieval 模型实现。超声实验沿用 `event_retrieval.train`、`event_retrieval.eval_overfit` 和 `event_retrieval.parallel_replay`。

| 内容 | scratch 上相对于 `cluster_data/general_video/` 的位置 |
|---|---|
| 通用训练数据、按视频划分的训练和留出清单 | `datasets/` |
| OVO 官方评分实现、标注和视频 | `benchmarks/ovo/` |
| 单次训练、逐轮 checkpoint 和训练日志 | `experiments/event_retrieval/<run>/fit/` |
| 通用视频索引缓存 | `experiments/event_retrieval/shared_video_indexes/` |
| 指定轮次的 OVO 预测和评分 | `experiments/event_retrieval/<run>/ovo/epoch_NNNN/` |
| 历史实验及提交时的冻结脚本 | `archive/` |

在仓库根目录用已安装项目依赖的 Python 执行。集群上可用以下设置查看参数和核验已下载的 OVO 数据。

```bash
GENERAL=$(realpath cluster_data/general_video)
PY=/dss/dsshome1/04/ge75vid2/miniconda3/envs/ultrasound/bin/python
export PYTHONPATH="$PWD:$PWD/StreamReady:$GENERAL/runtime/fastdeps:$GENERAL/runtime/deps"
"$PY" -m general_video.train --help
"$PY" -m general_video.ovo_bench audit
```

训练时将 `--data` 指向 `datasets/` 下包含训练和 `holdout/` 清单的目录，将 `--run` 指向本次实验的 `<run>/fit`。默认采用 Top-5 事件检索、28 帧短期分支与 2 帧直接输入，并对动作和回答做下一 token 预测。预训练 Qwen 和 InstructBLIP 权重由 `--model` 和 `--qformer` 显式指定。每轮保留独立 checkpoint，续训使用同一目录的 `--resume`。

在已有训练结果上，`general_video.ovo_bench infer --run <run> --epoch N` 读取对应轮次，`score --run <run> --epoch N` 汇总该轮预测。OVO 的 12 个子任务和 Overall 与超声 holdout 的时机和回答质量指标分别记录。

已下载的 OneStreamer-Core 和 BLIP-Live 样例位于 `datasets/streaming_qa_annotation_preview_20261208/`，其中 `splits/` 为可读取的清单。2026-12-08 取消的小样本试训存于 `archive/general_4b_28plus2_ovo_20261208_0kpfomka/`，其中的绝对路径记录提交时的环境。

## OneStreamer-Core 首版试验清单

在仓库根目录运行 `python3 -m general_video.prepare_onestreamer`，可从 scratch 已缓存的官方标注和素材索引重建清单。输入在 `cluster_data/general_video/datasets/onestreamer_1m_1e1de4b/`。该命令只生成元数据。每个源视频最多选一个问题，多次响应的指令只保留首答。长提醒从显式等待区间采样早期、中段和末段的决策点，判断能否回答的选择题保留原始选项与字母答案。训练与留出通过源视频标识分组，稳定散列抽样。

- `pilot_v1/config.json` 保存实际配比、校验结果、数据版本、分包名称和体积。
- `pilot_v1/annotation_stats.json` 按原始 JSONL 统计全量记录、来源、媒体类型、首答延迟和已识别的评测重叠。延迟从提问算起，匿名或重编码的评测视频仍可能漏检。
- `pilot_v1/media_plan.jsonl` 列出每个选中 MP4 的分包、包内路径、大小和 SHA-256。媒体应放入数据目录下的 `media/<archive_member>`。开始训练前需要核对文件哈希、解码和时间范围。
- `pilot_v1/decisions/` 和 `holdout/` 内含现有训练 loader 使用的 tasks、samples 和 video_map，另有可回溯到标注行号的 selection。holdout 是本项目自划的验证集。

## OneStreamer 四类均衡训练集

`cluster_data/general_video/datasets/onestreamer_1m_1e1de4b/balanced_200k_v1/train.jsonl` 是官方原生格式的训练标注。四个任务大类各 50,000 条，大类内对合格记录等概率无放回抽样，种子为 20261208，四类混合打乱。每行保留完整的 prompts、timeline、媒体引用及原始元数据。一行可含多个时刻或问答。

同目录下的 `provenance.tsv` 将每条训练记录映射回官方文件和行号，`media_refs.jsonl` 按 collection、媒体类型和原始路径列出素材，`stats.json` 给出来源、子任务数量和文件 SHA-256。视频与帧序列需按来源准备。当前 Event Retrieval 训练入口读取决策点格式，使用此训练集前还需将原始时间轴转换为该格式。

构建脚本为 `python3 -m general_video.prepare_onestreamer_balanced`，使用本地固定版本标注、评测索引和首版试验的验证清单。生成前会检查目标目录，避免覆盖已有版本。

### OneStreamer 的 WAIT/ANSWER 训练标注

`balanced_200k_v1/wait_answer_v2/` 保存从原始训练行转换的决策样本。运行 `python3 -m general_video.onestreamer_decisions` 可在尚无该输出的目录重建。源行号可从任务 ID 的第二段定位，排除行记录在 `excluded.jsonl` 中。媒体下载和各来源的帧序列准备仍需按 `media_plan.jsonl` 完成。

每道问题从其标注提问时刻起接受动作监督。明确的 silence/standby 区间取中点作为 WAIT，标注响应时刻给 ANSWER；连续输出指令可以有多个 ANSWER。有回答的问题在本题最后一次回答后停止取 WAIT。只有等待标注的未触发指令保留显式 WAIT。索引允许读取当前决策时刻之前的可见历史。

非零起点的观察窗口以独立的 `.os-window.json` 引用源视频、起点和终点。媒体准备在清单的 `source_local_path` 放置与原标注时钟一致的素材；索引构建器在源视频上解码，向模型提供窗口内的局部播放时钟。带源时间的原始问答文本保留，提示中提供时间偏移。窗口内的提问和作答可以出现在同一时刻，此时只监督 ANSWER。
