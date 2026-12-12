---
name: gpu-throughput
description: 在 LRZ 集群上让训练/评测把 CPU 和 GPU 用满：先测瓶颈，再选卡、定 batch size、并行解码预取、显存估算、Slurm 分配与续跑。Use when launching, tuning or diagnosing any training, evaluation, holdout, indexing or benchmark replay job ("GPU 利用率低", "能提高 bs 吗", "太慢", "换卡", "显存够不够", "OOM", "throughput", "batch size").
---

# 把 CPU 和 GPU 用满（本项目的做法）

原则：**先测，再改**。不要凭感觉加 batch size。每一步都记进 `programs.md`。

## 1. 先判断瓶颈在哪

在作业里采样，不要只看日志：

```bash
srun --jobid=<JOB> --overlap -n1 bash -c 'for i in $(seq 8); do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; sleep 1; done; top -bn1 -u $USER | head -20'
sstat -j <JOB>.<STEP> --format=JobID,AveCPU,MaxRSS,MaxDiskRead
```

| 现象 | 瓶颈 | 去看第几节 |
|---|---|---|
| GPU 多数 0%，主 python 进程 ~100%，worker 空闲 | 主进程的 CPU 预处理（processor resize、np.load、tokenize） | 3 |
| GPU 多数 0%，解码进程 200–400% | 视频解码 | 3 |
| GPU 接近 100%，显存还有富余 | GPU 计算，可以试更大 batch | 4 |
| GPU 60–90% 来回跳，CPU 还有空闲，每个进程日志里编码时间占大头、等输入时间很少 | 每个 GPU 进程是串行流水线（解码→编码→写盘），写盘和拷贝时 GPU 空着 | 3a |
| GPU 接近 100%，显存接近满 | 已经用满；要更快只能换卡 | 2 |
| 日志很久不动、CPU 也低 | I/O 或在等锁/等待段（例如脚本里的 `while ...; sleep`） | 查脚本 |

吞吐要用**整体**口径算：完成数 / 墙钟时间（含解码），不要只看单次前向。

## 2. 选卡

```bash
for p in mcml-dgx-a100-40x8 mcml-hgx-a100-80x4 mcml-hgx-h100-94x4; do
  sinfo -p $p -N -h -O "NodeList:16,StateCompact:8,Gres:20,GresUsed:40"; done
sinfo -p mcml-hgx-a100-80x4-mig -N -h -O "NodeList:20,GresUsed:120"
```

- MIG `3g.40gb` 只有约 3/7 张 A100 的算力。计算密集的训练别放在 MIG 上：2B v2 训练在 MIG 上 11.9 s/步，换到整张 A100 40GB（DGX）是 6.4 s/步。
- DGX A100 40GB 和 HGX A100 80GB 算力相同。80GB 只在需要更大 batch 或模型放不下时才值得等。
- 一个 GPU 上可以同时跑两个进程，条件是两者峰值显存之和小于容量（例如 9B OVO 评测峰值 21 GB，可以和一个小任务共用 40GB）。
- 申请前先问用户（不用 sbatch）。用 `salloc --no-shell`，再用 `srun --jobid=<J> --overlap` 起步骤；`-c` 和 `--mem` 写清楚。
- CPU 按分区默认值申请（`scontrol show partition <p>` 里的 `DefCpuPerGPU`，乘以 GPU 数），不要少要：DGX A100 40GB 每卡 30，HGX A100 80GB 和 H100 每卡 20，MIG 每份 5。作业运行中不能再加 CPU，少要了只能重新申请再挪。
- 先比较作业剩余时间和 ETA（`scontrol show job <J> | grep -o 'TimeLimit=[^ ]*\|RunTime=[^ ]*'`）。不够就提前排续跑作业，或换更快的卡。

## 3. CPU：并行解码 + 有界预取，让 GPU 不等

- 解码/预处理放进 **8–10 个并行 worker 进程**（按分到的 CPU 数定），一次预取后面几个样本。
- worker 要在 **import torch / 建 CUDA 之前**用 `fork` 启动（`multiprocessing.get_context('fork').Pool(n)`）。之后不要用 spawn/forkserver：它们会重新执行脚本顶层代码（重新加载模型）。
- 预取窗口要有上限（例如 6–8 个视频），不能一次把全部任务交给 `imap`，否则临时帧会占满磁盘。每个样本用自己的临时目录，用完就在 `finally` 里删掉。
- **预处理也放进 worker**，主进程只做 `torch.load` → `.to(cuda)` → `generate`。解码并行之后，主进程里的 `processor(...)`（把原尺寸帧缩放成 patch）会成为新的单线程瓶颈；只给主进程加线程（`torch.set_num_threads(8)`）实测没用。正确做法是让 worker 调用同一段 processor 代码，把结果 `torch.save` 到样本的临时目录。worker 的线程数保持小（解码库 `thread_count` 2–4，torch 2）。
- worker 数按分配定：`min(10, cpus-2)`。Python 重的解码用进程；sqlite 和 I/O 读取用线程池。结果顺序要确定。
- **不要**把并行 worker 拆成多个 `srun --overlap` 步骤。12-08 的 8 个 OVO 步骤全被绑在 16 个 CPU 里的同 2 个上，每个只用到 25%，约 2 帧/秒。正确做法是一个步骤拿全部 CPU，再用 `taskset` 给每个 worker 绑核，达到 49 帧/秒。用 `taskset -cp <pid>` 核对。
- 12-08 的另外两个反例：串行 BLIP 特征提取只用了 12 个 CPU 中约 1.8 个，H100 约 30%；holdout 用 BS2 加单线程 sqlite 读，GPU 约 38%。
- 线程总数 ≈ 分到的 CPU 数：workers × 每个的解码线程 + 主进程线程。
- 训练端用现成参数：`--prefetch-workers`（检索打分走 GPU 时不能用）、`--video-group`（按长度把相近视频放一组，减少 padding）、`--max-batch-tokens`（动态 token 预算）。
- 预取后仍可能出现"队头阻塞"：主进程在等一个特别长的视频解码，其他 worker 已经做完、在等窗口。这时看 worker 是否大多空闲。办法是减少每个视频的解码量（例如别为了取时间戳把整段视频解码两遍），或者申请时就按分区默认值要足 CPU（DGX 每卡 30）。
- 实测（9B OVO，A100 40GB，12 CPU，BS1）：串行解码 + 主进程预处理约 3.2 题/分钟，GPU 几乎一直 0%；4 个解码进程 + 预取后约 8.7 题/分钟；预处理也挪进 5 个 worker 后约 14 题/分钟（4.4 倍），主进程空闲，worker 把 12 个 CPU 用满。再往上只能要更多 CPU。
- 改法只能改"什么时候算"，不能改"算什么"：帧、预处理、提示、解码参数都不变，结果才能和已有部分合并。改前备份脚本（`*.before_<改动>`）。

## 3a. 离线特征提取 / 建索引：一张卡上跑多个编码进程

用于 `encode_compact.py` 这类"解码视频 → 冻结视觉编码器 → 写 sqlite"的任务（coverage_v1 的 2B/4B/9B 索引都是这样建的）。脚本模板在 `cluster_data/general_video/datasets/onestreamer_1m_1e1de4b/coverage_v1/feature_prep_q35_9b/`：`compact.sh` 用来启动，`compact_controller.py` 负责分核、起 worker、汇总进度，`encode_compact.py` 是单个 worker。

- **先看每个 worker 的计时行再调**。`index pipeline: ... input_wait_s=… encode_and_copy_s=… sqlite_s=…`：
  - `input_wait` 占大头 → 解码跟不上：加读视频线程（`ENCODER_READERS`）或加 CPU。
  - `encode_and_copy` 占大头、`input_wait` 很小 → GPU 是瓶颈。这时看 GPU 利用率，没到 ~100% 就加 worker 进程（`ENCODER_WORKERS`）。多个进程交错，一个在写 sqlite 时另一个在编码，GPU 就不空。
- **瓶颈会随模型和卡变化，每次都要重测**。4B 在 H100 上（3 进程 × 4 读线程）以等输入为主，约 145 帧/秒。9B 在 A100 40GB 上（32 CPU）解码跟得上，瓶颈反而是 GPU：
  - 6 进程 × 4 读线程：合计约 280 帧/秒，GPU 66–91%，CPU 约 60%，显存 20 GB；
  - 8 进程 × 4 读线程：GPU 97–100%，显存 27.9 GB。
  267 万帧约 3 小时。
- **进程数上限看显存**：每个 worker 都有一份视觉编码器，再加一批帧的激活。9B 每个进程约 2.5–3.5 GB（`ENCODER_BATCH=96`，256×256 帧）。先跑 N 个，看 `nvidia-smi` 的显存，再决定加几个。
- **按物理核绑定**。controller 读 `/sys/devices/system/cpu/cpu*/topology`，把同一物理核的两个超线程分给同一个 worker，再用 `taskset` 绑定。32 个 CPU 是 16 个物理核，8 个 worker 就是每个 2 核 4 线程。worker 里 `OMP/MKL/OPENBLAS_NUM_THREADS=1`，读视频线程数约等于分到的物理核数的 2 倍。用 `taskset -cp <pid>` 核对。
- **大模型只取视觉部分**：在 CPU 上先 `drop_language_model()`，再 `.to("cuda")`。否则每个 worker 都会把整个 9B 搬上 GPU，8 份放不下。加载时用文件锁（`fcntl.flock`）让 worker 一个一个加载：每份 9B 在 CPU 上约 18 GB，8 个同时加载会超过分配的 120 GB 内存。
- **每次领取的视频要多**：worker 每轮领取一批视频，等这批最慢的那个写完才领下一批。每批 64 个时，一个长视频会让其他读线程空等：12-12 实测 GPU 平均约 50%，CPU 空闲 30–40%。改成每批 512 个后，GPU 回到约 90%，CPU 空闲约 14%。现象是 `input_wait` 很大，同时 CPU 也空着；单纯加读线程没用（4→6 线程，速度不变）。
- **改进程数代价很小**：每个视频的索引写完才发布（原子替换链接），worker 按 `int(video_id,16) % N` 分片，启动时跳过已完成的视频。所以 `scancel <J>.<step>` 后换一个 N 重启，只丢正在写的那几个视频，再加上几分钟模型加载时间。
- **吞吐要分清两个口径**：`progress.json` 里的 `frames_in_completed_indexes` 只在整段视频写完时才增加，短时间内会偏低（12-12 实测约 200 帧/秒，各 worker 计时行之和约 300 帧/秒）。估 ETA 用它在 10 分钟以上的差值，判断是否跑满用各 worker 计时行之和加 GPU 利用率。
- **不同模型的索引互不覆盖**：共享缓存 `shared_video_indexes/` 的键里包含模型路径。脚本和冻结代码（`code/`）照抄上一次，只改模型路径，预处理就和之前完全一致（1 fps，256×256 补边，uint8 送 GPU 后查表归一化）。
- **磁盘先估算**：每帧 64 个 patch × 输出维度 × 2 字节。4B（2560 维）约 336 KB/帧，9B（4096 维）约 540 KB/帧。coverage_v1 共 267 万帧，9B 约 1.4 TB。

## 4. Batch size

**评测 / holdout / 索引**：只有 GPU 已经是瓶颈时才加 BS。先做小探测：

1. 固定 16 个样本（包含最长的几个），BS = 1, 2, 4, 8 各跑一次；
2. 记录 `infer_qps`、含准备时间的 `amortized_qps`、`peak_reserved_mib`；
3. 检查各 BS 的输出和 BS1 **完全一致**；
4. 选吞吐最高、峰值显存不超过容量 85% 左右的那个。

本项目的实测：
- Qwen3.5-9B OVO（≤64 帧、原尺寸，A100 40GB，没有 FLA 快速路径）：BS1 0.39 qps，BS2 0.27，BS4 0.22，BS8 OOM。变长视频加 padding 反而更慢，所以用 BS1，改去提速 CPU 那一侧。
- 128 帧离线基线（A100 80GB）：9B BS20 峰值 69.5 GiB、0.40 prompts/s，BS24 OOM，吞吐在这附近就饱和了。
- holdout 默认 BS16，OOM 时自动减半。

**训练**：有效 batch 固定（本项目 32），只调 BS × GA 的拆法。
- 2B v2 在 40GB 上 BS8/GA4 在 LM head 处 OOM，改成 BS2/GA16 能跑。
- 4B v2 在 H100 上用 BS4/GA8。
- 改 BS 不改有效 batch 和学习率，不同 run 才可比。
- 用 8-bit Adam（`--adam8bit`）和 BF16 省显存。

## 5. 显存估算

- 从已完成样本的 `peak_reserved_mib` 取最大值和 p99，作为评测的显存底数。
- 训练做 2–3 次更新的探测，测两个 BS，线性外推：峰值 ≈ 固定部分 + 每样本增量 × BS。
  - 例：9B LoRA r128（FP32 AdamW，无激活检查点）BS4 46 GiB、BS8 63.5 GiB → 固定约 28 GiB，每样本约 4.4 GiB。在 40GB 卡上只能 BS1–2，要宽裕就加 8-bit Adam 或激活检查点。
- **探测集要覆盖两种最坏情况**：历史最长的决策点，和序列最长（问题加回答 token 最多）的决策点。只测历史最长会漏掉长回答：12-12 的 9B LoRA v2 在历史最长集上 BS2 只用 35.5 GiB，在随机集上却 OOM，因为其中一条回答约 2,000 token；全量数据最长约 3,600 token。先用 tokenizer 统计全量数据的 p99、p99.9 和最大值，再把最大的几十条做成探测集。
- **大模型在 40GB 卡上先开激活检查点**（`--llm-checkpointing`，逐层重算，结果不变）。9B LoRA r128 v2（8-bit Adam，A100 40GB）实测：
  - 不开：最长历史集 BS1 29.1 GiB、BS2 35.5 GiB、BS4 OOM；最长回答 BS1 也放不下。
  - 开启并加 `--max-batch-tokens 16000`：最长回答集 BS4 30.9 GiB、BS8 32.0 GiB；随机集 BS4 26.5 GiB，每步 1.47 s，每条约 0.37 s。BS8 每条约 0.36 s，GPU 已满，加 BS 不再变快。
  - 开检查点后能用更大的 BS，每条反而比不开时的 BS2（约 0.9 s/条）更快。
- `PYTORCH_ALLOC_CONF=expandable_segments:True` 减少碎片。

## 6. 不丢进度

- 每 100 次更新存一次 `mid.pt`（`--save-every-updates 100`），并且原子写入（先写 `.tmp` 再 rename）。
- 换卡或取消前，**等下一个断点存完**再停（看 `fit/mid.pt` 的修改时间和 `fit/*.tmp` 是否已消失）。存完就停，最多损失几步。
- 评测逐题写结果文件，重启后跳过已完成的题。
- 被杀掉的进程会留下临时目录；清理时只用**字面完整路径**的 `rm`，不要用变量拼的路径。

## 7. 环境变量（本项目常用）

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false   # worker 默认；主进程另用 torch.set_num_threads
PYTORCH_ALLOC_CONF=expandable_segments:True
TMPDIR=<run>/tmp TRITON_CACHE_DIR=<run>/tmp/triton                    # 都放 scratch
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TRANSFORMERS_NO_TF=1
```

## 8. 改完要复测

重启后再采样一次 GPU 利用率和整体吞吐（完成数 / 墙钟）。把前后数字记进 `programs.md`，还没用满就回到第 1 节继续找。

## 9. 启动前检查，和删除目录前检查

12-12 的反例：1,202 题离线评测第一次启动，三个模型、十个 batch size 档位在 16 秒内全部失败。原因是运行脚本里的依赖目录是一个失效的链接（`ModuleNotFoundError: No module named 'decord'`）：17 个训练目录的 `deps` 都链接到同一个 overfit 实验目录，那个目录两天前被当作调试实验删掉了。

启动前：

- 依赖目录用仓库标准的 `results/streamready_e2e_setup/deps`，不要沿用某个旧运行目录里的 `deps` 链接。
- 检查脚本里出现的每个路径真的存在：`test -e`（对链接会跟到目标），或 `find <dir> -maxdepth 3 -xtype l` 列出失效链接。模型快照、数据目录、帧缓存、依赖目录都查。
- 先单独跑一步、看到第一条有效输出，再挂整条链。
- 链式脚本里“失败就减半 batch 再试”的回退只应该对显存不足生效。别的错误（缺模块、路径不存在）换 batch 没用，应当立刻停下：回退前 `grep -q "out of memory" <日志>`，没有就 `exit 1`。
- 失败后清掉这次留下的空输出目录，再重启；否则 `--resume` 会接着一个空的 `config.json` 跑。

删除实验目录前：

- 查有没有别的目录链接到它：`find <实验根目录> -maxdepth 3 -lname '*<目录名>*'`。有就先把链接改到别处，或者不删。
- “overfit”“probe”这类名字不代表没人依赖，早期目录常常放着后来被共用的依赖包和索引。
