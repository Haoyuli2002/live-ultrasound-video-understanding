# source streamready_repro/ultrasound/env.sh  -- environment for the ultrasound reproduction
# venv on scratch that inherits the `ultrasound` conda env (torch 2.13, transformers 5.14)
# plus omegaconf, iopath, decord, webdataset for the vendored LAVIS imports.
source /dss/dsshome1/04/ge75vid2/miniconda3/etc/profile.d/conda.sh
conda activate ultrasound
source /dss/mcmlscratch/04/ge75vid2/haoyu/envs/streamready_q35/bin/activate
export SR_ROOT=/dss/dsshome1/04/ge75vid2/haoyu/live-ultrasound-video-understanding/streamready_repro
export PYTHONPATH=$SR_ROOT
export HF_HOME=/dss/mcmlscratch/04/ge75vid2/haoyu/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_NO_TF=1
export TRANSFORMERS_VERBOSITY=error PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export QWEN35_PATH=$(ls -d /dss/mcmlscratch/04/ge75vid2/haoyu/hf_cache/hub/models--Qwen--Qwen3.5-4B/snapshots/* | head -1)
export QFORMER_INIT=/dss/mcmlscratch/04/ge75vid2/torch_cache/hub/checkpoints/instruct_blip_vicuna7b_trimmed.pth
export BENCH=/dss/mcmlscratch/04/ge75vid2/haoyu/live-ultrasound-video-understanding/cluster_data/benchmark_sbs
export SR_EXP=/dss/mcmlscratch/04/ge75vid2/haoyu/live-ultrasound-video-understanding/cluster_data/experiments/streamready_repro
export SR_FEATS=$SR_EXP/features_qwen35_4b_256
