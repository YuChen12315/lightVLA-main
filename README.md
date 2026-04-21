## 1. Installation
1. Create a virtual environment with Python 3.10 and activate it
```bash
conda create -y -n lightvla python=3.10
conda activate lightvla
```
2. Install torch-2.6.0 (compatible with CUDA-12.4 and TorchCodec-0.2.0 on a system with an RTX 4090 GPU)
```bash
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
```
3. (If needed) Install the MPI library (for Ubuntu/Debian) for DeepSpeed training.
```bash
sudo apt-get update
sudo apt-get install -y libopenmpi-dev openmpi-bin
```
4. Install flash-atten. Note that this is a critical step; skipping it may lead to reduced success rates or unstable robot motion.
Before installation, first run the ```nproc``` command to check the number of CPU cores. If it is 32, set ```MAX_JOBS=32```.
```bash
MAX_JOBS=32 pip install flash-attn==2.3.6 --no-build-isolation --verbose
```
5. install the basic dependencies in the main directory
```bash
cd your_home_path/lightvla
pip install -e .
```
6. Install `ffmpeg` in your environment
```bash
conda install ffmpeg=7.1.1 -c conda-forge
```
7. setup DeepSpeed
```bash
accelerate config     
```
You can check this [setup guide](deepspeed_setup_example.txt). The configuration file will be saved at `/your_home_path/.cache/huggingface/accelerate/default_config.yaml`

8. setup transform3d
```bash
pip install transforms3d==0.4.2   
```

## 2. launch multi-GPU training using Accelerator and DeepSpeed
```bash
source /root/miniforge/bin/activate lightvla
export http_proxy=http://192.168.32.28:18000 && export https_proxy=http://192.168.32.28:18000
cd /media_garysu/workspace/lightvla
/root/miniforge/envs/lightvla/bin/accelerate launch \
  --num_processes 1 \
  ./lightvla/scripts/pipeline_lightVLA_base.py \
  --config_file "/home/ps/yu/lightVLA-main/dataset/lightVLA_config/lightVLA_train_config_test.yaml" \
  --stage_id 1 \
  --is_finetune_action_head
```

### 2.2 Stage 2 (For test)
```bash
source /root/miniforge/bin/activate lightvla
export http_proxy=http://192.168.32.28:18000 && export https_proxy=http://192.168.32.28:18000
cd /media_garysu/workspace/lightvla
/root/miniforge/envs/lightvla/bin/accelerate launch \
  --num_processes 1 \
  ./lightvla/scripts/pipeline_lightVLA_new.py \
  --config_file "/home/ps/yu/lightVLA-main/dataset/lightVLA_config/lightVLA_train_config_test.yaml" \
  --stage_id 2 \
  --is_finetune_vlm \
  --is_finetune_action_head \
  --resume \
  --init_from_pretrained 
```


