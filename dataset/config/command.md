source /root/miniforge/bin/activate lerobot_data
export http_proxy=http://192.168.32.28:18000 && export https_proxy=http://192.168.32.28:18000
cd /root/workspace/lerobot_origin
/root/miniforge/envs/lerobot_data/bin/accelerate launch --num_processes=1 ./switchVLA/switchVLA/scripts/pipeline_switchVLA_base.py \
--config-path "/media/project-dexhand/config/vtla_train_config_base.yaml"
