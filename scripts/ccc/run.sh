#!/usr/bin/env bash
source /u/weiwisc/envs/codenet.profile
source ../../ft.profile
train_data_path="/dccstor/weiz/dataset/codenet_it/citv3.3_200k_python_ccg_classic_train.json"
test_data_path="/dccstor/weiz/dataset/codenet_it/citv3.3_200k_python_ccg_classic_test.json"
ckpt="ibm-granite/granite-8b-code-base"
num_epochs=5

python ${FT_HOME}/ft.py --train_data_path ${train_data_path} --test_data_path ${test_data_path} --ckpt ${ckpt} --num_epochs ${num_epochs} --lora_merge
