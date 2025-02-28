#!/usr/bin/env bash
source /app/mV/bin/activate
source ../../ft.profile

# Ansible IT
train_data_path="${FT_DATASET_HOME}/ansible_it/AITV3.2_22tasks_general_classic_train.json"
test_data_path="${FT_DATASET_HOME}/ansible_it/AITV3.2_22tasks_general_classic_test.json"
ckpt="/nd_bucket/wisdom/ckpt/ept-ansible/granite-8b-yaml-271/"

# CodeNet IT
train_data_path="${FT_DATASET_HOME}/codenet_it/citv3.3_200k_python_ccg_classic_train.json"
test_data_path="${FT_DATASET_HOME}/codenet_it/citv3.3_200k_python_ccg_classic_test.json"
ckpt="ibm-granite/granite-8b-code-base"


num_epochs=1

(python ${FT_HOME}/ft.py --train_data_path ${train_data_path} --test_data_path ${test_data_path} --ckpt ${ckpt} --num_epochs ${num_epochs} --lora_merge > job.stdout) &> job.stderr
