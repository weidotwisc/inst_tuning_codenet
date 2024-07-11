#!/usr/bin/env bash
source /app/mV/bin/activate
source ../../ft.profile
train_data_path="${FT_DATASET_HOME}/ansible_it/AITV3.2_22tasks_general_classic_train.json"
test_data_path="${FT_DATASET_HOME}/ansible_it/AITV3.2_22tasks_general_classic_test.json"
num_epochs=1
ckpt="/nd_bucket/wisdom/ckpt/ept-ansible/granite-8b-yaml-271/"
num_epochs=1
(python ${FT_HOME}/ft.py --train_data_path ${train_data_path} --test_data_path ${test_data_path} --ckpt ${ckpt} --num_epochs ${num_epochs} > job.stdout) &> job.stderr
