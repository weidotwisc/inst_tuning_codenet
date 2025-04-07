#!/usr/bin/env bash
if [ -z "$FT_HOME" ]; then
  echo "Error: FT_HOME is not set. Please source ft.profile first!"
  exit 1
fi
train_data_path=${FT_DATASET_HOME}/codenet/java_python_sft_train.jsonl
test_data_path=${FT_DATASET_HOME}/codenet/java_python_sft_test.jsonl
ckpt="ibm-granite/granite-3b-code-base"
num_epochs=1
export CUDA_VISIBLE_DEVICES=0
python ${FT_HOME}/ft.py \
--train_data_path ${train_data_path} \
--test_data_path ${test_data_path} \
--ckpt ${ckpt} \
--num_epochs ${num_epochs} \
--output_dir "./"