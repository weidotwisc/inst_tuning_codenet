#!/usr/bin/env bash
source /u/weiwisc/envs/codenet.profile
source ../../ft.profile
train_data_path="/dccstor/weiz/dataset/codenet_it/citv3.3_200k_python_ccg_classic_train.json"
test_data_path="/dccstor/weiz/dataset/codenet_it/citv3.3_200k_python_ccg_classic_test.json"
python ${FT_HOME}/ft.py --train_data_path ${train_data_path} --test_data_path ${test_data_path}