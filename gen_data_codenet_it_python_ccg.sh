#!/usr/bin/env bash

source ~/envs/codenet.profile

# step 1 generate SFT data
template=sft
task=CCG
language=Python
src_data_path=/dccstor/ai4code-ansible/shared/CodeNet/instruction_tuning/CITV3.3_200k_3tasks_train.json
dest_data_path=/dccstor/weiz/dataset/codenet_it/citv3.3_200k_python_ccg_sft_train.json
src_data_path=/dccstor/ai4code-ansible/shared/CodeNet/instruction_tuning/CITV3.3_200k_3tasks_test.json
dest_data_path=/dccstor/weiz/dataset/codenet_it/citv3.3_200k_python_ccg_sft_test.json
src_data_path=/dccstor/ai4code-ansible/shared/CodeNet/instruction_tuning/CITV3.3_200k_3tasks_val.json
dest_data_path=/dccstor/weiz/dataset/codenet_it/citv3.3_200k_python_ccg_sft_val.json

#python data_gen.py --template $template --task $task --language $language --src_data_path ${src_data_path} --dest_data_path ${dest_data_path} 

# step 2 generate classic data
template=classic
task=CCG
language=Python
src_data_path=/dccstor/ai4code-ansible/shared/CodeNet/instruction_tuning/CITV3.3_200k_3tasks_train.json
dest_data_path=/dccstor/weiz/dataset/codenet_it/citv3.3_200k_python_ccg_${template}_train.json
src_data_path=/dccstor/ai4code-ansible/shared/CodeNet/instruction_tuning/CITV3.3_200k_3tasks_test.json
dest_data_path=/dccstor/weiz/dataset/codenet_it/citv3.3_200k_python_ccg_${template}_test.json
src_data_path=/dccstor/ai4code-ansible/shared/CodeNet/instruction_tuning/CITV3.3_200k_3tasks_val.json
dest_data_path=/dccstor/weiz/dataset/codenet_it/citv3.3_200k_python_ccg_${template}_val.json

python data_gen.py --template $template --task $task --language $language --src_data_path ${src_data_path} --dest_data_path ${dest_data_path} 
