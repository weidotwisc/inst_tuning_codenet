#!/usr/bin/env bash
source ~/envs/codenet.profile

src_data_path=/dccstor/ai4code-ansible/shared/CodeNet/instruction_tuning/CITV3.3_200k_3tasks_train.json
dest_data_path=/dccstor/weiz/dataset/codenet_it/citv3.3_200k_python_ccg_train_pped.json
src_data_path=/dccstor/ai4code-ansible/shared/CodeNet/instruction_tuning/CITV3.3_200k_3tasks_test.json
dest_data_path=/dccstor/weiz/dataset/codenet_it/citv3.3_200k_python_ccg_test_pped.jso
src_data_path=/dccstor/ai4code-ansible/shared/CodeNet/instruction_tuning/CITV3.3_200k_3tasks_val.json
dest_data_path=/dccstor/weiz/dataset/codenet_it/citv3.3_200k_python_ccg_val_pped.json
src_field=target
dest_field=target_pp
language=Python
task=CCG
python codenet_postprocess.py --src_data_path ${src_data_path} --dest_data_path ${dest_data_path} --src_field ${src_field} --dest_field ${dest_field} --language $language --task $task
