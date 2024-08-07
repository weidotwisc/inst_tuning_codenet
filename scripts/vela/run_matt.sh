#!/usr/bin/env bash
source /app/mV/bin/activate
source ../../ft.profile

train_data_path="${FT_DATASET_HOME}/codenet_it/g3bcode_init_python_nonccg/py_nonccg_16k_train.jsonl"
test_data_path="${FT_DATASET_HOME}/codenet_it/g3bcode_init_python_nonccg/py_nonccg_16k_test.jsonl"
ckpt="ibm-granite/granite-3b-code-base"

num_epochs=50
wd=0.1
lr=2e-5
beta1=0.9
beta2=0.95
eps=1e-10
grad_clipping=1
bsz=1
gradient_accumulation_steps=128
lr_scheme=matt
peft=full
(python ${FT_HOME}/ft.py --train_data_path ${train_data_path} --test_data_path ${test_data_path} --ckpt ${ckpt} --num_epochs ${num_epochs} --wd ${wd} --lr ${lr} --beta1 ${beta1} --beta2 ${beta2} --eps ${eps} --grad_clipping ${grad_clipping} --bsz ${bsz} --gradient_accumulation_steps ${gradient_accumulation_steps} --lr_scheme ${lr_scheme} --peft ${peft} > job.stdout) &> job.stderr
