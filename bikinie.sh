#!/usr/bin/env bash
train_data_path=/gpfs/users/weiz/dataset/codenet/java_python_ft.jsonl
test_data_path=/gpfs/users/weiz/dataset/codenet/java_python_ft.jsonl
ckpt="ibm-granite/granite-3b-code-base"
num_epochs=1
wd=0.01
lr=1e-5
beta1=0.9
beta2=0.999
eps=1e-8
grad_clipping=-1
bsz=1
gradient_accumulation_steps=128
lr_scheme=weiz
peft=full
python ${FT_HOME}/ft.py --train_data_path ${train_data_path} --test_data_path ${test_data_path} --ckpt ${ckpt} --num_epochs ${num_epochs} --wd ${wd} --lr ${lr} --beta1 ${beta1} --beta2 ${beta2} --eps ${eps} --grad_clipping ${grad_clipping} --bsz ${bsz} --gradient_accumulation_steps ${gradient_accumulation_steps} --lr_scheme ${lr_scheme} --peft ${peft}
