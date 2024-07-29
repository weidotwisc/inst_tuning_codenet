Granite 3B Code Initial Experiments


# Experiment (I) 
This experiment follows Matthew Stallone's recipe and conducts initial Codenet instruction-tuning experiments on top of granite3b code model, on all languages and all tasks.

## Base Model
```
ibm-granite/granite-3b-code-base
```

## Data
### Original data (on CCC)
```
/dccstor/ai4code-ansible/shared/CodeNet/training_data/CITV4_1M_4tasks/CITV4_1M_4tasks_train_filtered_majority_voting.jsonl
```
It has 205361 samples, contains multiple languages and tasks. 

### Massages original data to general and classic data format that can be consumed by my training pipeline
Using follow bash script at ```/dccstor/weiz/dataset/codenet_it/g3bcode_init/gen_data.sh```
```bash
#!/usr/bin/env bash
source ~/envs/codenet.profile
source /dccstor/weiz/inst_tuning_codenet/ft.profile
template=classic
task=GENERAL
language=All
src_data_path=/dccstor/ai4code-ansible/shared/CodeNet/training_data/CITV4_1M_4tasks/CITV4_1M_4tasks_train_filtered_majority_voting.jsonl
dest_data_path=/dccstor/weiz/dataset/codenet_it/g3bcode_init/205k.jsonl
model_path="ibm-granite/granite-3b-code-base"
python ${FT_HOME}/data_gen.py --template $template --task $task --language $language --src_data_path ${src_data_path} --dest_data_path ${dest_data_path} --model_path ${model_path}
```
After that, I will make (or fake) my train split and test split
```bash
cd /dccstor/weiz/dataset/codenet_it/g3bcode_init/
cp 205k.jsonl 205k_train.jsonl
shuf 205k.jsonl | head -n 1000 > 205k_test.jsonl
```
## Run model
### Matt lr scheduler
Refer to ```/dccstor/weiz/bikinie/codenet_it/2024-07-25/matt/inst_tuning_codenet/scripts/ccc/run.sh```

```bash
#!/usr/bin/env bash
source /u/weiwisc/envs/codenet.profile
source ../../ft.profile
train_data_path="/dccstor/weiz/dataset/codenet_it/g3bcode_init/205k_train.jsonl"
test_data_path="/dccstor/weiz/dataset/codenet_it/g3bcode_init/205k_test.jsonl"
ckpt="ibm-granite/granite-3b-code-base"
num_epochs=3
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
python ${FT_HOME}/ft.py --train_data_path ${train_data_path} --test_data_path ${test_data_path} --ckpt ${ckpt} --num_epochs ${num_epochs} --wd ${wd} --lr ${lr} --beta1 ${beta1} --beta2 ${beta2} --eps ${eps} --grad_clipping ${grad_clipping} --bsz ${bsz} --gradient_accumulation_steps ${gradient_accumulation_steps} --lr_scheme ${lr_scheme} --peft ${peft}
```
### Wei lr scheduler
Refer to ```/dccstor/weiz/bikinie/codenet_it/2024-07-25/weiz/inst_tuning_codenet/scripts/ccc/run.sh```
```bash
#!/usr/bin/env bash
source /u/weiwisc/envs/codenet.profile
source ../../ft.profile
train_data_path="/dccstor/weiz/dataset/codenet_it/g3bcode_init/205k_train.jsonl"
test_data_path="/dccstor/weiz/dataset/codenet_it/g3bcode_init/205k_test.jsonl"
ckpt="ibm-granite/granite-3b-code-base"
num_epochs=3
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
```
## Eval model (using IBM's bigcode-evaluation-harness)
```bash
git clone git@github.ibm.com:ai-models-architectures/bigcode-evaluation-harness.git
cd bigcode-evaluation-harness
sed -i '17d' main.py # remove the import ibm_models as _  line
cp /dccstor/weiz/bikinie/codenet_it/2024-07-25/weiz/bigcode-evaluation-harness/run.sh ./
cp /dccstor/weiz/bikinie/codenet_it/2024-07-25/weiz/bigcode-evaluation-harness/launch.sh ./
```
Notice the ```run.sh``` looks like this:
```bash
#!/usr/bin/env bash
source ~/envs/codenet.profile
num_epochs=3
for ((i = 1; i <= num_epochs; i++))
do
    parent_dir="$(dirname "$(pwd)")"
    ckpt_path="$parent_dir/inst_tuning_codenet/scripts/ccc/peft_ckpts/epoch_${i}"
    save_result_path="evaluation_results_epoch${i}.json"
    accelerate launch main.py --model ${ckpt_path} --metric_output_path ${save_result_path} --tasks humanevalsynthesize-python --allow_code_execution --prompt octocoder_ibm  --precision bf16 --max_new_tokens 512 --batch_size 1 --n_samples 1 --do_sample False --trust_remote_code --save_generations
done
```



# Experiment (II) 
This experiment follows Matthew Stallone's recipe and conducts initial Codenet instruction-tuning experiments on top of granite3b code model, on Python only and all tasks.

## Base Model
```
ibm-granite/granite-3b-code-base
```

## Data
### Original data (on CCC)
```
CITV4.1_1M_4tasks_python_train_filtered_majority_voting.jsonl
```
It contains 32812 Python programs and has many tasks

### Massages original data to general and classic data format that can be consumed by my training pipeline
Using follow bash script at ```/dccstor/weiz/dataset/codenet_it/g3bcode_init_python/gen_data.sh```
```bash
#!/usr/bin/env bash                                                                                                                                          source ~/envs/codenet.profile
source /dccstor/weiz/inst_tuning_codenet/ft.profile
template=classic
task=GENERAL
language=Python
src_data_path=/dccstor/ai4code-ansible/shared/CodeNet/training_data/CITV4_1M_4tasks/CITV4.1_1M_4tasks_python_train_filtered_majority_voting.jsonl
dest_data_path=/dccstor/weiz/dataset/codenet_it/g3bcode_init_python/32k_python.jsonl
model_path="ibm-granite/granite-3b-code-base"
python ${FT_HOME}/data_gen.py --template $template --task $task --language $language --src_data_path ${src_data_path} --dest_data_path ${dest_data_path} --model_path ${model_path}
```
After that, I will make (or fake) my train split and test split
```bash
cd /dccstor/weiz/dataset/codenet_it/g3bcode_init_python/
cp 32k_python.jsonl 32k_python_train.jsonl
shuf 32k_python.jsonl | head -n 1000 > 32k_python_test.jsonl
```

As a sanity check, I did
```bash
$ cat 32k_python.jsonl | jq .language | sort -n | uniq
"Python"
```

## Run model
### Matt lr scheduler
Refer to ```/dccstor/weiz/bikinie/codenet_it/2024-07-26/matt/inst_tuning_codenet/scripts/ccc/run.sh```
```bash
#!/usr/bin/env bash                                                                                                                                          source /u/weiwisc/envs/codenet.profile
source ../../ft.profile
train_data_path="/dccstor/weiz/dataset/codenet_it/g3bcode_init_python/32k_python_train.jsonl"
test_data_path="/dccstor/weiz/dataset/codenet_it/g3bcode_init_python/32k_python_test.jsonl"
ckpt="ibm-granite/granite-3b-code-base"
num_epochs=3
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
python ${FT_HOME}/ft.py --train_data_path ${train_data_path} --test_data_path ${test_data_path} --ckpt ${ckpt} --num_epochs ${num_epochs} --wd ${wd} --lr ${lr} --beta1 ${beta1} --beta2 ${beta2} --eps ${eps} --grad_clipping ${grad_clipping} --bsz ${bsz} --gradient_accumulation_steps ${gradient_accumulation_steps} --lr_scheme ${lr_scheme} --peft ${peft}
```
### Wei lr scheduler
Refer to ```/dccstor/weiz/bikinie/codenet_it/2024-07-26/weiz/inst_tuning_codenet/scripts/ccc/run.sh```
```bash
#!/usr/bin/env bash
source /u/weiwisc/envs/codenet.profile
source ../../ft.profile
train_data_path="/dccstor/weiz/dataset/codenet_it/g3bcode_init_python/32k_python_train.jsonl"
test_data_path="/dccstor/weiz/dataset/codenet_it/g3bcode_init_python/32k_python_test.jsonl"
ckpt="ibm-granite/granite-3b-code-base"
num_epochs=3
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
```

# Experiment (III) 
This experiment follows Matthew Stallone's recipe and conducts initial Codenet instruction-tuning experiments on top of granite3b code model, on Python only and CCG only task.

## Base Model
```
ibm-granite/granite-3b-code-base
```

## Data
### Original data (on CCC)
```
CITV4.1_1M_4tasks_python_train_filtered_majority_voting.jsonl
```
It contains 32812 Python programs and has many tasks

### Massages original data to general and classic data format that can be consumed by my training pipeline
Notice
```bash
cat /dccstor/ai4code-ansible/shared/CodeNet/training_data/CITV4_1M_4tasks/CITV4.1_1M_4tasks_python_train_filtered_majority_voting.jsonl | jq .task_name | grep "CCG" | wc -l
```
returns 16320, which means there are 16320 Python CCG only tasks.

Using follow bash script at ```/dccstor/weiz/dataset/codenet_it/g3bcode_init_python_ccg/gen_data.sh```
```bash
#!/usr/bin/env bash                                                                                                                                          source ~/envs/codenet.profile
source /dccstor/weiz/inst_tuning_codenet/ft.profile
template=classic
task=CCG
language=Python
src_data_path=/dccstor/ai4code-ansible/shared/CodeNet/training_data/CITV4_1M_4tasks/CITV4.1_1M_4tasks_python_train_filtered_majority_voting.jsonl
dest_data_path=/dccstor/weiz/dataset/codenet_it/g3bcode_init_python_ccg/16k_python_ccg.jsonl
model_path="ibm-granite/granite-3b-code-base"
python ${FT_HOME}/data_gen.py --template $template --task $task --language $language --src_data_path ${src_data_path} --dest_data_path ${dest_data_path} --model_path ${model_path}
```

After that, I will make (or fake) my train split and test split
```bash
cd /dccstor/weiz/dataset/codenet_it/g3bcode_init_python_ccg/
cp 16k_python_ccg.jsonl 16k_python_ccg_train.jsonl
shuf 16k_python_ccg.jsonl | head -n 1000 > 16k_python_ccg_test.jsonl
```

As a sanity check, I did
```bash
$ cat 16k_python_ccg.jsonl | jq .task_name | sort -n | uniq
"CCG"
```

## Run model
### Matt lr scheduler
Refer to ```/dccstor/weiz/bikinie/codenet_it/2024-07-27/matt/inst_tuning_codenet/scripts/ccc/run.sh```
```bash
#!/usr/bin/env bash
source /u/weiwisc/envs/codenet.profile
source ../../ft.profile
train_data_path="/dccstor/weiz/dataset/codenet_it/g3bcode_init_python_ccg/16k_python_ccg_train.jsonl"
test_data_path="/dccstor/weiz/dataset/codenet_it/g3bcode_init_python_ccg/16k_python_ccg_test.jsonl"
ckpt="ibm-granite/granite-3b-code-base"
num_epochs=3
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
python ${FT_HOME}/ft.py --train_data_path ${train_data_path} --test_data_path ${test_data_path} --ckpt ${ckpt} --num_epochs ${num_epochs} --wd ${wd} --lr ${lr} --beta1 ${beta1} --beta2 ${beta2} --eps ${eps} --grad_clipping ${grad_clipping} --bsz ${bsz} --gradient_accumulation_steps ${gradient_accumulation_steps} --lr_scheme ${lr_scheme} --peft ${peft}
```
### Wei lr scheduler
Refer to ```/dccstor/weiz/bikinie/codenet_it/2024-07-27/weiz/inst_tuning_codenet/scripts/ccc/run.sh```
```bash
#!/usr/bin/env bash
source /u/weiwisc/envs/codenet.profile
source ../../ft.profile
train_data_path="/dccstor/weiz/dataset/codenet_it/g3bcode_init_python_ccg/16k_python_ccg_train.jsonl"
test_data_path="/dccstor/weiz/dataset/codenet_it/g3bcode_init_python_ccg/16k_python_ccg_test.jsonl"
ckpt="ibm-granite/granite-3b-code-base"
num_epochs=3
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
```
