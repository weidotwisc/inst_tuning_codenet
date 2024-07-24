This file documents the experiments done on CCC

# Install an environment that is compatible to Vela
To install a new virtual environment on CCC at ```/dccstor/weiz``` so that I have lots of space, 
refer to https://github.ibm.com/weiz/sft#section-41-install-pyenv-to-dccstorweiz-so-that-i-have-more-space-for-pyenv

```bash
source ~/envs/pyenv_dcc.profile
pyenv virtualenv 3.11.0 codenet # do it only once to create codenet virtualenv
pyenv local codenet
pip install -r resources/uli_requirements.txt
pip install datasets # maybe later merge it into uli_requirements.txt
pip install peft # maybe later merge it into uli_requirements.txt
pip install trl # for 2024-07-05 SFT
pip install fire # for SFT 
pip install simpleeval # for SFT
pip install wheel  # SFT
pip install flash-attn # SFT 
```

Update (2024-07-17), eventually, I reached to a stable requirements.txt at [ccc_codenet_requirements.txt](../resources/ccc_codenet_requirements.txt)

# Prepare data
One can refer to [gen_data_codenet_it_python_ccg.sh](../gen_data_codenet_it_python_ccg.sh) for the following discussion
## Generate Python Codenet Code Generation dataset (SFT data format)
```bash
template=sft
task=CCG
language=Python
src_data_path=/dccstor/ai4code-ansible/shared/CodeNet/instruction_tuning/CITV3.3_200k_3tasks_train.json
dest_data_path=/dccstor/weiz/dataset/codenet_it/citv3.3_200k_python_ccg_sft_train.json
python data_gen.py --template $template --task $task --language $language --src_data_path ${src_data_path} --dest_data_path ${dest_data_path} 
```
The source data is from ```/dccstor/ai4code-ansible/shared/CodeNet/instruction_tuning/CITV3.3_200k_3tasks_train.json```

The output is at ```/dccstor/weiz/dataset/codenet_it/citv3.3_200k_python_ccg_sft_train.json``` 84488 samples. 2 additional fields (in addition to the original data): ```idx``` corresponds to the index of source data, ```output``` is the string that is compatible with SFT pipeline.

## Generate Python Codenet Code Generation dataset (classic data format)
classic data format just has two fields ```input``` and ```output```
```bash
template=classic
task=CCG
language=Python
src_data_path=/dccstor/ai4code-ansible/shared/CodeNet/instruction_tuning/CITV3.3_200k_3tasks_train.json
dest_data_path=/dccstor/weiz/dataset/codenet_it/citv3.3_200k_python_ccg_${template}_train.json
python data_gen.py --template $template --task $task --language $language --src_data_path ${src_data_path} --dest_data_path ${dest_data_path} 
```
The source data is from ```/dccstor/ai4code-ansible/shared/CodeNet/instruction_tuning/CITV3.3_200k_3tasks_train.json```

The output is at ```/dccstor/weiz/dataset/codenet_it/citv3.3_200k_python_ccg_classic_train.json``` 84488 samples. 3 additonal fields (in addition to the original data): ```idx``` corresponds to the index of source data, ```input``` the input with Question and `\n` around, ```output``` is the target.

## Ansible Instruction Tuning data
We also support Ansible instruction tuning data generated 
### General Instruction tuning data
We use the ````General``` task (i.e. input_item["prefix_instruct"]+input_item["context"]+input_item["suffix_instruct"]) for this

```bash
python data_gen.py --src_data_path /dccstor/ai4code-ansible/shared/ansible_wisdom/data/instruction_tuning/aitv3/AITV3.2_22tasks_train.json --dest_data_path /dccstor/weiz/dataset/ansible_it/AITV3.2_22tasks_general_classic_train.json --task GENERAL
```
### Playbook
We consider a particular task ```PLAY```, in which it uses mixtral prediction as a description of task
```bash
python data_gen.py --src_data_path /dccstor/weiz/dataset/ansible_it/backgen_mm1_v1.json --dest_data_path /dccstor/weiz/dataset/ansible_it/backgen_mm1_v1_classic_train.json --task PLAY
```

# Training
## SFT 
Assuming an interactive session on CCC and have checkout SFT code from https://github.com/foundation-model-stack/fms-hf-tuning
```bash
source ~/envs/codenet.profile
source ~/envs/codenet.profile

# if you want to use one GPU on multi-gpu machine
export CUDA_VISIBLE_DEVICES=0

MODEL_PATH="ibm-granite/granite-8b-code-base"
TRAIN_DATA_PATH="/dccstor/weiz/dataset/codenet_it/citv3.3_200k_python_ccg_sft_train.json"
OUTPUT_PATH="/dccstor/weiz/bikinie/codenet_it/debugging/ckpts"
export PYTHONPATH=.
python tuning/sft_trainer.py  \
--max_seq_length 8192 \
       --response_template "\n\nAnswer:"  \
       --model_name_or_path $MODEL_PATH  \
--training_data_path $TRAIN_DATA_PATH  \
--output_dir $OUTPUT_PATH  \
--num_train_epochs 1  \
--per_device_train_batch_size 1  \
--gradient_accumulation_steps 4  \
--dataset_text_field "output"   \
       --learning_rate 1e-5  \
--evaluation_strategy "no"  \
--save_strategy "epoch"  \
--learning_rate 1e-5  \
--weight_decay 0.  \
--warmup_ratio 0.03  \
--lr_scheduler_type "cosine"  \
--logging_steps 1  \
--include_tokens_per_second  \
--packing False 
```
Notice that there seems to be bugs in SFT 

https://github.com/foundation-model-stack/fms-hf-tuning/issues/232


https://github.com/foundation-model-stack/fms-hf-tuning/issues/231

Because the response template rely on the tokens not on the string, we need to figure out how tokenizer tokenize these templates.

## WeiZ LoRA
Refer to [run.sh](../scripts/ccc/run.sh)
```bash
source /u/weiwisc/envs/codenet.profile
source ../../ft.profile
train_data_path="/dccstor/weiz/dataset/codenet_it/citv3.3_200k_python_ccg_classic_train.json"
test_data_path="/dccstor/weiz/dataset/codenet_it/citv3.3_200k_python_ccg_classic_test.json"
ckpt="ibm-granite/granite-8b-code-base"
num_epochs=5
python ${FT_HOME}/ft.py --train_data_path ${train_data_path} --test_data_path ${test_data_path} --ckpt ${ckpt} --num_epochs ${num_epochs} --lora_merge
```
Using batch size 1 but accumulate 4 times, no padding, learning rate 1e-5, merge lora adaptor w/ base checkpoint.

# Inferencing and Scoring
## Data post-processing (remove the \`\`\`Python\n ... \n\`\`\` strings)
One can refer to [post_process_codenet_data.sh](../post_process_codenet_data.sh) It basically uses a regular expression to remove triple backsticks, Python and newline around the code and write the clean code into a ```dest_field``` (e.g., ```target_pp```)
```bash
src_data_path=/dccstor/ai4code-ansible/shared/CodeNet/instruction_tuning/CITV3.3_200k_3tasks_train.json
dest_data_path=/dccstor/weiz/dataset/codenet_it/citv3.3_200k_python_ccg_train_pped.json
src_field=target
dest_field=target_pp
language=Python
task=CCG
python codenet_postprocess.py --src_data_path ${src_data_path} --dest_data_path ${dest_data_path} --src_field ${src_field} --dest_field ${dest_field} --language $language --task $task
```
## Scoring (python only)
```bash
src_data_path=/dccstor/weiz/dataset/codenet_it/citv3.3_200k_python_ccg_val_pped.json
dest_data_path=/dccstor/weiz/dataset/codenet_it/citv3.3_200k_python_ccg_val_pped_score.json
test_io_dir=/dccstor/weiz/dataset/Project_CodeNet/derived/input_output/data
code_field=target_pp
python codenet_scoring.py --src_data_path $src_data_path --dest_data_path $dest_data_path --test_io_dir $test_io_dir --code_field $code_field
```
The scoring system is the following:
```
 0 -- correct
 1 -- syntax error
 2 -- hang
 3 -- wrong output
```
One useful jq tip when we want to examine the failed test corresponding field (e.g., when the program hangs, and problem id) is:
```bash
jq -r 'select(.score == 2) | .path' /dccstor/weiz/dataset/codenet_it/citv3.3_200k_python_ccg_val_pped_score.json
```

Notice that I feel most of them time it failed because some of these programs were running w/ Python 2.x
e.g.,
```bash
print result # legit in python 2 not python 3, syntax error
raw_input() # only legit in python 2 not python 3, hang (or cannot get input)
```
