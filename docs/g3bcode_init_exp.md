Granite 3B Code Initial Experiments


# Experiment (I) 
This experiment follows Matthew Stallone's recipe and conducts initial Codenet instruction-tuning experiments on top of granite3b code model
## Model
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
