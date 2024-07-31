
Fine-tune g3b-code-base model w/ non CCG python CodeNet data (2024-07-31)
# Base Model
ibm-granite/granite-3b-code-base 

# Data
## Original data on CCC
```bash
/dccstor/ai4code-ansible/shared/CodeNet/training_data/CITV4_1M_4tasks/CITV4.1_1M_4tasks_python_train_filtered_majority_voting.jsonl
```

32812 samples

## Filter data to get the non CCG task
```bash
jq -c 'select(.task_name != "CCG")' CITV4.1_1M_4tasks_python_train_filtered_majority_voting.jsonl > /dccstor/weiz/dataset/codenet_it/g3bcode_init_python_nonccg/py_nonccg_16k.jsonl
```

```bash
wc -l py_nonccg_16k.jsonl
``` 
returns
16492

## Generate data that can be processed by my pipeline
See ```/dccstor/weiz/dataset/codenet_it/g3bcode_init_python_nonccg/gen_data.sh```
```bash
#!/usr/bin/env bash
source ~/envs/codenet.profile
source /dccstor/weiz/inst_tuning_codenet/ft.profile
template=classic
task=GENERAL
language=All
src_data_path=/dccstor/weiz/dataset/codenet_it/g3bcode_init_python_nonccg/py_nonccg_16k_orig.jsonl
dest_data_path=/dccstor/weiz/dataset/codenet_it/g3bcode_init_python_nonccg/py_nonccg_16k.jsonl
model_path="ibm-granite/granite-3b-code-base"
python ${FT_HOME}/data_gen.py --template $template --task $task --language $language --src_data_path ${src_data_path} --dest_data_path ${dest_data_path} --model_path ${model_path}
```
Then fake train/test split
```bash
cp py_nonccg_16k.jsonl py_nonccg_16k_train.jsonl
shuf py_nonccg_16k.jsonl | head -n 1000 > py_nonccg_16k_test.jsonl
```
Copy dataset to Vela
```bash
cd /Users/weiz/ibm/vela_on_boarding/weiz_bucket/dataset/codenet_it
scp -r ccc:/dccstor/weiz/dataset/codenet_it/g3bcode_init_python_nonccg ./
```


# Experiment
The workspace is at ```weiz_bucket/bikinie/codenet_it/2024-07-31```

First copy ```inst_tuning_codenet``` over by
```bash
cp -r inst_tuning_codenet /Users/weiz/ibm/vela_on_boarding/weiz_bucket/bikinie/codenet_it/2024-07-31
```

Then copy ```bigcode-evaluation-harness``` over by 
```bash
sed -i '' '17d' main.py # Mac way of doing in place sed delete line
cp -r bigcode-evaluation-harness /Users/weiz/ibm/vela_on_boarding/weiz_bucket/bikinie/codenet_it/2024-07-31
```



