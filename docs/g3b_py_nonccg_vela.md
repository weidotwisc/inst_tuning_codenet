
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



