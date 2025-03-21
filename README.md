This document is started from 2025-03-20
Multi-task learning for Code dataset (i.e. CodeNet) for 3 tasks: `Code Generation`, `Code Translation` and `Bug fixing`
Working machine is LSF 

# Section 1 Data Preparation
## Step 1.1 Extract 3 tasks (translation, code generation and bug fixing) from those two raw files:
(1) `Translation` java_python.jsonl: 

```bash
jq -c 'select(.context_language == "Java" and .target_language == "Python")' ./CITV7_17langs_translation_pairs_filtered.jsonl > java_python.jsonl
```

1025 lines for java to python translation

(2) `Generation` ccg.jsonl

```bash
jq -c 'select(.task_name == "CCG")' CITV7_30k_3tasks_train_scored_max3k.jsonl > ccg.jsonl
```

24833 lines for code generation

(3) `Fixing` cfc.jsonl

```bash
jq -c 'select(.task_name == "CFC")' CITV7_30k_3tasks_train_scored_max3k.jsonl > cfc.jsonl
```

24802 lines for bug fixing

The raw extraction process is summarized at [extra_raw.sh](scripts/data/extract_raw.sh), so one can simply run ```bash bash scripts/data/extract_raw.sh ```

## Step 1.2 Make Traing data SFT friendly
This step construct the `input` and `output` pair from last step and is suitable for SFT.

```bash
bash scripts/data/gen_data_sft.sh 
```
See [gen_data_sft.sh](scripts/data/gen_data_sft.sh)
## Step 1.3 Shuffle data and make train val test split (80:10:10)
```bash
bash scripts/data/shuffle_and_split.sh
```
See [shuffle_and_split.sh](scripts/data/shuffle_and_split.sh)

# Section 2 Training
Using Translation as a running example

TODO: (1) add `output_dir` directory flag 

(2) generate `training_logs.jsonl` in `output_dir`

# Section 3 Inferencing

# Section 4 Scoring
# Section 4.1 Postprocessing 
This mainly deals with removing the triple backticks in the inference results.

## Section 4.2 Metrics
## Section 4.2.1 Execution Accuracy 
