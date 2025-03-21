This document is started from 2025-03-20
Multi-task learning for Code dataset (i.e. CodeNet) for 3 tasks: `Code Generation`, `Code Translation` and `Bug fixing`
Working machine is LSF 

# Section 1 Data Preparation
## Section 1.1 Extract 3 tasks (translation, code generation and bug fixing) from those two raw files:
(1) `Translation` java_python.jsonl: 

```jq -c 'select(.context_language == "Java" and .target_language == "Python")' ./CITV7_17langs_translation_pairs_filtered.jsonl > java_python.jsonl```

1025 lines for java to python translation

(2) `Generation` ccg.jsonl

```jq -c 'select(.task_name == "CCG")' CITV7_30k_3tasks_train_scored_max3k.jsonl > ccg.jsonl```

24833 lines for code generation

(3) `Fixing` cfc.jsonl

```jq -c 'select(.task_name == "CFC")' CITV7_30k_3tasks_train_scored_max3k.jsonl > cfc.jsonl```

24802 lines for bug fixing

## Section 1.2 Make Traing data SFT friendly
```bash
#!/usr/bin/env bash
# Check if FT_HOME is not set or empty
if [ -z "${FT_HOME}" ]; then
    echo "Error: FT_HOME is not defined. Please set it before running this script." >&2
    exit 1
fi

# Your script continues here...
echo "FT_HOME is set to: $FT_HOME"
source ~/envs/codenet.profile

# step 2 generate classic data
template=classic # weiz 2025-02-25 just use classic template, which is input and output pairs, also supported by fms-hf-tuning
task=GENERAL # weiz 2025-02-25 use the general task, as all different tasks use the same prefix_instruct, context, suffix_instruction 
language=Python # weiz 205-02-25 we don't really use language here
src_data_path=${FT_DATASET_HOME}/codenet/java_python.jsonl
dest_data_path=${FT_DATASET_HOME}/codenet/java_python_ft.jsonl
```
## Section 1.3 Shuffle data and make train val test split (80:10:10)

# Section 2 Training
Using Translation as a running example

# Section 3 Inferencing

# Section 4 Scoring
# Section 4.1 Postprocessing 
This mainly deals with removing the triple backticks in the inference results.

## Section 4.2 Metrics
## Section 4.2.1 Execution Accuracy 