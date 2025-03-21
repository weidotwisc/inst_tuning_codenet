#!/usr/bin/env bash
# Extract different tasks from the raw input from Saurabh's dataset
if [ -z "${FT_HOME}" ]; then
    echo "Error: FT_HOME is not defined. Please set it before running this script." >&2
    exit 1
fi
if [ -z "${FT_DATASET_HOME}" ]; then
    echo "Error: FT_DATASET_HOME is not defined. Please set it before running this script." >&2
    exit 1
fi
pushd ${FT_DATASET_HOME}/codenet
## translation
jq -c 'select(.context_language == "Java" and .target_language == "Python")' CITV7_17langs_translation_pairs_filtered.jsonl > java_python.jsonl
## code generation
jq -c 'select(.task_name == "CCG")' CITV7_30k_3tasks_train_scored_max3k.jsonl > ccg.jsonl
## bug fixing
jq -c 'select(.task_name == "CFC")' CITV7_30k_3tasks_train_scored_max3k.jsonl > cfc.jsonl
popd