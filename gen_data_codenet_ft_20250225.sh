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

python ${FT_HOME}/data_gen.py --template $template --task $task --language $language --src_data_path ${src_data_path} --dest_data_path ${dest_data_path} 
