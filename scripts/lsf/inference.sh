#!/usr/bin/env bash

# make sure ft.profile is sourced
if [ -z "$FT_HOME" ]; then
    echo "Error: FT_HOME is not set."
    exit 1
fi
# Check argument count
if [ "$#" -ne 4 ]; then
    echo "Usage: $0 <test_data> <output_dir> <ckpt> <max_new_tokens>"
    exit 1
fi
# Assign arguments
test_data=$1
output_dir=$2
ckpt=$3
max_new_tokens=$4

# Check that all paths exist
for path in "$test_data" "$output_dir"; do
    if [ ! -e "$path" ]; then
        echo "Error: Path '$path' does not exist."
        exit 1
    fi
done

# step 1 inference
raw_prediction="${output_dir}/pred.jsonl"
python ${FT_HOME}/codenet_inference.py --input_file ${test_data} --output_file ${raw_prediction} --ckpt ${ckpt} --max_new_tokens ${max_new_tokens}