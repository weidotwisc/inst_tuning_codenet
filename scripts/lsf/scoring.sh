#!/usr/bin/env bash

# make sure ft.profile is sourced
if [ -z "$FT_HOME" ]; then
    echo "Error: FT_HOME is not set."
    exit 1
fi
# Check argument count
if [ "$#" -ne 3 ]; then
    echo "Usage: $0 <test_data> <output_dir> <ckpt>"
    exit 1
fi
# Assign arguments
test_data=$1
output_dir=$2
ckpt=$3

# Check that all paths exist
for path in "$test_data" "$output_dir"; do
    if [ ! -e "$path" ]; then
        echo "Error: Path '$path' does not exist."
        exit 1
    fi
done

export test_io_dir="${FT_DATASET_HOME}/Project_CodeNet/derived/input_output/data"
# step 1 inference
raw_prediction="${output_dir}/pred.jsonl"
python ${FT_HOME}/codenet_inference.py --input_file ${test_data} --output_file ${raw_prediction} --ckpt ${ckpt}

# step 2 post-processing of the prediction
postprocessed_prediction="${output_dir}/pred_pp.jsonl"
python ${FT_HOME}/codenet_postprocess.py --src_data_path ${raw_prediction} --dest_data_path ${postprocessed_prediction} --src_field prediction --dest_field prediction_pp

# step 3 run the scoring script
score_result="${output_dir}/score.jsonl"
python ${FT_HOME}/codenet_scoring.py --src_data_path ${postprocessed_prediction} --dest_data_path ${score_result} --code_field prediction_pp --test_io_dir ${test_io_dir}


