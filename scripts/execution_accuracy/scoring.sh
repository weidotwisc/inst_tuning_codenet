#!/usr/bin/env bash

# make sure ft.profile is sourced
if [ -z "$FT_HOME" ]; then
    echo "Error: FT_HOME is not set."
    exit 1
fi

# step 0 prepare job-specific variables
output_dir="/tmp"
# 205k
ckpt="/dccstor/weiz/bikinie/codenet_it/2024-07-25/matt/inst_tuning_codenet/scripts/ccc/peft_ckpts/epoch_3"
# 32k
ckpt="/dccstor/weiz/bikinie/codenet_it/2024-07-26/matt/inst_tuning_codenet/scripts/ccc/peft_ckpts/epoch_3"
# 16k ccg
ckpt="/dccstor/weiz/bikinie/codenet_it/2024-07-27/matt/inst_tuning_codenet/scripts/ccc/peft_ckpts/epoch_3"

test_raw_input="/dccstor/weiz/dataset/codenet_it/g3bcode_init_test/test_tiny.jsonl"
test_io_dir="/dccstor/weiz/dataset/Project_CodeNet/derived/input_output/data"

# step 1 inference
test_raw_input_prediction="${output_dir}/pred.jsonl"
#python ${FT_HOME}/codenet_inference.py --input_file ${test_raw_input} --output_file ${test_raw_input_prediction} --ckpt ${ckpt}

# step 2 post-processing of the prediction
test_raw_input_prediction_pp="${output_dir}/pred_pp.jsonl"

python ${FT_HOME}/codenet_postprocess.py --src_data_path ${test_raw_input_prediction} --dest_data_path ${test_raw_input_prediction_pp} --src_field prediction --dest_field prediction_pp

# step 3 run the scoring script
score_result="${output_dir}/score.jsonl"
python ${FT_HOME}/codenet_scoring.py --src_data_path ${test_raw_input_prediction_pp} --dest_data_path ${score_result} --code_field prediction_pp --test_io_dir ${test_io_dir}


