# Overview
One unique aspect of CodeNet dataset is that it contains unit test cases and we can evaluate a model by exercising the test cases. 

The workflow works like this:
1. Apply model inference on the testing data to generate predictions.
2. Apply post-processing to the predictions (e.g., remove `` ``` ``).
3. Exercise unit tests for each prediction. For each execution, there could be 4 possibilities: 
    - 0 (correct)
    - 1 (syntax error)
    - 2 (no output)
    - 3 (wrong output)

# Execution Accuracy one-in-all script
```bash
#!/usr/bin/env bash                                                                                                                                               

# make sure ft.profile is sourced                                                                                                                                 
if [ -z "$FT_HOME" ]; then
    echo "Error: FT_HOME is not set."
    exit 1
fi

# step 0 prepare job-specific variables                                                                                                                           
output_dir="/tmp"
ckpt="ibm-granite/granite-3b-code-instruct"

test_raw_input="/dccstor/weiz/dataset/codenet_it/g3bcode_init_test/test_python3.jsonl"
test_io_dir="/dccstor/ai4code-ansible3/weiz/luca/Project_CodeNet/derived/input_output"

# step 1 inference                                                                                                                                                
test_raw_input_prediction="${output_dir}/pred.jsonl"
python ${FT_HOME}/codenet_inference.py --input_file ${test_raw_input} --output_file ${test_raw_input_prediction} --ckpt ${ckpt}

# step 2 post-processing of the prediction                                                                                                                        
test_raw_input_prediction_pp="${output_dir}/pred_pp.jsonl"

python ${FT_HOME}/codenet_postprocess.py --src_data_path ${test_raw_input_prediction} --dest_data_path ${test_raw_input_prediction_pp} --src_field prediction --dest_field prediction_pp

# step 3 run the scoring script                                                                                                                                   
score_result="${output_dir}/score.jsonl"
python ${FT_HOME}/codenet_scoring.py --src_data_path ${test_raw_input_prediction_pp} --dest_data_path ${score_result} --code_field prediction_pp --test_io_dir ${test_io_dir}
```
Notice the final score will be dumped in the ```score_result="${output_dir}/score.jsonl"``` file, each entry will contain a field named ```score```, by which 0 means correct, 1 means syntax error, 2 means no output, 3 means wrong output.

My recommendation of running this script is 

(1) Only run the first step (i.e., inference) on Vela because you would need a GPU. I have copied the testing data at:
```/weiz_bucket/dataset/codenet_it/g3bcode_init_test``` on Vela.

You would need to copy the output for the first step ```test_raw_input_prediction="${output_dir}/pred.jsonl"``` to CCC for the following steps.

(2) Run the 2nd step and 3rd step on CCC (as you don't need GPU). And my data directory ```test_io_dir="/dccstor/ai4code-ansible3/weiz/luca/Project_CodeNet/derived/input_output"``` that contains CodeNet test cases expected input and output, is Readable to the group. Alternatively, this data I believe is curated by Geert, you might as him if for some reason that you cannot access it.
