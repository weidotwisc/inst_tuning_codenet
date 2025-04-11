'''
Given each predicted program (after post-processing), try unit test on it.
This system only targets Python program for now. 
For each program, the following scoring system is used:
    0 -- correct
    1 -- syntax error
    2 -- hang or produced no output (e.g., called an non-existing method)
    3 -- wrong output
'''

import jsonlines
import argparse
import ast, traceback
import os
import subprocess
import contextlib
from collections import Counter
def get_parser():
    parser = argparse.ArgumentParser(description='Score codenet model inference reults')
    # src data dst data
    parser.add_argument('--src_data_path', type=str, default="/dccstor/weiz/dataset/codenet_it/citv3.3_200k_python_ccg_val_pped.json", help="source data path")
    parser.add_argument('--dest_data_path', type=str, default="/dccstor/weiz/dataset/codenet_it/citv3.3_200k_python_ccg_val_pped_score.json", help="output data path")
    parser.add_argument('--test_io_dir', type=str, default='/dccstor/weiz/dataset/Project_CodeNet/derived/input_output/data', help='unit test input and output directory')
    parser.add_argument('--code_field', type=str, default='target_pp', help="the field that contains predicted code")
    return parser

CORRECT=0
SYNTAX_ERR=1
HANG=2
WRONG_OUTPUT=3
# Reverse mapping (optional, for readable keys)
_result_names = {
    CORRECT: "CORRECT",
    SYNTAX_ERR: "SYNTAX_ERR",
    HANG: "HANG",
    WRONG_OUTPUT: "WRONG_OUTPUT",
}
def score(idx:int, code_as_string:str, problem_id:str, test_io_dir:str):
    ## step 1 decide if the program is syntax correct
    tmp_py_file = os.path.join("/tmp", str(idx)+".py")
    with open(tmp_py_file, "w") as f:
        f.write(code_as_string)
    try:
        with contextlib.redirect_stderr(None):
            ast.parse(code_as_string)   
    except SyntaxError:
        return SYNTAX_ERR
    ## step 2 run the code and see if it hangs
    input_file_path = os.path.join(test_io_dir, problem_id, "input.txt")
    expected_output_file_path = os.path.join(test_io_dir, problem_id, "output.txt")
    output_file = os.path.join("/tmp", "output.txt")
    timeout_command=f"""
    timeout 5 bash -c "cat {input_file_path} | python {tmp_py_file} > {output_file}"
    """
    # Execute the timeout command
    timeout_process = subprocess.run(timeout_command, shell=True)

    # Check if output.txt is empty
    if os.path.getsize(output_file) == 0:
        #print("Python code.py hung or produced no output.")
        return HANG
    else:
        diff_command = f"diff {output_file} {expected_output_file_path}"
    
        # Execute the diff command
        diff_process = subprocess.run(diff_command, shell=True, capture_output=True, text=True)
    
        # Get the return code of the diff command
        return_code = diff_process.returncode
    
        # Check if the diff command succeeded
        if return_code == 0:
            #print("The output matches the expected output.")
            return CORRECT
        else:
            #print("The output does not match the expected output.")
            return WRONG_OUTPUT



def process(dest_data_path, src_data_path, test_io_dir, code_field="target_pp"):
    results = []
    total_corrected = 0
    scores = []
    with jsonlines.open(src_data_path) as f:
        for idx, input_item in enumerate(f.iter()):
            if('idx' in input_item):
                #assert(idx == input_item['idx']) # it could be different as post-processing might have removed some of the elements
                input_item['idx'] = idx
            else:
                input_item[idx] = idx
            problem_id = input_item['path'] # weiz 2025-04-10, notice in Saurabh's format, path means problem id
            code_as_string = input_item[code_field]
            s = score(idx, code_as_string, problem_id, test_io_dir)
            scores.append(s)
            if(s==CORRECT):
                total_corrected +=1
            input_item['score'] = s
            results.append(input_item)
    
    # Build summary map with all 4 keys present (even if some are zero)
    score_counter = Counter(scores)
    summary = {name: score_counter.get(code, 0) for code, name in _result_names.items()}
    with jsonlines.open(dest_data_path, 'w') as writer:
        writer.write_all(results)
        writer.write(summary)
    
    print("#####")
    print(f"Result: {total_corrected} out of {idx+1} correct!")


def main():
    # step 1 parse
    parser = get_parser()
    FLAGS, unparsed = parser.parse_known_args()
    assert(len(unparsed)==0)

    # step 2 generate data
    process(FLAGS.dest_data_path, FLAGS.src_data_path, FLAGS.test_io_dir, FLAGS.code_field)



if __name__ == "__main__":
    main()