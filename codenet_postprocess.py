'''
Post-process model inference of CodeNet dataset, e.g., strip off backticks
'''
import jsonlines
import argparse
import re
def get_parser():
    parser = argparse.ArgumentParser(description='Post-process model inference of CodeNet dataset, e.g., strip off backticks')
    # src data dst data
    parser.add_argument('--src_data_path', type=str, default="/dccstor/ai4code-ansible/shared/CodeNet/instruction_tuning/CITV3.3_200k_3tasks_train.json", help="source data path")
    parser.add_argument('--dest_data_path', type=str, default="/dccstor/weiz/dataset/codenet_it/citv3.3_200k_python_ccg_train_pped.json", help="output data path")
    # src_field, dest_field
    parser.add_argument('--src_field', type=str, default="target", help="The field in source data")
    parser.add_argument('--dest_field', type=str, default="target_pp", help="The field in dest data that is going to be appended")
    # language and task (for now just support python and CCG)
    parser.add_argument('--language', type=str, default="Python", help="language that we care [Python|All]") 
    parser.add_argument('--task', type=str, default="All", help="tasks that we are [CCG|All]")
   
    return parser


def process_one_item(src_str:str, language:str, task:str):
    # weiz 2025-05-02, the original regex
    # pattern = r"^```"+re.escape(language)+r"\n(.*)\n```$"
    # if re.fullmatch(pattern, src_str, flags=re.DOTALL):
    #     dst_str = re.sub(pattern, r'\1', src_str, flags=re.DOTALL)
    #     return dst_str
    # else:
    #     print("WARNING: pattern not found in ", src_str)
    #     return src_str
    
    # weiz 2025-05-02 the updated regex such 
    pattern = r"```"+re.escape(language)+r"\n(.*?)\n```" # two modifications for the pattern: (1) remove the starting and ending requirement ^ and $ (2) use(.*)? instead of (.*) to capture the first match instead of the longest possible match
    match = re.search(pattern, src_str, flags=re.DOTALL | re.IGNORECASE) # Also notice we use re.search() instead of re.fullmatch() here to get the 1st match -- see match.group(1) below
                                                                         # Also notice that I added re.IGNORECASE here, as base model predicts ```python  instead of ```Python (only) for CCG tasks
    if match:
        dst_str = match.group(1)
        return dst_str
    else:
        print("WARNING: pattern not found in ", src_str)
        return src_str
    
def postprocess(dest_file:str, dest_field:str, src_file:str, src_field:str, language:str, task:str):
    results = []
    with jsonlines.open(src_file) as f:
        for idx, input_item in enumerate(f.iter()):
            if(language=="All" or input_item["target_language"]==language): # weiz 2025-04-10 in v7, the language field becomes target_language
                if(task=="All" or input_item["task_name"] == task):
                    result_item = input_item
                    result_item[dest_field] = process_one_item(input_item[src_field], input_item["target_language"], input_item["task_name"])
                    result_item['idx'] = idx
                    results.append(result_item)
    
    with jsonlines.open(dest_file, 'w') as writer:
        writer.write_all(results)


def main():
    # step 1 parse
    parser = get_parser()
    FLAGS, unparsed = parser.parse_known_args()
    assert(len(unparsed)==0)

    # step 2 generate data
    postprocess(FLAGS.dest_data_path, FLAGS.dest_field, FLAGS.src_data_path, FLAGS.src_field, FLAGS.language, FLAGS.task)



if __name__ == "__main__":
    main()