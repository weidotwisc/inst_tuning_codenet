
import argparse
import jsonlines
from transformers import AutoModelForCausalLM, AutoTokenizer

def get_parser():
    parser = argparse.ArgumentParser(description='Generate data from Saurabh CodeNet Instruction Tuning data')
    # src data dst data
    parser.add_argument('--src_data_path', type=str, default="/dccstor/ai4code-ansible/shared/CodeNet/instruction_tuning/CITV3.3_200k_3tasks_train.json", help="source data path")
    parser.add_argument('--dest_data_path', type=str, default="/dccstor/weiz/dataset/codenet_it/citv3.3_200k_python_ccg_classic_train.json", help="output data")
    # language , task
    parser.add_argument('--language', type=str, default="Python", help="Langauge (Python|Java|All)")
    parser.add_argument('--task', type=str, default="CCG", help="IT tasks (CCG | CFC | CRRE | GENERAL | PLAY), aka the input format info") # weiz 2024-07-10 add GENERAL task which takes prefix_instruct+context+suffix_instruct as input
                                       # weiz 2024-07-12 added PLAY task which is experimental Ansible Playbook 
    # output data formatting tempate
    parser.add_argument('--template', type=str, default="classic", help="data formatting template (sft | dolomite | classic), aka the output format")
    # model tokenizer
    #parser.add_argument('--model_path', type=str, default="ibm-granite/granite-8b-code-base", help="Tokenizer that we are going to use")
    #parser.add_argument('--model_path', type=str, default="ibm-granite/granite-3.0-2b-base", help="Tokenizer that we are going to use") # weiz 2025-02-25 using a small model for experiment
    parser.add_argument('--model_path', type=str, default="ibm-granite/granite-3b-code-base", help="Tokenizer that we are going to use") # weiz 2025-03-21 using an older generation of model, to make sure FT data was not seen
    return parser
    

def process_one_item(idx, input_item, language, task, template, tokenizer):
    result= input_item # weiz 2024-07-17, just to keep more information
    if(template == "sft"):
        # SFT: Question:\n{input}\n\nAnswer:\n{output}<|endoftext|>

        if(task == "CCG"):
            assert(input_item['task_name'] == task)
            # CCG: input = input_item["prefix_instruct"], output = input_item["target"]
            input = input_item["prefix_instruct"]
            output = input_item["target"]
            formatted_string = f"Question:\n{input}\n\nAnswer:\n{output}" + tokenizer.eos_token
            #print(formatted_string)
            result['idx'] = idx
            result['output'] = formatted_string
        elif(task == "GENERAL"):
            # GENERAL: input_item["prefix_instruct"]+input_item["context"]+input_item["suffix_instruct"]
            input = input_item["prefix_instruct"]+input_item["context"]+input_item["suffix_instruct"]
            output = input_item["target"]
            formatted_string = f"Question:\n{input}\n\nAnswer:\n{output}" + tokenizer.eos_token
            #print(formatted_string)
            result['idx'] = idx
            result['output'] = formatted_string
        else:
            raise NotImplementedError(f"{task} not implemented yet!")

    elif(template == "dolomite"):
        raise NotImplementedError("Dolomite template not implemented yet")
    elif(template == "classic"): # added on 2024-07-09 use the classic input output format (which i believe caikit-nlp was using)
        if(task == "CCG"):
            assert(input_item['task_name'] == task)
            # CCG: input = input_item["prefix_instruct"], output = input_item["target"]
            input = input_item["prefix_instruct"]
            output = input_item["target"]
            formatted_input_string = f"Question:\n{input}\n\nAnswer:\n"
            formatted_output_string=f"{output}" + tokenizer.eos_token
            result['idx'] = idx
            result['input'] = formatted_input_string
            result['output'] = formatted_output_string
        elif(task == "GENERAL"):
            # GENERAL: input_item["prefix_instruct"]+input_item["context"]+input_item["suffix_instruct"]
            input = input_item["prefix_instruct"]+input_item["context"]+input_item["suffix_instruct"]
            output = input_item["target"]
            formatted_input_string = f"Question:\n{input}\n\nAnswer:\n"
            formatted_output_string=f"{output}" + tokenizer.eos_token
            result['idx'] = idx
            result['input'] = formatted_input_string
            result['output'] = formatted_output_string
        elif(task == "PLAY"): # weiz 2024-07-12 support experimental Playbook 
            # experimental Playbook uses Mixtral output for the prompt part thus its format is 
            # "Question:\n{prediction}\n\nAnswer:\n```yaml\n{target_clean}```<|endoftext|>"
            # Note this is only for Ansible dataset
            prediction = input_item['prediction']
            target_clean = input_item['target_clean']
            formatted_input_string = f"Question:\n{prediction}\n\nAnswer:\n"
            formatted_output_string=f"```yaml\n{target_clean}```" + tokenizer.eos_token
            result['idx'] = idx
            result['input'] = formatted_input_string
            result['output'] = formatted_output_string
        else:
            raise NotImplementedError(f"{task} not implemented yet!")
    else:
        raise NotImplementedError("Unknwon template ", template)
    return result

def gen_data(src_data_path, dest_data_path, language, task, template, tokenizer):
    results = []
    with jsonlines.open(src_data_path) as f:
        for idx, input_item in enumerate(f.iter()):
            #if(input_item["task_name"] == task or task == "GENERAL" or task == "PLAY"): # weiz 2024-07-10, add support for GENERAL task; weiz 2024-07-12 add support for PLAY
            #    if(language=="All" or input_item["language"] == language): # weiz 2024-07-17 bug fix, as I forgot to filter language
            result_item = process_one_item(idx, input_item, language, task, template, tokenizer) # weiz 2025-02-25 use the generic template to handle all languges
            results.append(result_item)
    
    with jsonlines.open(dest_data_path, 'w') as writer:
        writer.write_all(results)


def main():
    # step 1 parse
    parser = get_parser()
    FLAGS, unparsed = parser.parse_known_args()
    assert(len(unparsed)==0)

    # step 2 generate data
    model_path = FLAGS.model_path
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    gen_data(FLAGS.src_data_path, FLAGS.dest_data_path, FLAGS.language, FLAGS.task, FLAGS.template, tokenizer)



    

if __name__ == "__main__":
    main()