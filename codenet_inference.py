from os import path
import jsonlines
import transformers
#from transformers import LlamaForCausalLM, LlamaTokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer # weiz 2024-01-30, for granite model
from peft import PeftModel, LoraConfig, get_peft_model, set_peft_model_state_dict
from dotenv import load_dotenv
import os
import sys
import torch
import argparse
import time


#prompt = "Hey, are you conscious? Can you talk to me?"
#import pydevd_pycharm
#pydevd_pycharm.settrace('9.31.103.13', port=12345, stdoutToServer=True, stderrToServer=True)
#import pydevd_pycharm
#pydevd_pycharm.settrace('9.31.103.13', port=12345, stdoutToServer=True, stderrToServer=True)

def get_parser():
    parser = argparse.ArgumentParser(description='CodeNet Inference')
    # model related arguments
    #parser.add_argument('--model', type=str, default="13B-F", help="7B | 7B-F | 13B | 13B-F | 70B | 70B-F ") # add support for 70B models
    parser.add_argument('--ckpt', type=str, default="ibm-granite/granite-3b-code-base", help="ckpt path") # weiz 2024-09-29 ckpt
    parser.add_argument('--max_new_tokens', type=int, default=1024) # weiz 2025-05-08, results show that 1024 is the best tradeoff among 256, 1024 and 2048
    # working directory
    parser.add_argument('--input_file', type=str, default=None, help="Input file")
    parser.add_argument('--output_file', type=str, default=None, help="Output file")
    parser.add_argument('--device', type=str, default=None, help="force to be on particular device")
    return parser

def inference(input_file, output_file, model, tokenizer, max_new_tokens,device):
    with jsonlines.open(input_file) as f:
        results = []
        for idx, line in enumerate(f.iter()):
            input = line['prefix_instruct']+ line['context'] + line['suffix_instruct']
            formatted_string = f"Question:\n{input}\n\nAnswer:\n" # weiz 2024-08-07 make it consistent of our training recipe
            input_ready = formatted_string
            time_start = time.time()
            print(input_ready)
            tokenized_input = tokenizer(
                input_ready, 
                return_tensors='pt', 
                truncation=True, 
                padding='do_not_pad'
            ).to(device)

            prediction = model.generate(**tokenized_input, max_new_tokens=max_new_tokens) # weiz 2024-08-07 one-liner model.generate


            prediction = tokenizer.batch_decode(
                prediction[:, len(tokenized_input[0]):], 
                skip_special_tokens=True, 
                clean_up_tokenization_spaces=False
            )[0]
            result = prediction
            time_end = time.time()
            print(f"Time spent {time_end - time_start} sec")
            line['prediction'] = result
            results.append(line)
        #print(result)
    with jsonlines.open(output_file, mode='w') as f:
        f.write_all(results)

def main():
    # step 1 get parser
    parser = get_parser()
    global FLAGS
    FLAGS, unparsed = parser.parse_known_args()
    ckpt = FLAGS.ckpt
    input_file = FLAGS.input_file
    output_file = FLAGS.output_file
    max_new_tokens = FLAGS.max_new_tokens

    # Step 2 set up environment variables
    if(FLAGS.device != None):
        device = FLAGS.device
    else:
        device = 0 if (torch.cuda.is_available()) else 'cpu'
    print("device", device)


    # step 3 load models
    ckpt_path = ckpt 
    print("ckpt_path", ckpt_path)
    #tokenizer = LlamaTokenizer.from_pretrained(ckpt_path)
    tokenizer = AutoTokenizer.from_pretrained(ckpt_path) # weiz 2024-01-30 get the Granite tokenizer
    ## some of the customized tokenizer stuff
    tokenizer.padding_side="left"
    tokenizer.truncation_side="left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    print("tokenizer.eos_token_id ", tokenizer.eos_token_id)
    print("tokenizer.eos_token ", tokenizer.eos_token)
    ## end of the customized tokenizer stuff
    #model = LlamaForCausalLM.from_pretrained(ckpt_path)
    model = AutoModelForCausalLM.from_pretrained(ckpt_path) # weiz 2024-01-30 get the Granite model
    model = model.to(device, torch.bfloat16)
    model.eval()

    # step 4 work
    inference(input_file, output_file, model, tokenizer, max_new_tokens, device)

if __name__ == "__main__":
    main()
