import sys

from transformers import AutoModelForCausalLM, AutoTokenizer, default_data_collator, get_linear_schedule_with_warmup
from transformers.optimization import get_cosine_with_min_lr_schedule_with_warmup
from peft import get_peft_config, get_peft_model, PromptTuningInit, PromptTuningConfig, TaskType, PeftType, LoraConfig, PeftModel
import torch
from datasets import load_dataset
import os
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
from tqdm import tqdm
import jsonlines
import argparse
import random
import numpy as np

ft_home = os.getenv('FT_HOME')
if ft_home is None:
    print("Error: FT_HOME environment variable is not set.")
    sys.exit(1)

ft_dataset_home = os.getenv('FT_DATASET_HOME')
if ft_dataset_home is None:
    print("Error: FT_DATASET_HOME environment variable is not set.")
    sys.exit(1)

device = "cuda"
python_script_invoke_place = os.getcwd()
def get_parser():
    parser = argparse.ArgumentParser(description='Fine-tuning for Granite8b')
    # model related
    parser.add_argument('--ckpt', type=str, default="ibm-granite/granite-3b-code-base", help="ckpt to fine-tune from")
    parser.add_argument('--max_length', type=int, default=2048, help="max length cutoff in the dataset")
    parser.add_argument('--max_new_tokens', type=int, default=1024, help="max new tokens to generate during inference")
    parser.add_argument('--use_flash_attn', action='store_true', help="by default, granite is using SDPA attn, by turning this on, use flash attn; though it might be the same thing")
    # data related
    parser.add_argument('--train_data_path', type=str, default=os.path.join(ft_dataset_home, 'codenet','java_python_sft_train.jsonl'), help="training data path")
    parser.add_argument('--val_data_path', type=str, default=os.path.join(ft_dataset_home, 'codenet','java_python_sft_val.jsonl'), help="validation data path")

    # data processing related (e.g., tokenization  padding)
    parser.add_argument('--padding', action='store_true', help="by default we set padding to false, so we default to no padding") # weiz 2024-07-10 default to no padding
    parser.add_argument('--gradient_accumulation_steps', type=int, default=4, help="accumulate steps before weights update, particularly useful w/ no_padding on") # weiz 2024-07-10 default is no padding, so we will make accumulation steps to be 4 to make default batch size 4

    # hyper-param related
    parser.add_argument('--lr', type=float, default=1e-5, help="learning rate")
    parser.add_argument('--wd', type=float, default=0.01, help="weight decay for AdamW optimizer") # weiz 2024-07-24, to algin with Matt
    parser.add_argument('--beta1', type=float, default=0.9, help="AdamW beta1") # weiz 2024-07-24 to align with Matt
    parser.add_argument('--beta2', type=float, default=0.999, help="AdamW beta2") # weiz 2024-07-24 to align with Matt
    parser.add_argument('--eps', type=float, default=1e-8, help="AdawW eps") # weiz 2024-07-24 to align with Matt
    parser.add_argument('--bsz', type=int, default=1, help="batch size") # since we default to no padding, bsz should be default to 1 weiz 2024-07-10
    parser.add_argument('--num_epochs', type=int, default=1, help="number of epochs")
    parser.add_argument('--lr_scheme', type=str, default="weiz", help="learning rate scheduling scheme [weiz|matt]") # weiz 2024-07-24 add support for Matt Stallone's scheme
    parser.add_argument('--grad_clipping', type=float, default=1.0 ,help="gradient clipping max norm, when using a negative value means no gradient clipping") # weiz 2024-07-24 to allign with Matt, we have a paper that says Adam automatically adjust norm of gradients, so clipping is not really necessary, but oh well
                              # weiz 2025-04-02, make the gradient clipping default to 1.0 instead of -1, so we always apply gradient clipping

    # PEFT related
    parser.add_argument('--peft', type=str, default="full", help="peft method, [pt|lora|full]") # weiz 2024-07-24, bring in the changes from https://github.ibm.com/weiz/pt_ans_cus/blob/main/ansible_pt_train.py to support full

    # PromptTuning related
    parser.add_argument('--pt_init', type=str, default="text", help="text or random")
    parser.add_argument('--v_toks', type=int, default=8, help="number of virutal tokens")

    # LoRA related
    parser.add_argument('--r', type=int, default=8, help="lora rank")
    parser.add_argument('--lora_alpha', type=int, default=32, help="lora alpha")
    parser.add_argument('--bias', type=str, default="none", help="LoRA bias")
    parser.add_argument('--lora_dropout', type=float, default=0.05, help="Lora Dropout")
    
    # weiz 2025-04-15 target modules for ibm-granite/granite-3b-code-base
    #parser.add_argument('--target_modules', type=str, default="q_proj,k_proj,v_proj,o_proj,up_proj,down_proj, gate_proj, lm_head", help="modules to approximate over")
    parser.add_argument('--target_modules', type=str, default="alllinear", help="modules to approximate over")
    parser.add_argument('--task_type', type=str, default="CAUSAL_LM", help="task type, TO Check!")

    # hardware related
    parser.add_argument('--device', type=str, default="cuda", help="force to be on particular device")
    # reproducibility related
    parser.add_argument('--fix_seed', type=int, default=37, help="fix random seed") # weiz 2024-04-01 for reproducibility
    # add lora adaptor merge option weiz 2024-07-12 
    parser.add_argument('--lora_merge', action='store_true', help="When turned on, merge the lora adaptor with the baseline checkpoint")
    # weiz 2024-07-22 add reporting training loss and eval loss
    parser.add_argument('--report_file', type=str, default="./report.csv", help="A report file that records training losses and eval losses per epoch")
    # weiz 2025-03-24 add output directory
    parser.add_argument("--output_dir", type=str, default=python_script_invoke_place, help="Directory where output files will be saved. Defaults to the script's invoke place.")
    # weiz 2025-04-03 add training_logs.json
    parser.add_argument("--training_logs", type=str, default="training_logs.jsonl", help="training logs that captures training loss and gradient norm")
    return parser

# code taken from https://github.com/huggingface/accelerate/blob/main/src/accelerate/utils/random.py#L31
def fix_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    #torch.use_deterministic_algorithms(True) # not supported for CuBLAS and CUDA > 10.2
    torch.backends.cudnn.deterministic = True # per Uli's suggestion add this one
    print("seed fixed with ", seed)

# Return a list of data items, each data item is of 'input' and 'output'
# for now i am using list,
# HF uses <class 'datasets.arrow_dataset.Dataset'>
def _create_dataset(data_path):
    result=[] # use a list to represent a dataset for now
    # Open the JSON file for reading
    with jsonlines.open(data_path) as f:
        for idx, line in enumerate(f.iter()):
            # Load the JSON object from the line
            data = line
            # Extract 'input' and 'output' from the JSON object
            input_data = data['input']
            output_data = data['output']
            item={}
            item['input'] = input_data
            item['output'] = output_data
            result.append(item)
        return result

# return a dataset map that has keys ['train', 'val']
# for now i am using a Dict
# HF uses <class 'datasets.dataset_dict.DatasetDict'>
# in each dataset value, there is a list of data items, each data item is of 'input' and 'output'
def create_dataset(train_data_path, val_data_path):
    dataset={}
    train_dataset = _create_dataset(train_data_path)
    val_dataset = _create_dataset(val_data_path)
    dataset['train'] = train_dataset
    dataset['val'] = val_dataset
    return dataset


# input dataset is a list of data items, each data item is of 'input' and 'output'
# tokenization happens here
def preprocess_dataset(dataset, tokenizer, max_length):
    batch_size = len(dataset)
    #inputs = [f"{text_column} : {x} Label : " for x in examples[text_column]] # twitter
    inputs = [item['input'] for item in dataset] # weiz: inputs is a list of strings TODO, should we add some initial text in front of input e.g., Twitter Text:?
    # targets = [str(x) for x in examples[label_column]] # twitter
    targets = [item['output'] for item in dataset] # weiz: TODO, should we add some initial text in front of output e.g., Label: ?
    model_inputs = tokenizer(inputs) # weiz: inputs is a list of strings, model_inputs is a BatchEncoding, whose 'input_ids' is a list of a list of ints
    labels = tokenizer(targets)
    # weiz: this loop concat input and output and generate model_input
    # masks out prompt tokens , put attention_mask, and put an EOS in the end
    for i in range(batch_size):
        sample_input_ids = model_inputs["input_ids"][i] # weiz: sample_input_ids is a list of ints
        #label_input_ids = labels["input_ids"][i] + [tokenizer.pad_token_id] # weiz: put EOS
        label_input_ids = labels["input_ids"][i] + [tokenizer.eos_token_id]  # weiz: put EOS *NB*: used to be ...+[tokenizer.pad_token_id], I decide to use EOS here
        # print(i, sample_input_ids, label_input_ids)
        model_inputs["input_ids"][i] = sample_input_ids + label_input_ids # weiz: concat input and output
        labels["input_ids"][i] = [-100] * len(sample_input_ids) + label_input_ids # weiz: labels now have the same len as model_input; david's trick: mask out the prompt tokens
        model_inputs["attention_mask"][i] = [1] * len(model_inputs["input_ids"][i]) # weiz: since none of these tokens are PADs, thus attention_mask is all 1s
    # print(model_inputs)
    # weiz: this loop does left padding
    for i in range(batch_size):
        sample_input_ids = model_inputs["input_ids"][i]
        label_input_ids = labels["input_ids"][i]
        model_inputs["input_ids"][i] = [tokenizer.pad_token_id] * (
                max_length - len(sample_input_ids)
        ) + sample_input_ids # weiz: Left pad model_input to the max_length
        model_inputs["attention_mask"][i] = [0] * (max_length - len(sample_input_ids)) + model_inputs[
            "attention_mask"
        ][i] # weiz: put the pad mask on
        labels["input_ids"][i] = [-100] * (max_length - len(sample_input_ids)) + label_input_ids # weiz: "pad" labels to the max_length
        model_inputs["input_ids"][i] = torch.tensor(model_inputs["input_ids"][i][:max_length]) # weiz: next three lines make each sample field input_ds, attn_mask the 1xmax_len tensor
        model_inputs["attention_mask"][i] = torch.tensor(model_inputs["attention_mask"][i][:max_length])
        labels["input_ids"][i] = torch.tensor(labels["input_ids"][i][:max_length])
    model_inputs["labels"] = labels["input_ids"]  # weiz: mode_inputs now has three fields: input_ids, attention_mask, and labels, all in 1 by max_length tensors
    return model_inputs


# weiz added on 2024-03-27 to solve the virtual tokens + paddings + real tokens, and it should only work with batch size 1
def preprocess_dataset_no_padding(dataset, tokenizer, max_length):
    batch_size = len(dataset)
    #inputs = [f"{text_column} : {x} Label : " for x in examples[text_column]] # twitter
    inputs = [item['input'] for item in dataset] # weiz: inputs is a list of strings TODO, should we add some initial text in front of input e.g., Twitter Text:?
    # targets = [str(x) for x in examples[label_column]] # twitter
    targets = [item['output'] for item in dataset] # weiz: TODO, should we add some initial text in front of output e.g., Label: ?
    model_inputs = tokenizer(inputs) # weiz: inputs is a list of strings, model_inputs is a BatchEncoding, whose 'input_ids' is a list of a list of ints
    # model_inputs 'inputs_ids' should be a list of variable sizes int lists , to check

    labels = tokenizer(targets)
    # weiz: this loop concat input and output and generate model_input
    # masks out prompt tokens , put attention_mask, and put an EOS in the end
    for i in range(batch_size):
        sample_input_ids = model_inputs["input_ids"][i] # weiz: sample_input_ids is a list of ints
        #label_input_ids = labels["input_ids"][i] + [tokenizer.pad_token_id] # weiz: put EOS
        label_input_ids = labels["input_ids"][i] + [tokenizer.eos_token_id]  # weiz: put EOS *NB*: used to be ...+[tokenizer.pad_token_id], I decide to use EOS here
        # print(i, sample_input_ids, label_input_ids)
        model_inputs["input_ids"][i] = sample_input_ids + label_input_ids # weiz: concat input and output
        labels["input_ids"][i] = [-100] * len(sample_input_ids) + label_input_ids # weiz: labels now have the same len as model_input; david's trick: mask out the prompt tokens
        model_inputs["attention_mask"][i] = [1] * len(model_inputs["input_ids"][i]) # weiz: since none of these tokens are PADs, thus attention_mask is all 1s
        assert(len(model_inputs["input_ids"][i]) == len(labels["input_ids"][i])) # weiz 2024-03-27, assert that input and labels are of the same length
    # model_inputs at this point already concat input and output

    # print(model_inputs)
    # weiz: this loop does left padding
    for i in range(batch_size):
        real_len = len(model_inputs["input_ids"][i])
        truncated_length =  min(real_len, max_length)
        print(f"{real_len=}, {max_length=}, {truncated_length=}")
        model_inputs["input_ids"][i] = torch.tensor(model_inputs["input_ids"][i][:truncated_length]) # weiz 2025-02-25, truncation to the right
        model_inputs["attention_mask"][i] = torch.tensor(model_inputs["attention_mask"][i][:truncated_length]) # weiz 202
        labels["input_ids"][i] = torch.tensor(labels["input_ids"][i][:truncated_length])
    model_inputs["labels"] = labels["input_ids"]  # weiz: mode_inputs now has three fields: input_ids, attention_mask, and labels, all in 1 by max_length tensors
    return model_inputs

class AnsibleCustomizationDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
    def __getitem__(self, idx):
        input_ids = self.dataset['input_ids'][idx].clone().detach()
        attn_mask = self.dataset['attention_mask'][idx].clone().detach()
        labels = self.dataset['labels'][idx].clone().detach()
        item={}
        item['input_ids'] = input_ids
        item['attention_mask'] = attn_mask
        item['labels'] = labels
        return item
    def __len__(self):
        return len(self.dataset['input_ids'])



# weiz 2025-04-03, add jsonl logging functionalities
class JSONLWriter:
    def __init__(self, filename):
        self.file = open(filename, 'w')
        self.writer = jsonlines.Writer(self.file)

    def write_args(self, args):
        self.writer.write(vars(args))
        self.file.flush()

    def write(self, step, loss, grad_norm, lr):
        # Write a single record to the JSONL file.
        self.writer.write({
            "step": step,
            "loss": loss,
            "grad_norm": grad_norm,
            "learning_rate": lr
        })
        # Flush the underlying file stream so changes are visible immediately.
        self.file.flush()  # flush the actual file
        
    
    def close(self):
        self.writer.close()
        self.file.close()



def calculate_grad_norm(model):
    #total_norm_before = torch.norm(torch.stack([p.grad.norm() for p in model.parameters()]), 2)
    eps = 5e-1 # weiz 2025-05-09 Qwen3-0.6B seems to generate a larger discrepency
    total_norm = 0.0
    for name, p in model.named_parameters():
        if p.requires_grad and p.grad is not None: #and "lora" in name:
            param_norm = p.grad.detach().data.norm(2)
            total_norm += param_norm.item() ** 2
    total_norm_ = (total_norm ** 0.5)
    total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float('inf')).item()
    print(total_norm_)
    print(total_norm)
    assert(abs(total_norm - total_norm_) < eps)
    return total_norm

def main():
    # step 0 get arguments
    parser = get_parser()
    global FLAGS
    FLAGS, unparsed = parser.parse_known_args()
    assert(len(unparsed)==0) # weiz 2024-03-29, we don't want any unknown arguments
    print(FLAGS)
    model_name_or_path = FLAGS.ckpt
    tokenizer_name_or_path = FLAGS.ckpt
    max_length = FLAGS.max_length
    lr = FLAGS.lr
    num_epochs = FLAGS.num_epochs
    bsz = FLAGS.bsz
    if(FLAGS.device != None):
        device = FLAGS.device
    else:
        device = 0 if (torch.cuda.is_available()) else 'cpu'
    print("device", device)

    # train_data_path="/dccstor/weiz/remote_pycharm_dev/data/train_tiny.json"
    # test_data_path="/dccstor/weiz/remote_pycharm_dev/data/test_tiny.json"
    train_data_path = FLAGS.train_data_path
    val_data_path = FLAGS.val_data_path

    # step 0 fix seed if asked
    if(FLAGS.fix_seed != -1): # weiz 2024-04-01 add fix_seed
        fix_seed(FLAGS.fix_seed)
    else:
        print("seed not fixed")

    # step 1 get dataset
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    ansible_customization_dataset = create_dataset(train_data_path, val_data_path)

    if(FLAGS.padding):
        train_dataset = preprocess_dataset(ansible_customization_dataset['train'], tokenizer, max_length)
        train_dataset = AnsibleCustomizationDataset(train_dataset)
        val_dataset = preprocess_dataset(ansible_customization_dataset['val'], tokenizer, max_length)
        val_dataset = AnsibleCustomizationDataset(val_dataset)
    else:
        assert(FLAGS.bsz == 1) # weiz 2024-07-10, turn the assertion back on, where there is no padding, we need to make sure batch size is 1
        train_dataset = preprocess_dataset_no_padding(ansible_customization_dataset['train'], tokenizer, max_length)
        train_dataset = AnsibleCustomizationDataset(train_dataset)
        val_dataset = preprocess_dataset_no_padding(ansible_customization_dataset['val'], tokenizer, max_length)
        val_dataset = AnsibleCustomizationDataset(val_dataset)
        
    print("step 1 get dataset done")

    # step 2 get dataloader
    train_dataloader = DataLoader(
        train_dataset, shuffle=True, batch_size=bsz, pin_memory=True
    )
    val_dataloader = DataLoader(val_dataset, batch_size=1, pin_memory=True)
    print(len(train_dataloader))
    print(len(val_dataloader))
    print("step 2 get dataloader done")

    # for step, batch in enumerate(tqdm(train_dataloader)):
    #     batch = {k: v.to(device) for k, v in batch.items()}
    #     print(batch['input_ids'].shape)
    #     print(batch['attention_mask'].shape)
    #     print(batch['labels'].shape)
    #     print("-----")
    # 
    # 
    # return


    # step 3 get model
    if(FLAGS.use_flash_attn):
        base_model = AutoModelForCausalLM.from_pretrained(model_name_or_path, torch_dtype=torch.bfloat16, _attn_implementation="flash_attention_2") # note this branch has not been tested yet
    else:
        base_model = AutoModelForCausalLM.from_pretrained(model_name_or_path, torch_dtype=torch.bfloat16)
    if(FLAGS.peft == "pt"):
        if(FLAGS.pt_init == "text"):
            peft_config = PromptTuningConfig(
            task_type=TaskType.CAUSAL_LM,
            prompt_tuning_init=PromptTuningInit.TEXT,
            num_virtual_tokens= FLAGS.v_toks,
            prompt_tuning_init_text="Finish Ansible Task",
            tokenizer_name_or_path=model_name_or_path,
            )
        elif FLAGS.pt_init == "random":
            peft_config = PromptTuningConfig(
            task_type=TaskType.CAUSAL_LM,
            prompt_tuning_init=PromptTuningInit.RANDOM,
            num_virtual_tokens=FLAGS.v_toks,
            tokenizer_name_or_path=model_name_or_path,
        )
        else:
            print("Unknown FLAGS.pt_init ", FLAGS.pt_init)
    elif(FLAGS.peft == "lora"):
        # weiz 2025-04-15 add support of LoRA alllinear layers
        if FLAGS.target_modules == "alllinear":
            linear_layers_set = set()
            for name, module in base_model.named_modules():
                if isinstance(module, torch.nn.Linear):
                    last_name = name.split('.')[-1]
                    linear_layers_set.add(last_name)
            if(FLAGS.ckpt == "ibm-granite/granite-3b-code-base"):
                g3b_code_base_linear_layers = {'q_proj', 'down_proj', 'up_proj', 'gate_proj', 'o_proj', 'lm_head', 'v_proj', 'k_proj'}
                assert(linear_layers_set == g3b_code_base_linear_layers)
            target_modules_list = list(linear_layers_set)
        else:
            target_modules_list = FLAGS.target_modules.split(",")

        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r= FLAGS.r,
            lora_alpha=FLAGS.lora_alpha,
            target_modules=target_modules_list,
            lora_dropout=FLAGS.lora_dropout,
            bias = FLAGS.bias,
        )
    elif(FLAGS.peft == "full"): # weiz 2024-07-24
        pass # full do nothing
    else:
        print("Unknown peft type ", FLAGS.peft)
        sys.exit(-1)
    

    if(FLAGS.peft != "full"): # weiz 2024-07-24
        model = get_peft_model(base_model, peft_config)
        print(model.print_trainable_parameters())
    else:
        model = base_model
    


    # Step 4 get optimizer and learning rate scheduler
    betas=(FLAGS.beta1, FLAGS.beta2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=betas, eps=FLAGS.eps, weight_decay=FLAGS.wd) # weiz 2024-07-24, to align w/ Matt
    if(FLAGS.lr_scheme == "weiz"):
        lr_scheduler = get_linear_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=0,
            num_training_steps=(len(train_dataloader) * num_epochs / FLAGS.gradient_accumulation_steps), # weiz 2024-03-29 hand gradient_accumulation_steps
        )
    elif(FLAGS.lr_scheme == "matt"):
        lr_scheduler = get_cosine_with_min_lr_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=200,
            min_lr_rate=0.1,
            num_training_steps=(len(train_dataloader) * num_epochs / FLAGS.gradient_accumulation_steps)
        )
    else:
        print("Unknown learning rate scheme ", FLAGS.lr_scheme)
        sys.exit(-1)

    # step 5 train and evaluate
    model = model.to(device)
    training_losses=[] # weiz 2024-07-22 add support for recording training_losses
    eval_losses=[]
    training_logs_file = os.path.join(FLAGS.output_dir, FLAGS.training_logs)
    training_logs_writer = JSONLWriter(training_logs_file)
    training_logs_writer.write_args(FLAGS) # weiz 2025-04-16 add support for recording training logs
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        batch_per_epoch = 0
        macro_batch_loss = 0
        for step, batch in enumerate(tqdm(train_dataloader)):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(
                **batch)  # batch is a map that has input_ids, attention_mask, labels, each of which is a 8 x 64 tensor
            loss = outputs.loss
            if not torch.isnan(loss): # weiz 2024-04-02 handling NaN loss
                micro_batch_loss = loss.detach().float().item()
                total_loss += micro_batch_loss # weiz 2024-03-26 one batch loss NaN will knock off the total loss to NaN,  not ideal
                batch_per_epoch += 1
                seq_len = batch['input_ids'].shape[-1]
                print(f"Training: {micro_batch_loss=} {seq_len=} lr=", lr_scheduler.get_lr()[0])
                loss = loss / FLAGS.gradient_accumulation_steps # weiz 2024-07-24, could be a bug fix, previously I didn't scale the loss, that is essentially increased lr by a factor of gradient_accumulation_steps
                macro_batch_loss += loss.detach().float().item()
                loss.backward()
            else:
                seq_len = batch['input_ids'].shape[-1]
                print("Training loss NaN ignored, seq_len=", seq_len)
            real_step = step + 1
            if ((real_step) % FLAGS.gradient_accumulation_steps == 0 or (
                    real_step == len(train_dataloader))):  # weiz 2024-03-29, handle gradient_accumulation_steps
                print(f"{real_step=}")
                total_norm_before = calculate_grad_norm(model)
                print(f"Before clipping: {total_norm_before:.4f}")
                if(FLAGS.grad_clipping > 0): # weiz 2024-07-24, handle gradient clipping, to align with Matt
                    # weiz 2025-04-02, add gradients norm tracking
                    torch.nn.utils.clip_grad_norm_(model.parameters(), FLAGS.grad_clipping)
                    total_norm_after = calculate_grad_norm(model)
                    print(f"After clipping:  {total_norm_after:.4f}")
                training_logs_writer.write(step= (real_step / FLAGS.gradient_accumulation_steps), loss = macro_batch_loss, grad_norm=total_norm_before, lr=lr_scheduler.get_lr()[0])
                macro_batch_loss = 0 # weiz 2025-04-07 bug fixing, forgot to reset it to 0
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()
        training_losses.append(total_loss/batch_per_epoch)

        model.eval()
        eval_loss = 0
        eval_batch_per_epoch = 0
        eval_preds = []
        for step, batch in enumerate(tqdm(val_dataloader)):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.no_grad():
                outputs = model(**batch)
            loss = outputs.loss
            if not torch.isnan(loss): # weiz 2024-04-03 handle NaN loss
                micro_batch_loss = loss.detach().float().item()
                eval_loss += micro_batch_loss # weiz 2024-03-26 one batch loss NaN will knock off the total loss to NaN,  not ideal
                eval_batch_per_epoch += 1
                seq_len=batch['input_ids'].shape[-1]
                print(f"Evaluating: {micro_batch_loss=} {seq_len=}")
                # eval_preds.extend(
                #    tokenizer.batch_decode(torch.argmax(outputs.logits, -1).detach().cpu().numpy(), skip_special_tokens=True)
                # )
            # for pred in eval_preds:
            # print(pred)
        eval_losses.append(eval_loss / eval_batch_per_epoch)
        eval_epoch_loss = eval_loss / len(val_dataloader)
        #eval_ppl = torch.exp(eval_epoch_loss)
        train_epoch_loss = total_loss / len(train_dataloader)
        #train_ppl = torch.exp(train_epoch_loss)
        #print(f"{epoch=}: {train_ppl=} {train_epoch_loss=} {eval_ppl=} {eval_epoch_loss=}") # weiz 2024-03-26 one batch loss NaN will knock off the total loss to NaN,  not ideal

        # weiz 2025-03-24 save per epoch 
        ckpt_output_dir = os.path.join(FLAGS.output_dir, f"ckpt_epoch_{epoch + 1}")
        model.save_pretrained(ckpt_output_dir)
        tokenizer.save_pretrained(ckpt_output_dir)

    # step 6 weiz 2024-07-12 merge the lora adaptor in the end if the merge flag is on
    # weiz 2025-04-02, to comply with the 2024-07-12 tradition, merge the last ckpt if lora_merge flag is on
    if(FLAGS.peft=="lora" and FLAGS.lora_merge):
        last_epoch_ckpt_path = os.path.join(FLAGS.output_dir, f"ckpt_epoch_{FLAGS.num_epochs}")
        merged_model = PeftModel.from_pretrained(base_model, last_epoch_ckpt_path)
        merged_model = merged_model.merge_and_unload()
        merged_ckpt_path = os.path.join(FLAGS.output_dir, f"merged_ckpt_epoch_{FLAGS.num_epochs}")
        merged_model.save_pretrained(merged_ckpt_path)
        tokenizer.save_pretrained(merged_ckpt_path)
    
    # step 7 write training losses and eval losses to report file weiz-2024-07-22
    assert(len(training_losses) == len(eval_losses))
    assert(num_epochs == len(training_losses))
    report_file_path = os.path.join(FLAGS.output_dir, FLAGS.report_file)
    with open(report_file_path, 'w') as file:
        # Write the header
        file.write("Epoch\tTraining loss\tVal loss\n")
        # Write the data rows
        for epoch in range(num_epochs):
            file.write(f"{epoch+1}\t{training_losses[epoch]}\t{eval_losses[epoch]}\n")




if __name__ == "__main__":
    main()
