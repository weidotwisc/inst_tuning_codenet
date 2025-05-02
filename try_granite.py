import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
device = "cuda" # or "cpu"
model_path = "ibm-granite/granite-8b-code-base"
model_path = "ibm-granite/granite-3.2-8b-instruct"
model_path = "Qwen/Qwen3-0.6B"
#model_path = "ibm-granite/granite-3b-code-base"
tokenizer = AutoTokenizer.from_pretrained(model_path)
# drop device_map if running on CPU
model = AutoModelForCausalLM.from_pretrained(model_path, device_map=device)




def inference():
    model.eval()
    # change input text as desired
    input_text = "def generate():"
    # tokenize the text
    input_tokens = tokenizer(input_text, return_tensors="pt")
    # transfer tokenized inputs to the device
    for i in input_tokens:
        input_tokens[i] = input_tokens[i].to(device)
    # generate output tokens
    output = model.generate(**input_tokens)
    # decode output tokens into text
    output = tokenizer.batch_decode(output)
    # loop over the batch to print, in this example the batch size is 1
    for i in output:
        print(i)

def print_model():
    print(model)


def print_linear_layer_names():
    linear_layers = set()
    base_model = model
    for name, module in base_model.named_modules():
        if isinstance(module, torch.nn.Linear):
            last_name = name.split('.')[-1]
            linear_layers.add(last_name)
    # Print all found Linear layers
    for name in linear_layers:
        print(f"{name}")

#print_linear_layer_names()
print_model()
