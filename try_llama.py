import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import LlamaForCausalLM, LlamaTokenizer, LlamaConfig
device = "cuda"
model_id="/gpfs/users/weiz/ckpts/llama/llama-3.1-8b"
#model_id="/gpfs/users/weiz/ckpts/llama/llama-3.1-8b-instruct"


# Section I: Tokenizer
# Retrieve the vocabulary mapping (token string -> token id).
tokenizer = AutoTokenizer.from_pretrained(model_id)
vocab = tokenizer.get_vocab()

# Step 1 check eos token
# Retrieve the EOS token and its corresponding ID
eos_token = tokenizer.eos_token
eos_token_id = tokenizer.eos_token_id

print("EOS token:", eos_token)
print("EOS token id:", eos_token_id)

# Step 2 check pad token
# Retrieve the pad token and its corresponding ID
pad_token = tokenizer.pad_token
pad_token_id = tokenizer.pad_token_id

print("Pad token:", pad_token)
print("Pad token id:", pad_token_id)

# If no pad token is set, you might want to assign one (for example, using the eos token):
if pad_token is None:
    print("No pad token is set by default. Consider assigning one manually, for example:")
    print("tokenizer.pad_token = tokenizer.eos_token")

# Step 3 check if this <PAD> token is already in the vocab, hopefully it is not
# Define the token you want to test.
token_to_check = "<PAD>"
if token_to_check in vocab:
    print(f"The token '{token_to_check}' exists in the vocabulary.")
else:
    print(f"The token '{token_to_check}' does NOT exist in the vocabulary.")

# Section II: model
model = AutoModelForCausalLM.from_pretrained(model_id, device_map=device)
model.eval()
print(model)

