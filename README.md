# inst_tuning_codenet
# Resources
## Dataset
(1) Octo-pack data
https://huggingface.co/datasets/bigcode/guanaco-commits

(2) IBM data
```/dccstor/sports/ai4code/granite_code_models_huggingface_instruction_tuning_data/part0.jsonl```

(3) CodeNet instruction tuning data
```/dccstor/ai4code-ansible/shared/CodeNet/instruction_tuning/CITV3.3_200k_3tasks_train.json```

These three tasks: ```"CCG (code generation) "
"CFC (fixed code)"
"CRRE (fixed runtime error)" ```

Two languages: ```Java Python```. For now just use CCG and Python

## Model
### Baseline granite-8bmodel
https://huggingface.co/ibm-granite/granite-8b-code-base
### EPT Ansible 8b 
```bash
s3://nd-bucket/wisdom/ckpt/ept-ansible/granite-8b-yaml-271/
```
### EPT Ansible + IT 8b
```bash
s3://nd-bucket/wisdom/ckpt/granite/instruct/it_053124/gbc8b-y271-it-gua-fpgm-cpfta-20240531-140356/transformers_compatible/ckpt_step_849/
```


## Training pipeline
(1) SFT
https://github.com/foundation-model-stack/fms-hf-tuning

(2) dolomite
https://github.com/ibm-granite/dolomite-engine/

Seems that I have also used Nicolas's code before at https://github.ibm.com/weiz/instruction_tuning_ansible

# Plans
## LoRA + granite8b
This is just to make sure I can use granite8b model

## Pipeline cleaing
(1) First examine Octo-pack dataset from HF, get stats (e.g., samples numbers, token numbers , what is ```eos``` token and etc)

(2) Prepare Octo-pack data into a data format consumable by SFT, ideally using

```Question:\n{input}\n\nAnswer:\n{output}<|endoftext|>```

Maybe ask Luca to do the eval of this model.

(3) Get the configuration file from 

```bash
s3://nd-bucket/wisdom/ckpt/granite/instruct/it_053124/gbc8b-y271-it-gua-fpgm-cpfta-20240531-140356/transformers_compatible/ckpt_step_849/
```

for the hyper-params, and train.
Actually, the HPs are stored in
```bash
/nd_bucket/wisdom/ckpt/granite/instruct/it_053124/gbc8b-y271-it-gua-fpgm-cpfta-20240531-140356/ckpt_step_849/training_flags.json
```

## Do CodeNet
(1) Use CodeNet instruction tuning data

(2) Use HumanEval to evaluate it

Note that I have done HumanEval at https://github.ibm.com/weiz/code_llm_eval

## Use IBM data
We might use IBM data and dolomite for instruction-tuning on granite8b model and let Luca eval it.

# Evaluation
## humaneval
https://github.ibm.com/ai-models-architectures/bigcode-evaluation-harness
```bash
git clone git@github.ibm.com:ai-models-architectures/bigcode-evaluation-harness.git
```
Remove the 17th line in main.py
