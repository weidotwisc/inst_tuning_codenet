# Overview
Two steps involved
1. Copy the humaneval code repo to your Vela workspace
2. Run human eval against your checkpoint


# Human-eval details

## Step 1 Copy human-eval code repo (from CCC) to your workspace

```bash
/dccstor/ai4code-ansible3/weiz/luca/bigcode-evaluation-harness
```

## Step 2 Run it
Go to where ```bigcode-evaluation-harness``` is located.
```bash
ckpt_path="ibm-granite/granite-3b-code-base"
save_result_path="result.json"
accelerate launch main.py --model ${ckpt_path} --metric_output_path ${save_result_path} --tasks humanevalsynthesize-python --allow_code_execution --prompt octocoder_ibm  --precision bf16 --max_new_tokens 512 --batch_size 1 --n_samples 1 --do_sample False --trust_remote_code --save_generations
```

Notice only when evaluating ```ibm-granite/granite-3b-code-instruct```, you  need to set ```--prompt octocoder_system```, otherwise stick to ```--prompt octocoder_ibm ```.
