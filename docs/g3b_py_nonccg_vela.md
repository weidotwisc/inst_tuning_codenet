
Fine-tune g3b-code-base model w/ non CCG python CodeNet data (2024-07-31)
# Base Model
ibm-granite/granite-3b-code-base 

# Data
## Original data on CCC
```bash
/dccstor/ai4code-ansible/shared/CodeNet/training_data/CITV4_1M_4tasks/CITV4.1_1M_4tasks_python_train_filtered_majority_voting.jsonl
```

32812 samples

## Filter data to get the non CCG task
```bash
jq -c 'select(.task_name != "CCG")' CITV4.1_1M_4tasks_python_train_filtered_majority_voting.jsonl > /dccstor/weiz/dataset/codenet_it/g3bcode_init_python_nonccg/py_nonccg_16k_orig.jsonl
```

```bash
wc -l py_nonccg_16k_orig.jsonl
``` 
returns
16492

# Experiment
The workspace is at ```weiz_bucket/bikinie/codenet_it/2024-07-31```

First copy ```inst_tuning_codenet``` over by
```bash
cp -r inst_tuning_codenet /Users/weiz/ibm/vela_on_boarding/weiz_bucket/bikinie/codenet_it/2024-07-31
```

Then copy ```bigcode-evaluation-harness``` over by 
```bash
sed -i '' '17d' main.py # Mac way of doing in place sed delete line
cp -r bigcode-evaluation-harness /Users/weiz/ibm/vela_on_boarding/weiz_bucket/bikinie/codenet_it/2024-07-31
```

In ```/Users/weiz/ibm/vela_on_boarding/weiz_bucket/bikinie/codenet_it/2024-07-31/inst_tuning_codenet/scripts/vela/run.sh```, edit it like this
```bash
#!/usr/bin/env bash
source /app/mV/bin/activate
source ../../ft.profile

train_data_path="${FT_DATASET_HOME}/codenet_it/g3bcode_init_python_nonccg/py_nonccg_16k_train.jsonl"
test_data_path="${FT_DATASET_HOME}/codenet_it/g3bcode_init_python_nonccg/py_nonccg_16k_test.jsonl"
ckpt="ibm-granite/granite-3b-code-base"

num_epochs=3
wd=0.1
lr=2e-5
beta1=0.9
beta2=0.95
eps=1e-10
grad_clipping=1
bsz=1
gradient_accumulation_steps=128
lr_scheme=matt
peft=full
(python ${FT_HOME}/ft.py --train_data_path ${train_data_path} --test_data_path ${test_data_path} --ckpt ${ckpt} --num_epochs ${num_epochs} --wd ${wd} --lr ${lr} --beta1 ${beta1} --beta2 ${beta2} --eps ${eps} --grad_clipping ${grad_clipping} --bsz ${bsz} --gradient_accumulation_steps ${gradient_accumulation_steps} --lr_scheme ${lr_scheme} --peft ${peft} > job.stdout) &> job.stderr

```

In ```/Users/weiz/ibm/vela_on_boarding/weiz_bucket/bikinie/codenet_it/2024-07-31/bigcode-evaluation-harness/run.sh```, edit it like this
```bash
#!/usr/bin/env bash
source /app/mV/bin/activate
num_epochs=3
for ((i = 1; i <= num_epochs; i++))
do
    parent_dir="$(dirname "$(pwd)")"
    ckpt_path="$parent_dir/inst_tuning_codenet/scripts/vela/peft_ckpts/epoch_${i}"
    #ckpt_path="ibm-granite/granite-3b-code-base"
    save_result_path="evaluation_results_epoch${i}.json"
    accelerate launch main.py --model ${ckpt_path} --metric_output_path ${save_result_path} --tasks humanevalsynthesize-python --allow_code_execution --prompt octocoder_ibm  --precision bf16 --max_new_tokens 512 --batch_size 1 --n_samples 1 --do_sample False --trust_remote_code --save_generations
done
```

Finally, the ```job.xml``` looks like this:
```bash
# Job name and namespace
namespace: code
jobName: weiz-g3b-code-base-codenet-it-py-nonccg
priority: "default-priority"
disableRequeuing: true

# added label
customLabels:
  - key: "project-name"
    value: "wca4a"

# Container image to be used
#    Checkout https://github.com/foundation-model-stack/base-images/pkgs/container/base for other publicly available pytorch-nightly images
#containerImage: ghcr.io/foundation-model-stack/base:pytorch-latest-nightly-20230126
# Use Nicolas' container image
imagePullSecrets:
  - name: all-icr-io
containerImage:  us.icr.io/cil15-shared-registry/nd/megatron:1


# Runtime hardware specifications
numPods: 1
numCpusPerPod: 1
numGpusPerPod: 1
totalMemoryPerPod: 1024Gi

# Set up the environment
environmentVariables:
  - name: GIT_PAT
    secret:
      key: accesstoken
      name: weiz-git-access
  

# Commands
setupCommands:
    # - apt-get install -y emacs
    - python3.11 -m venv mV
    - . mV/bin/activate
    - pip install --upgrade pip
    - pip install -r /weiz_bucket/code/inst_tuning_codenet/resources/ccc_codenet_requirements.txt
    - pip install flash-attn==2.5.9.post1
    - cd /weiz_bucket/bikinie/codenet_it/2024-07-31/inst_tuning_codenet/scripts/vela
    - ./run.sh
    - cd /weiz_bucket/bikinie/codenet_it/2024-07-31/bigcode-evaluation-harness
    - ./run.sh


# Volumes
volumes:
    - name: wca4a-storage-pvc
      claimName: wca4a-storage-pvc
      mountPath: /dccstor

    - name: nd-storage
      claimName: nd-pvc-perf
      mountPath: /nd_bucket

    - name: scratch
      claimName: weiz-storage-pvc
      mountPath: "/weiz_bucket"
    

mainProgram: test.py
```

To launch this job.xml in ```/Users/weiz/ibm/vela_on_boarding/weiz_bucket/bikinie/codenet_it/2024-07-31```, do
```bash
helm template -f job.yml ~/ibm/vela_on_boarding/enqueue-job/chart | tee my-appwrapper.yaml | oc create -f -
```



