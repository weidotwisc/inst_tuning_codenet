Hyper-parameter search for Ansible Instruction tuning 

# Explore
Refer to ```/dccstor/weiz/bikinie/ansible_it/2024-07-25/search.sh```
```bash
#!/usr/bin/env bash
# Define the possible values for each variable
ranks=(8 16 32)
alphas=(32 64 128)
epochs=(1 5 10)

#ranks=(8)
#alphas=(32)
#epochs=(1)

explore() {
    local rank=$1
    local alpha=$2
    local epoch=$3
    local dirname="run_rank${rank}_alpha${alpha}_epoch${epoch}"
    mkdir -p $dirname
    pushd $dirname
    git clone git@github.ibm.com:weiz/inst_tuning_codenet.git
    cd inst_tuning_codenet/scripts/ccc
    rm run.sh
    cat <<EOL > run.sh
#!/usr/bin/env bash
source /u/weiwisc/envs/codenet.profile
source ../../ft.profile
train_data_path="/dccstor/weiz/dataset/ansible_it/backgen_mm1_v1_classic_train.json"
test_data_path="/dccstor/weiz/dataset/ansible_it/backgen_mm1_v1_classic_test.json"
ckpt="/dccstor/weiz/ckpts/ept-ansible/granite-8b-yaml-271"
python \${FT_HOME}/ft.py --ckpt \${ckpt} --train_data_path \${train_data_path} --test_data_path \${test_data_path} --num_epochs ${epoch} --r ${rank} --lora_alpha ${alpha} --peft lora
EOL
    echo "Rank: $rank, Alpha: $alpha, Epoch: $epoch"
    chmod +x ./run.sh
    ./launch.sh
    popd
}

# Iterate over each combination of rank, alpha, and epoch
for rank in "${ranks[@]}"; do
  for alpha in "${alphas[@]}"; do
    for epoch in "${epochs[@]}"; do
        explore "$rank" "$alpha" "$epoch"
    done
  done
done
```

# Collect 
Refer to ```/dccstor/weiz/bikinie/ansible_it/2024-07-25/collect.sh```
```bash
#!/usr/bin/env bash


# Define the possible values for each variable
ranks=(8 16 32)
alphas=(32 64 128)
epochs=(1 5 10)

#ranks=(8)
#alphas=(32)
#epochs=(1)

collect() {
    local rank=$1
    local alpha=$2
    local epoch=$3
    local dirname="run_rank${rank}_alpha${alpha}_epoch${epoch}"
    
    eval_loss=`tail -n 1 $dirname/inst_tuning_codenet/scripts/ccc/report.csv | cut -d$'\t' -f3`
    echo $dirname $eval_loss
   
}

# Iterate over each combination of rank, alpha, and epoch
for rank in "${ranks[@]}"; do
  for alpha in "${alphas[@]}"; do
    for epoch in "${epochs[@]}"; do
        collect "$rank" "$alpha" "$epoch"
    done
  done
done
```
Then run 
```bash
./collect.sh | sort -k2,2
```
You will see
```
run_rank8_alpha128_epoch10 0.17893401458859443
run_rank16_alpha128_epoch10 0.18114647227805108
run_rank32_alpha128_epoch10 0.18171395614437644
run_rank16_alpha128_epoch5 0.19620356144325343
run_rank8_alpha128_epoch5 0.19633095485449303
run_rank32_alpha128_epoch5 0.19724615661718417
run_rank8_alpha64_epoch10 0.2100364092187374
run_rank32_alpha64_epoch10 0.21105196596530731
run_rank16_alpha64_epoch10 0.2116024924867088
run_rank8_alpha64_epoch5 0.22053191497863736
run_rank32_alpha64_epoch5 0.22067672325414606
run_rank16_alpha64_epoch5 0.220684991593007
run_rank16_alpha32_epoch10 0.23165819440968335
run_rank32_alpha32_epoch10 0.23184397336095572
run_rank8_alpha32_epoch10 0.23198824421619066
run_rank16_alpha128_epoch1 0.23261907777632587
run_rank8_alpha128_epoch1 0.2341224536241498
run_rank32_alpha128_epoch1 0.23488293108763172
run_rank8_alpha32_epoch5 0.23814563550520687
run_rank16_alpha32_epoch5 0.23852292862487956
run_rank32_alpha32_epoch5 0.23908172102761455
run_rank32_alpha64_epoch1 0.24849745665909723
run_rank8_alpha64_epoch1 0.24874051632359623
run_rank16_alpha64_epoch1 0.24891530736815184
run_rank32_alpha32_epoch1 0.26406086646718907
run_rank8_alpha32_epoch1 0.2648094992572442
run_rank16_alpha32_epoch1 0.26493434512522074
```
So we should use ```rank 8, alpha 128 and epoch 10```.

# Run Ansible IT job on Vela
The workspace directory (weiz_bucket/bikinie/ansible_it/2024-07-30/g8b-code-base-ept-it) looks like this:
```bash
.
├── inst_tuning_codenet
│   ├── scripts
│   │   └── vela
│   │       └── run.sh
│   
├── job.yml

```
We first copy the code  ```inst_tuning_codenet``` to workspace, then in ```run.sh``` we specify the running parameters and data directories, then we have a ```job.yml``` that specifies the Vela job which calls the ```run.sh```

## Ansible IT : weiz-g8b-code-base-ept-ansible-it
```bash
# step 1 on mac, create workspace directory
mkdir -p ~/ibm/vela_on_boarding/weiz_bucket/bikinie/ansible_it/2024-07-30/g8b-code-base-ept-it
cd ~/ibm/vela_on_boarding/weiz_bucket/bikinie/ansible_it/2024-07-30/g8b-code-base-ept-it
# step 2 copy code (notice git clone usually fails on cos bucket)
cp -r /tmp/inst_tuning_codenet ./
# step 3 edit inst_tuning_code/scripts/vela/run.sh to (see below section)
/Users/weiz/ibm/vela_on_boarding/weiz_bucket/bikinie/ansible_it/2024-07-30/g8b-code-base-ept-it/inst_tuning_codenet/scripts/vela/run.sh
# step 4 create job.yaml (see below section)
/Users/weiz/ibm/vela_on_boarding/weiz_bucket/bikinie/ansible_it/2024-07-30/g8b-code-base-ept-it/job.yml
# step 5 launch job
helm template -f job.yml ~/ibm/vela_on_boarding/enqueue-job/chart | tee my-appwrapper.yaml | oc create -f -
```

## run.sh
```bash
#!/usr/bin/env bash
source /app/mV/bin/activate
source ../../ft.profile
# Ansible IT
train_data_path="${FT_DATASET_HOME}/ansible_it/backgen_mm1_v1_classic_train.json"
test_data_path="${FT_DATASET_HOME}/ansible_it/backgen_mm1_v1_classic_test.json"
ckpt="/nd_bucket/wisdom/ckpt/ept-ansible/granite-8b-yaml-271/"
num_epochs=10
alpha=128
rank=8
(python ${FT_HOME}/ft.py --train_data_path ${train_data_path} --test_data_path ${test_data_path} --ckpt ${ckpt} --num_epochs ${num_epochs} --lora_merge --peft lora --num_epochs ${num_epochs} --r ${rank} --lora_alpha ${alpha} > job.stdout) &> job.stderr
```

## job.yml
```bash
# Job name and namespace
namespace: code
jobName: weiz-g8b-code-base-ept-ansible-it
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
    - cd /weiz_bucket/bikinie/ansible_it/2024-07-30/g8b-code-base-ept-it/inst_tuning_codenet/scripts/vela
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


