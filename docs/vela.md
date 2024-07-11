This file documents the experiments done on Vela

# Prepare an environment that is compatible to CCC
```bash
# step 0 (if neccessary) kill existing interactive session to try requirements.txt
oc delete appwrapper weiz-inter
# step 1 start interactive session (assuming at /Users/weiz/ibm/vela_on_boarding) 
helm template -f ./helm_charts/interactive.yml enqueue-job/chart/ | tee my-appwrapper.yaml | oc create -f -
# step 2 log into the pod and start doing real stuff
oc rsh 'weiz-inter-master-0'
bash
python3.11 -m venv mV
source mV/bin/activate
pip install --upgrade pip
pip install -r /weiz_bucket/code/inst_tuning_codenet/resources/ccc_codenet_requirements.txt
pip install flash-attn==2.5.9.post1  # not sure why flash-attn is so flashy
```


# Checkout code and run in interactive session
```bash
# step 0 prep the code directory (if neccessary)
cd /Users/weiz/ibm/vela_on_boarding/
s3fs weiz-cos-bucket ./weiz_bucket -o url=https://s3.us-east.cloud-object-storage.appdomain.cloud -o passwd_file=./s3fscreds
cd weiz_bucket/code
git clone git@github.ibm.com:weiz/inst_tuning_codenet.git # take a long time to clone, stupid cos
# step 1 run the sample example
cd /weiz_bucket/code/inst_tuning_codenet/
source ft.profile
python ft.py # works perfect
```

# Misc
## Misc 1 we can git clone inside Vela by 
```bash
git clone https://${GIT_PAT}@github.ibm.com/weiz/inst_tuning_codenet.git
```
