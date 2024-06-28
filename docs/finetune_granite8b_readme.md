# Fine-tune granite-8b
## Debugging granite-8b
On my mac, 
```bash
cd /Users/weiz/ibm/vela_on_boarding # workding directory
s3fs weiz-cos-bucket ./weiz_bucket/ -o url=https://s3.us-east.cloud-object-storage.appdomain.cloud -o passwd_file=./s3fscreds # mount weiz_bucket
helm template -f ./helm_charts/interactive.yml enqueue-job/chart/ | tee my-appwrapper.yaml | oc create -f - # launch Vela pod
oc rsh 'weiz-inter-master-0' # rsh into Vela pod
### now on Vela (at /app directory)
bash # use bash instead of the default sh
python3.11 -m venv mV # create mV virtual env
source mV/bin/activate # activate mV
pip install -r ../weiz_bucket/resources/uli_requirements.txt # install uli requirements for granite8b and deepspeed
tar -xvzf /weiz_bucket/resources/vscode-server-linux-x64-web.tar.gz -C ./ # untar Fabian's vscode 
mkdir .vscode-server-insiders # create folder where vscode writes cache files
source /weiz_bucket/envs/vscode.profile # source some envs needed by vscode
$HOME/vscode-server-linux-x64-web/bin/code-server-insiders --without-connection-token --accept-server-license-terms > $HOME/code-server.log 2>&1 & # start vscode
oc port-forward weiz-inter-master-0 8000:8000 # forward from pod to my local mac
```
Now on my Mac's web-browser, I can open ```http://localhost:8000/``` and then install python-extension (release version) and then start coding


## Fine-tune granite-8b (LoRA)


## Fine-tune granite-8b (FSDP)
