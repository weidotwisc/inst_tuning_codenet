This file documents the experiments done on CCC

# install an environment that is compatible to Vela
To install a new virtual environment on CCC at ```/dccstor/weiz``` so that I have lots of space, 
refer to https://github.ibm.com/weiz/sft#section-41-install-pyenv-to-dccstorweiz-so-that-i-have-more-space-for-pyenv

```bash
source ~/envs/pyenv_dcc.profile
pyenv virtualenv 3.11.0 codenet # do it only once to create codenet virtualenv
pyenv local codenet
pip install -r resources/uli_requirements.txt
pip install datasets # maybe later merge it into uli_requirements.txt
pip install peft # maybe later merge it into uli_requirements.txt
```
