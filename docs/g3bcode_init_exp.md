Granite 3B Code Initial Experiments


# Experiment (I) 
This experiment follows Matthew Stallone's recipe and conducts initial Codenet instruction-tuning experiments on top of granite3b code model
## Model
```
ibm-granite/granite-3b-code-base
```

## Data
### Original data (on CCC)
```
/dccstor/ai4code-ansible/shared/CodeNet/training_data/CITV4_1M_4tasks/CITV4_1M_4tasks_train_filtered_majority_voting.jsonl
```
It has 205361 samples, contains multiple languages and tasks. 

### Massages original data to general and classic data format that can be consumed by my training pipeline

