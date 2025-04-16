#!/usr/bin/env bash
if [ -z "$FT_HOME" ]; then
  echo "Error: FT_HOME is not set. Please source ft.profile first!"
  exit 1
fi

# Check argument count
if [ "$#" -ne 5 ]; then
    echo "Usage: $0 <train_data> <val_data> <ckpt> <output_dir> <peft>"
    exit 1
fi
# Assign arguments
train_data=$1
val_data=$2
ckpt=$3
output_dir=$4
peft=$5

# Check that all paths exist
for path in "$train_data" "$val_data" "$output_dir"; do
    if [ ! -e "$path" ]; then
        echo "Error: Path '$path' does not exist."
        exit 1
    fi
done

: "${gas:=4}"
: "${lr:=1e-5}"
: "${num_epochs:=3}"



train_full(){
    python ${FT_HOME}/ft.py \
    --train_data_path ${train_data} \
    --val_data_path ${val_data} \
    --ckpt ${ckpt} \
    --lr $lr \
    --gradient_accumulation_steps $gas \
    --num_epochs ${num_epochs} \
    --output_dir ${output_dir}
}

train_lora(){
    python ${FT_HOME}/ft.py \
    --train_data_path ${train_data} \
    --val_data_path ${val_data} \
    --ckpt ${ckpt} \
    --peft lora \
    --lora_merge \
    --lr $lr \
    --gradient_accumulation_steps $gas \
    --num_epochs ${num_epochs} \
    --output_dir ${output_dir}
}

if [ "$peft" == "full" ]; then
    train_full
elif [ "$peft" == "lora" ]; then
    train_lora
else
    echo "Unknown peft mode: $peft"
    exit 1
fi
