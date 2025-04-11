#!/usr/bin/env bash
if [ -z "$FT_HOME" ]; then
  echo "Error: FT_HOME is not set. Please source ft.profile first!"
  exit 1
fi

# Check argument count
if [ "$#" -ne 4 ]; then
    echo "Usage: $0 <train_data> <val_data> <ckpt> <output_dir>"
    exit 1
fi
# Assign arguments
train_data=$1
val_data=$2
ckpt=$3
output_dir=$4

# Check that all paths exist
for path in "$train_data" "$val_data" "$output_dir"; do
    if [ ! -e "$path" ]; then
        echo "Error: Path '$path' does not exist."
        exit 1
    fi
done

num_epochs=3
export CUDA_VISIBLE_DEVICES=0
python ${FT_HOME}/ft.py \
--train_data_path ${train_data} \
--val_data_path ${val_data} \
--ckpt ${ckpt} \
--num_epochs ${num_epochs} \
--output_dir ${output_dir}