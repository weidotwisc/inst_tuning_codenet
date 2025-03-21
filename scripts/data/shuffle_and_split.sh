#!/usr/bin/env bash
if [ -z "${FT_HOME}" ]; then
    echo "Error: FT_HOME is not defined. Please set it before running this script." >&2
    exit 1
fi
shuffle_and_split() {
  # Check if exactly one argument is provided
  if [ "$#" -ne 1 ]; then
    echo "Usage: split_jsonl input_file.jsonl"
    return 1
  fi

  input_file="$1"
  
  # Verify the input file exists
  if [ ! -f "$input_file" ]; then
    echo "Error: File '$input_file' not found!"
    return 1
  fi

  # Derive the base name (remove the file extension)
  base="${input_file%.*}"
  
  # Define output file names
  shuf_file="${base}_shuf.jsonl"
  train_file="${base}_train.jsonl"
  val_file="${base}_val.jsonl"
  test_file="${base}_test.jsonl"

  # Step 1: Shuffle the input file and save it to the shuf file
  shuf "$input_file" > "$shuf_file"

  # Step 2: Count total number of lines in the shuffled file
  total_lines=$(wc -l < "$shuf_file")
  echo "Total lines: $total_lines"

  # Calculate the number of lines for each split
  train_lines=$(( total_lines * 80 / 100 ))
  val_lines=$(( total_lines * 10 / 100 ))
  test_lines=$(( total_lines - train_lines - val_lines ))

  echo "Training lines: $train_lines"
  echo "Validation lines: $val_lines"
  echo "Test lines: $test_lines"

  # Split the file into train, validation, and test datasets
  head -n "$train_lines" "$shuf_file" > "$train_file"
  tail -n +"$(( train_lines + 1 ))" "$shuf_file" | head -n "$val_lines" > "$val_file"
  tail -n "$test_lines" "$shuf_file" > "$test_file"

  echo "Splitting complete. Files created:"
  echo "  Shuffled: $shuf_file"
  echo "  Training: $train_file"
  echo "  Validation: $val_file"
  echo "  Test: $test_file"
}

input_file=${FT_DATASET_HOME}/codenet/java_python_sft.jsonl
shuffle_and_split $input_file
input_file=${FT_DATASET_HOME}/codenet/ccg_sft.jsonl
shuffle_and_split $input_file
input_file=${FT_DATASET_HOME}/codenet/cfc_sft.jsonl
shuffle_and_split $input_file
# # If the script is executed directly, call the function with the provided argument.
# if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
#   if [ "$#" -ne 1 ]; then
#     echo "Usage: $0 input_file.jsonl"
#     exit 1
#   fi
#   split_jsonl "$1"
# fi

