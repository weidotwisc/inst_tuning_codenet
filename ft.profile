#!/usr/bin/env bash
DIR=$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )
export FT_HOME=$DIR

# Get the hostname
HOSTNAME=$(hostname)

# Set PYTHON_EXECUTABLE_PATH based on hostname
if [ "$HOSTNAME" = "f5" ]; then
    export FT_HOST="dyce"
elif [[ "$HOSTNAME" == ccc* ]]; then
    export FT_HOST="ccc"
elif [[ "$HOSTNAME" == weiz* ]]; then
    export FT_HOST="vela"
else    
    echo "Hostname does not match any specified pattern."
    exit 1
fi

if [ "$FT_HOST" = "dyce" ]; then
    export FT_DATASET_HOME="/mnt/nfs/d3nvme0/userhomes/weiz/dataset"
elif [ "$FT_HOST" = "ccc" ]; then
    export FT_DATASET_HOME="/dccstor/weiz/dataset"
elif [ "$FT_HOST" = "vela" ]; then 
    export FT_DATASET_HOME="/weiz_bucket/dataset"
else
    echo "Unknown $FT_HOST"
    exit 1
fi