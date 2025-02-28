#!/usr/bin/env bash
jbsub -q platform -cores 2+1 -mem 600G -require a100_80gb -out job.stdout -err job.stderr sh ./run.sh