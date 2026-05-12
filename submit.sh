#!/bin/bash

##*************************
## Allocation related
##*************************
#SBATCH --account=open

## Uncomment relevant lines if GPU
##SBATCH --account=
##SBATCH --gpus=1
##SBATCH --cpus-per-gpu=8

##*************************
## Choose partition
##*************************
##SBATCH --partition=sla-prio
##SBATCH --partition=burst
##SBATCH --qos=burst4x

##*************************
## Reservation time
##*************************
#SBATCH --time=8:00:00

##*************************
## Hardware Settings
##*************************
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=12
#SBATCH --cpus-per-task=1

## Only specify total memory needed
##SBATCH --mem=32G
## or memory per cpu
#SBATCH --mem-per-cpu=8gb

##*************************
## Job arrays
##*************************
## 100 arrays with only 5 available at a time
##SBATCH --array=1-100%5

##*************************
## Job name
##*************************
#SBATCH --job-name=rtn_error

##*************************
## Output:
##*************************
#SBATCH --output=logs/R-%x.%j.out

##*************************
## Email related
##*************************
#SBATCH --mail-user=wab5202@psu.edu
#SBATCH --mail-type=END

##************************
## Send requeue signal
##*************************
#SBATCH --signal=SIGUSR1@90

cd /storage/work/wab5202/rtn-analysis
echo "Moving into Bill's folder: $(pwd)"

echo "Starting job"
echo "Job id: $SLURM_JOBID"
date

echo "Changing into $SLURM_SUBMIT_DIR"
cd $SLURM_SUBMIT_DIR

echo "Activating environments"
source .venv/bin/activate
echo $(python --version)

echo "Calling script"
date
uv run --active python grid.py --beta1 1 --beta2 2 --scale1 2 --scale2 4
date
echo "Process completed"