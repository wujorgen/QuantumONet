#!/bin/bash
#SBATCH --job-name=LIGHTNINGBURGER11
#SBATCH --output=LIGHTNINGBURGER11_OUT.txt
#SBATCH --error=LIGHTNINGBURGER11_ERR.txt
#SBATCH --cluster=smp
#SBATCH --partition=smp
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=2-00:00:00
#SBATCH --mail-user=jow243@pitt.edu    
#SBATCH --mail-type=END,FAIL

echo "JOB START"
echo "$(date)"

echo "WORKING DIRECTORY"
echo "$(pwd)"

module load gcc/8.2.0
module load python/ondemand-jupyter-python3.11
echo "Modules loaded."

# source activate /ihome/pgivi/jow243/.conda/envs/mlenv
source activate /ix/pgivi/jow243/envs/lightning-qml/
echo "Python env loaded."
echo "$(which python)"

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
# export XLA_FLAGS=--xla_cpu_multi_thread_eigen=false

# cd /ihome/pgivi/jow243/code/qml4pde/QMLmodels

echo "Calling training script..."
python -u train_qnnnet_burgers_lightning.py 11

echo "JOB END"
echo "$(date)"

crc-job-stats
