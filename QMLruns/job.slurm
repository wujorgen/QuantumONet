#!/bin/bash
#SBATCH --job-name=13burgers
#SBATCH --output=%x_%j_out.txt
#SBATCH --error=%x_%j_err.txt
#SBATCH --cluster=gpu
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --mem=20G
#SBATCH --time=12:00:00
#SBATCH --mail-user=jow243@pitt.edu    
#SBATCH --mail-type=END,FAIL

# SBATCH --array=0-1
# SBATCH --output=%x_%A_%a_out.txt
# SBATCH --error=%x_%A_%a_err.txt

# set qubit counts for SLURM_ARRAY_TASK_ID
# QUBITS=(9 11 13 15)
# QUBITS=(9 11)  # for testing and checking compile times: 0-1

CURRENT_QUBIT=13  # ${QUBITS[$SLURM_ARRAY_TASK_ID]}

echo "JOB START"
echo "$(date)"

echo "WORKING DIRECTORY"
echo "$(pwd)"

module load gcc/8.2.0
module load python/ondemand-jupyter-python3.11
echo "Modules loaded."

source activate /ihome/pgivi/jow243/.conda/envs/mlenv-lightning
echo "Python env loaded."
echo "$(which python)"

nvidia-smi

echo "Calling training script..."

for ((i=0; i<6; i++)); do
    echo "Iteration $i"
    python -u train_burgers.py -q ${CURRENT_QUBIT} -l 4 -s $RANDOM
    python -u train_burgers.py -q ${CURRENT_QUBIT} -l 6 -s $RANDOM
    python -u train_burgers.py -q ${CURRENT_QUBIT} -l 8 -s $RANDOM
done

python surface_plot.py BURGERS

echo "JOB END"
echo "$(date)"

crc-job-stats
