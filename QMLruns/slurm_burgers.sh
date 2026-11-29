#!/bin/bash
#SBATCH --job-name=train_burgers
#SBATCH --output=%x_%a_out.txt
#SBATCH --error=%x_%a_err.txt
#SBATCH --cluster=gpu
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --mem=20G
#SBATCH --time=22:00:00
#SBATCH --array=0-8%2
#SBATCH --mail-user=jow243@pitt.edu    
#SBATCH --mail-type=END,FAIL

nvidia-smi

QUBITS=(9 11 13)
LAYERS=(4 6 8)

QUBIT_IDX=$((SLURM_ARRAY_TASK_ID / ${#LAYERS[@]}))
LAYER_IDX=$((SLURM_ARRAY_TASK_ID % ${#LAYERS[@]}))
CURRENT_QUBIT=${QUBITS[$QUBIT_IDX]}
CURRENT_LAYER=${LAYERS[$LAYER_IDX]}

echo "Qubit index is $QUBIT_IDX"
echo "Layer index is $LAYER_IDX"
echo "Current qubit is $CURRENT_QUBIT"
echo "Current layer is $CURRENT_LAYER"

module load gcc/8.2.0
module load python/ondemand-jupyter-python3.11

source activate /ihome/pgivi/jow243/.conda/envs/mlenv-lightning
echo "Path to Python env: $(which python)"

mapfile -t SEEDS < seeds.txt

for i in "${!SEEDS[@]}"; do
    seed="${SEEDS[$i]}"
    echo "Iteration $i, seed $seed"
    python -u train_burgers.py -q ${CURRENT_QUBIT} -l ${CURRENT_LAYER} -s ${seed}
done

crc-job-stats
