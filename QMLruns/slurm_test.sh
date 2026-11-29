#!/bin/bash
#SBATCH --job-name=test
#SBATCH --output=%x_%a_out.txt
#SBATCH --error=%x_%a_err.txt
#SBATCH --cluster=smp
#SBATCH --partition=smp
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=0:10:00
#SBATCH --array=0-8

QUBITS=(1 2 3)
LAYERS=(1 2 3)

QUBIT_IDX=$((SLURM_ARRAY_TASK_ID / ${#LAYERS[@]}))
LAYER_IDX=$((SLURM_ARRAY_TASK_ID % ${#LAYERS[@]}))

echo "Qubit index is $QUBIT_IDX"
echo "Layer index is $LAYER_IDX"

CURRENT_QUBIT=${QUBITS[$QUBIT_IDX]}
CURRENT_LAYER=${LAYERS[$LAYER_IDX]}

echo "Current qubit is $CURRENT_QUBIT"
echo "Current layer is $CURRENT_LAYER"

mapfile -t SEEDS < seeds.txt

for i in "${!SEEDS[@]}"; do
    seed="${SEEDS[$i]}"

    echo "Iteration $i, seed $seed"

done
