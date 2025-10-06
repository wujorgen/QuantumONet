#!/bin/bash
#SBATCH --job-name=QNNNETBURGER11
#SBATCH --output=QNNNETBURGER11_OUT.txt
#SBATCH --error=QNNNETBURGER11_ERR.txt
#SBATCH --cluster=smp
#SBATCH --partition=smp
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=30G
#SBATCH --time=05:00:00
#SBATCH --mail-user=jow243@pitt.edu    
#SBATCH --mail-type=END,FAIL

echo "JOB START"
echo "$(date)"

echo "WORKING DIRECTORY"
echo "$(pwd)"

module load gcc/8.2.0
module load python/ondemand-jupyter-python3.11
echo "Modules loaded."

# source activate /ihome/pgivi/jow243/.conda/envs/qml_env
source activate /ihome/pgivi/jow243/.conda/envs/mlenv
echo "Python env loaded."
echo "$(which python)"

# cd /ihome/pgivi/jow243/code/qml4pde/QMLmodels

echo "Calling training script..."
python -u train_qnnnet_burgers.py 11

echo "JOB END"
echo "$(date)"

crc-job-stats
