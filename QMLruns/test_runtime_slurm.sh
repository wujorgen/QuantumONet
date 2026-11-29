#!/bin/bash
#SBATCH --job-name=runtime_test
#SBATCH --output=%x_out.txt
#SBATCH --error=%x_err.txt
#SBATCH --cluster=smp
#SBATCH --partition=smp
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=30G
#SBATCH --time=01:00:00
# SBATCH --mail-user=jow243@pitt.edu    
# SBATCH --mail-type=END,FAIL

# run the following to view gpu resources per partition on the gpu cluster
# notice that the gres are not identified as a specific gpu model, but just gpu
# each partition only contains one type of gpu model
# sinfo -M gpu -o "%P %G %D"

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

echo "Calling training script..."

export XLA_FLAGS="--xla_force_host_platform_device_count=4"  # required for explicit sharding
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4

for ((i=0; i<1; i++)); do
    echo "Iteration $i"
    # 
    # fantastic news
    # this script still works
    # if you use mlenv, it's cpu
    # if you activate mlenv-lightning, it automagically dumps all jax parameters onto the 
    # for 15 qubits and 4 layers it cuts the per epoch time from around 4 seconds to around 0.25 seconds
    # a deeper circuit may get OOM'd, but we may be able to snag one of the crc's larger capacity gpus
    # /usr/bin/time python -u train_ad.py -q 8 -l 4 -s 8675309 -e 100
    #
    # /usr/bin/time python -u working_train_ad.py -q 15 -l 4 -s 8675309 -e 10  # i forget what this is
    /usr/bin/time python -u sharded_train_ad.py -q 15 -l 4 -s 8675309 -e 10  # don't use sharding, the overhead seem to be too slow
    # /usr/bin/time python -u train_ad_altered_loss.py -q 15 -l 4 -s 8675309 -e 10  # no
    # /usr/bin/time python test_parallel.py
done

# python plot_ad.py

echo "JOB END"
echo "$(date)"

crc-job-stats
