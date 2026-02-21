#!/bin/bash

echo "Anti-Derivative..."
python train_deeponet_ad.py 1 > ad8d1.txt
python train_deeponet_ad.py 2 > ad8d2.txt
python train_deeponet_ad.py 3 > ad8d3.txt
python train_deeponet_ad.py 4 > ad8d4.txt
python train_deeponet_ad.py 5 > ad8d5.txt
python train_deeponet_ad.py 6 > ad8d6.txt

echo "Heat Eqn..."
python train_deeponet_heat.py 1 > heat11d1.txt
python train_deeponet_heat.py 2 > heat11d2.txt
python train_deeponet_heat.py 3 > heat11d3.txt
python train_deeponet_heat.py 4 > heat11d4.txt
python train_deeponet_heat.py 5 > heat11d5.txt
python train_deeponet_heat.py 6 > heat11d6.txt
python train_deeponet_heat.py 7 > heat11d7.txt

echo "Diffusion Reaction..."
python train_deeponet_dr.py 1 > dr11d1.txt
python train_deeponet_dr.py 2 > dr11d2.txt
python train_deeponet_dr.py 3 > dr11d3.txt
python train_deeponet_dr.py 4 > dr11d4.txt
python train_deeponet_dr.py 5 > dr11d5.txt
python train_deeponet_dr.py 6 > dr11d6.txt
python train_deeponet_dr.py 7 > dr11d7.txt

echo "Burgers Eqn..."
python train_deeponet_burgers.py 9 3 > burgers9d3.txt
python train_deeponet_burgers.py 9 4 > burgers9d4.txt
python train_deeponet_burgers.py 9 5 > burgers9d5.txt
python train_deeponet_burgers.py 11 3 > burgers11d3.txt
python train_deeponet_burgers.py 11 5 > burgers11d5.txt
python train_deeponet_burgers.py 11 6 > burgers11d6.txt
python train_deeponet_burgers.py 13 3 > burgers13d3.txt
python train_deeponet_burgers.py 13 6 > burgers13d6.txt
python train_deeponet_burgers.py 13 7 > burgers13d7.txt
python train_deeponet_burgers.py 15 3 > burgers15d3.txt
python train_deeponet_burgers.py 15 7 > burgers15d7.txt
python train_deeponet_burgers.py 15 8 > burgers15d8.txt

echo "plotting..."
python plot_err_vs_repeats.py
