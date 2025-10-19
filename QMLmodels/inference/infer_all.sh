#!/bin/bash

echo "INFER AD"

python infer_ad.py 8 2
python infer_ad.py 8 3
python infer_ad.py 8 4
python infer_ad.py 8 5
python infer_ad.py 8 6

echo "INFER HEAT"

python infer_heat.py 11 2
python infer_heat.py 11 3
python infer_heat.py 11 4
python infer_heat.py 11 5
python infer_heat.py 11 6
python infer_heat.py 11 7

echo "INFER DIFFUSION REACTION"

python infer_dr.py 11 2
python infer_dr.py 11 3
python infer_dr.py 11 4
python infer_dr.py 11 5
python infer_dr.py 11 6
python infer_dr.py 11 7

echo "INFER BURGER"
python infer_burger.py 9
python infer_burger.py 11
python infer_burger.py 13
python infer_burger.py 15
