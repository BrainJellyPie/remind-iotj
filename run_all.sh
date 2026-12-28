#!/bin/sh
# All computations of the article in the order of their dependencies.  Most steps skip results that already exist.
set -e
cd "$(dirname "$0")"/code
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
NET="air meter road city snow soil home plant"

# 1. data
python download.py
python prep.py bj elec traffic snow soil home plant city final

# 2. memory models and main comparison (three random subsets of sensors)
for s in 0 1 2; do python train_memory.py $s $NET; python run_main.py $s $NET; done

# 3. tests in the three subsets
for s in 0 1 2; do
  for k in ablation curve loss fault; do python run_extra.py $k $s $NET; done
  for k in plan cov fine dqn ownpolls; do python run_more.py $k $s $NET; done
  python run_conditions.py path $s $NET
  python run_initial.py $s $NET
  python run_later.py $s air meter road city snow soil plant
done

# 4. tests in the first subset
for k in tolerance twin; do python run_extra.py $k 0 $NET; done
for k in sens history; do python run_more.py $k 0 $NET; done
for k in start drift calib dqnlong; do python run_conditions.py $k 0 $NET; done
for k in deploy weights anchor; do python run_operation.py $k 0 $NET; done
python run_trace.py 0 air meter soil road
python run_curves.py
python run_calib_tenth.py $NET

# 5. networks with known parameters
python theory.py
python synthetic.py

# 6. choice of constants in the validation period (Supplementary Section S4)
python choose_added_variance.py $NET
python choose_poll_training.py city air

# 7. figures and tables
cd ../figures
python build_data.py
python make_fig1.py
python make_figures.py
python make_tables.py
