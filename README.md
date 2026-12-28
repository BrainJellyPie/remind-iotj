# REMIND

Code for the article "Polling Sensors by Spaced Repetition for Digital Twins That Forecast Their Own Forgetting" by Minhyeok Lee, School of Electrical and Electronics Engineering, Chung-Ang University, Seoul, Republic of Korea.

REMIND is a polling policy for a digital twin of a sensor network. In each hour it forecasts, for each sensor, the chance of an error of the twin with and without a new reading, and it polls the sensors whose readings are estimated to prevent the most errors in the whole network.

## Contents

| Path | Content |
|---|---|
| `code/env.py`, `code/simcore.c` | digital twin (Kalman filter), difficulties, added variance, replay of the readings |
| `code/policies.py` | REMIND (`Memory`), its memory model, and the 18 compared policies |
| `code/download.py`, `code/prep.py` | download of the archives and conversion to hourly matrices |
| `code/train_memory.py`, `code/run_*.py` | training and all experiments with the eight networks |
| `code/theory.py`, `code/theory.c`, `code/synthetic.py` | networks with known parameters |
| `code/choose_*.py` | choices made in the validation period (Supplementary Section S4) |
| `figures/` | collection of the results, Figs. 1 to 6, and all tables |
| `run_all.sh` | all commands in the right order |

## Environment

Linux, Python 3.13, and gcc. The figures use the font Inter if it is installed and DejaVu Sans otherwise.

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
sh code/build.sh          # compiles code/simcore.so and code/theory.so
```

## Input data

The archives are public and are not part of this repository. `python code/download.py` stores them in `data/raw` (about 5 GB). The archives can also be placed there by hand under the names in the table.

| Network (name in the code) | File in `data/raw` | Source |
|---|---|---|
| Air (`air`) | `bj.zip` | https://doi.org/10.24432/C5RK5G |
| Meters (`meter`) | `elec.zip` | https://doi.org/10.24432/C58C86 |
| Traffic (`road`) | `traffic_hourly.zip` | https://doi.org/10.5281/zenodo.4656132 |
| Climate (`city`) | `nsunet.zip` | https://doi.org/10.5281/zenodo.8114905 |
| Snow (`snow`) | `arho.zip` | https://doi.org/10.6071/M39Q2V (downloaded from https://zenodo.org/records/4965459) |
| Soil (`soil`) | `gcef_*_SoilMoisture_10min.csv` | https://doi.org/10.5281/zenodo.24777775 |
| Homes (`home`) | `smarthome.zip` | https://doi.org/10.5281/zenodo.14243471 |
| Buildings (`plant`) | `bdg2.zip` | https://doi.org/10.5281/zenodo.3887306 |

At their sources, the archives carry the license CC BY 4.0, except for Snow (CC0) and Soil (CC BY-SA 4.0). Please cite the original publications when using them.

Pretrained models are not needed, because all networks are trained by the code.

## Protocol

The code applies the conditions of the article without further settings.

| Condition | Value | Place |
|---|---|---|
| Filters of the sensors and handling of gaps | Supplementary Section S5 | `prep.py` |
| Random subset of sensors | 100 sensors, or 90% of the sensors if a network has fewer than 100; fixed generator for each subset | `Net` in `env.py` |
| Training history | first 60% of the hours; the twin and the tolerances use only these hours | `Net` in `env.py` |
| Validation period | last 15% of the training history, of which up to 1 000 hours are used for tuning | `nv` in `env.py`, `pick` in `run_main.py` |
| Test period | starts one day after the training history; up to 4 000 hours in `run_main.py`, `run_initial.py`, `run_more.py cov` and `fine`, and `run_operation.py deploy` and `anchor`; up to 3 000 hours in the other tests | `span` in `run_extra.py` |
| Later hours | up to 4 000 hours after the test period, seven networks | `run_later.py` |
| Polling rates | 5%, 10%, and 20% of the sensors per hour, 2 to 40% for Fig. 2 | `run_*.py` |
| Scoring | only valid readings are scored; sensors that replied count as correct; tolerance = mean absolute change between the same hours of consecutive days | `Env.step` and `run` in `env.py` |
| Averages | means of the three subsets for each network and polling rate, then relative changes, then the average; single cases are averaged in the comparison with the best of the 18 policies and in Fig. 5(a) and (b) | `figures/build_data.py`, `figures/make_tables.py` |
| Constants of REMIND | horizon 72 h, step size 0.1, decay rate 0.02, threshold 0.7, slope 3, price step 0.05, reading noise 0.001 | `env.py`, `Memory` in `policies.py` |

## Commands

`sh run_all.sh` executes everything in the order of the dependencies. Most steps skip results that already exist, so the script can be continued after a stop. The main steps are as follows and are started in the folder `code`. Setting the number of threads to one keeps the results independent of the number of processor cores.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd code
python download.py
python prep.py bj elec traffic snow soil home plant city final
python train_memory.py 0 air          # <subset> <network ...>
python run_main.py 0 air              # main comparison
python run_extra.py ablation 0 air    # <test> <subset> <network ...>
```

The random subsets of sensors are 0, 1, and 2. Most tests need the memory model of `train_memory.py` and the tuned parameters from `run_main.py` for the same network and subset, and `run_later.py` also needs the networks of `run_more.py dqn`. The tests of each script are listed at its top.

| Script and test | Result in the article |
|---|---|
| `run_main.py` | Table II, Fig. 3, Tables S10 to S12 and S17 to S20 |
| `run_extra.py curve`, `run_more.py dqn` | Fig. 2 |
| `run_trace.py`, `run_curves.py`, `run_conditions.py calib` | Fig. 4 |
| `run_extra.py ablation`, `run_more.py plan`, `run_conditions.py path` | Fig. 5(a) and (b), Table S13 |
| `theory.py`, `synthetic.py` | Fig. 5(c), Table S8 |
| `run_conditions.py start`, `run_operation.py deploy`, `run_more.py history` | Fig. 6(a), Tables S6 and S15, Section S7 |
| `run_more.py ownpolls` | Fig. 6(b), Table S16 |
| `run_extra.py loss`, `run_extra.py fault`, `run_conditions.py drift` | Fig. 6(c) and (d), Table S7 |
| `run_more.py sens`, `run_more.py cov`, `run_extra.py tolerance`, `run_extra.py twin` | Tables S2, S5, and S9 |
| `run_more.py fine`, `run_initial.py`, `run_later.py`, `run_calib_tenth.py` | polls saved, start of the replay (Section S5), Table S14, Section S8 |
| `run_operation.py weights`, `run_operation.py anchor`, `run_conditions.py dqnlong` | Sections S6 and S8 |

After the experiments, the figures and tables are produced in the folder `figures`:

```sh
cd ../figures
python build_data.py
python make_fig1.py
python make_figures.py
python make_tables.py
```

## Results

All folders are created next to `code`. The environment variable `REMIND_ROOT` selects another place for them.

| Path | Content |
|---|---|
| `data/processed/<network>.npz` | hourly readings, mask of valid readings, hour of the day |
| `models/` | trained networks |
| `results/main/`, `results/extra/`, `results/trace/` | results of the experiments |
| `results/theory.json`, `results/synthetic.json` | networks with known parameters |
| `results/figures/` | Figs. 1 to 6 as PDF files |
| `results/tables.tex`, `results/numbers.json` | tables, and numbers quoted in the text |

In the result files, some policies have short names: `KF variance` is Largest variance, `VoI trace` is Trace greedy, `AoII greedy` is One-step greedy, `Plan only` is REMIND without memory model, and `equal trust` is REMIND without added variance. The field `miss` is the error rate as a fraction.

The C code is compiled for the processor of the machine (`-march=native`), so rounding differs between machines. Most results agree to many digits, whereas results with newly trained networks or with broken sensors can differ by some tenths of a percentage point in a single network.

## Sources of the compared policies

The policies are implemented from their published descriptions, and the repository does not contain third-party code.

| Policy | Source |
|---|---|
| Whittle AoI | Tripathi and Modiano, Allerton Conf., 2019 |
| MGF | Shisher et al., IEEE Trans. Netw., 2026 |
| WAoII | Jonah et al., arXiv:2605.08674, 2026 |
| Trace greedy | Chiariotti et al., IEEE Netw. Lett., 2022; Bui et al., IEEE Commun. Lett., 2023 |
| D-optimal | Krause et al., J. Mach. Learn. Res., 2008 |
| AIMD | Siris et al., J. Reliable Intell. Environ., 2019 |
| Leitner, SM-2 | Reddy et al., KDD, 2016; Wozniak, Univ. Technol. Poznan, 1990 |
| WIQL-UCB | Jonah et al., arXiv:2601.01179, 2026 |
| DQN | Mnih et al., Nature, 2015 |
| GRU, Transformer | Cho et al., EMNLP, 2014; Vaswani et al., NeurIPS, 2017 |

Random, Round robin, Largest variance, One-step greedy, and the forecasting rule of MLP, GRU, LSTM, and Transformer are simple rules of this study.
