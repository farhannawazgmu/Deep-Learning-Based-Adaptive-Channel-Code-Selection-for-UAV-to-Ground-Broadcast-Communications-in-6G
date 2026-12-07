# Deep Learning-Based Adaptive Channel Code Selection for UAV-to-Ground Broadcast Communications in 6G

Farhan Nawaz and Manju Nagesh. George Mason University.

A drone flies over a cluster of ground sensors and broadcasts one common message to all of them. In each short time slot, it must pick one channel code setting for the whole cluster. 
We use deep learning models to pick this setting, and we show that a model that looks ahead beats a model that only reacts.

## What is in this folder:

**Codes**
* `main.ipynb` the main notebook. Run this. It calls the helper files for each task.
* `channel.py`, `codes.py`, `data.py`, `models.py`, `evaluate.py`, `partb.py`, `studies.py` the helper files.
* `README.md` how to run the code.

**Dataset**
* `ber_table.csv` the bit error rate of every code over a grid of channel points, built once with Sionna.
* `cluster_traces.npz` the fly over channel of all 120 flights.
* `broadcast_dataset.npz` the features and the labels, ready for training.
* `config_table.csv` the 60 code settings and their decoding energy.
* `results` the result tables for the coverage objective, the horizon sweep, the throughput and fairness objectives, the speed sweep, and the transition study.
* `models` the trained models for the coverage objective.

**Figures for Report**
* `make_figures.py` draws every figure in the paper as a 500 dpi PNG, straight from the result tables in the `Dataset` folder. Run it with `python make_figures.py` to regenerate the figures on your own machine.
* `README.md` how to run the script.

## The dataset and the BER table

The channel and the training data are made by our own simulator, so you can regenerate them by running the notebook. The one file you do not need to rebuild is `ber_table.csv`. This table holds the bit error rate of all 60 code settings over a grid of channel points. We built it once with the Sionna library, and because each setting is simulated one by one down to low error rates, it took about two to three days of continuous computation. We include the finished table in the `Dataset` folder, so you do not need to run that step. The notebook simply reads it, which is why a full run takes about an hour and not days.


## Main result

Across three objectives, coverage, throughput, and fairness, the order is always the same. Random is the floor, Fixed is a little better, the Reactive model adapts but is stale by the time its choice is used, and the Predictive models win. The gain from looking ahead grows when the choice is used after a longer delay, when the drone flies faster, and in the moments when the best setting is changing.
