# Code: Deep Learning-Based Adaptive Channel Code Selection for UAV-to-Ground Broadcast Communications in 6G

Farhan Nawaz and Manju Nagesh.

A drone flies over a cluster of ground sensors and broadcasts one common message. In each time slot, it must pick one channel code setting for the whole cluster. This code builds the channel, builds the dataset, trains the models, and runs all the experiments.

## How to run

Open `main.ipynb` and run the cells in order. The notebook reads the channel table from the `Dataset` folder and calls the helper files for each task. Anything it regenerates is saved into a new `outputs` folder, so the delivered dataset stays as it is.

## Files

* `main.ipynb` the main notebook. Run this. It calls the files below.
* `channel.py` builds the fly over radio channel (SNR and K for every slot and sensor).
* `codes.py` reads the BER table and gives the best code label for each goal.
* `data.py` turns the channel into the 7 features and the two data views.
* `models.py` builds the three models (MLP, CNN, LSTM) with three softmax heads.
* `evaluate.py` trains a model and scores it on the real channel at the future slot.
* `partb.py` runs the throughput goal and the fairness goal.
* `studies.py` runs the horizon sweep, the speed sweep, and the transition study.

## What you need

Python 3 with numpy, pandas, scipy, matplotlib, and tensorflow. Install with:

```
pip install numpy pandas scipy matplotlib tensorflow
```

No GPU is needed. The models are small (under 4,300 weights).

## The four methods

* Random. Pick any code each slot. The floor.
* Fixed. Use one safe code every slot.
* Reactive (MLP). Reads the current slot only. Adapts, but has no memory.
* Predictive (CNN and LSTM). Reads a window of the last 10 slots and picks the code for the future slot.

The look ahead delay H means the code chosen at slot t is used at slot t+H. This is why looking ahead helps.
