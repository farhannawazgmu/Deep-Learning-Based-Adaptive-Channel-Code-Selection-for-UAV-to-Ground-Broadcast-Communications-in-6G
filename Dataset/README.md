# Dataset

This folder holds the data for the project. Most of it is made by our own simulator, so you can regenerate it by running the notebook in the `Codes` folder. 
One file, `ber_table.csv`, is precomputed and should not be rebuilt by hand.

## The BER table (please read)

`ber_table.csv` holds the bit error rate of all 60 code settings over a grid of channel points. We built it once with the Sionna library. Because each setting is simulated one by one down to low error rates, this took about two to three days of continuous computation. The finished table is included here, so you do not need to run that step. The notebook simply reads it, which is why a full run of our pipeline takes about an hour and not days.

## Files

* `ber_table.csv` the bit error rate of all 60 code settings over a grid of channel points. Precomputed with Sionna, see the note above.
* `cluster_traces.npz` the fly over channel of all 120 flights. It holds the SNR and the Rician K factor for every slot and every sensor.
* `broadcast_dataset.npz` the 7 features and the best code labels, ready for training. 40,896 samples in total, split into 32,742 for training and 8,154 for testing by whole flights.
* `config_table.csv` the 60 code settings, which are the rate, the block length, and the list size, with the decoding energy of each.
* `results/` the result tables for the coverage objective, the horizon sweep, the throughput and fairness objectives, the speed sweep, and the transition study.
* `models/` the trained models for the coverage objective, which are the reactive MLP, the predictive CNN, and the predictive LSTM.

## How it is used

The notebook in the `Codes` folder reads `ber_table.csv` and the channel, builds the dataset, trains the models, and writes its own results into a new `Codes/outputs` folder. The files here are the delivered versions, so you can check your run against them. We set fixed random seeds, so a fresh run lands on the same numbers, give or take a point from machine and library differences.
