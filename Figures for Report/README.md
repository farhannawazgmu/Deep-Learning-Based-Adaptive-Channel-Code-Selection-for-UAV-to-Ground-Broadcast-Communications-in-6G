# Figures for Report

This folder holds the script that draws all the figures used in the paper. 

## What is here

* `make_figures.py` the script that draws the figures.
* The PNG files appear here after you run the script.

## How to run it

Open a terminal in this folder and run the command below.

```
python make_figures.py
```

You need `numpy`, `pandas`, and `matplotlib`. These are the same libraries used to run the notebook, so you already have them.

## What it makes

The script writes seven PNG files into this folder.

* `fig_partA.png` the coverage objective bars.
* `fig_horizon.png` the horizon study.
* `fig_partB.png` the throughput and fairness bars.
* `fig_speed.png` the speed sweep.
* `fig_transition.png` the transition study.
* `fig_arch.png` the two model drawings.
* `fig_channel.png` one example flight.

## Where it reads the numbers from

The script finds the `Dataset` and `Codes` folders on its own, because this folder sits one level under the main submission folder. You do not edit any paths. The five result figures are drawn straight from the result tables in `Dataset/results`, so they come out the same every time. The example flight uses a fixed seed, so it is the same every time too.

## Notes

The figures are drawn by this code from your own result files, so they match the tables in the paper. 