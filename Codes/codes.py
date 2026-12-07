import numpy as np, pandas as pd
from scipy.interpolate import RegularGridInterpolator

TARGET = 1e-4     # a sensor decodes if its BER is below this
FLOOR  = 1e-7     # smallest BER we keep in the table


def load_ber(path="ber_table.csv"):
    # read the BER table and build a fast look-up over (SNR, K)
    ber = pd.read_csv(path)
    cfg = ber[["R", "N", "L", "k", "energy"]].drop_duplicates().reset_index(drop=True)
    sg = np.array(sorted(ber.snr_dB.unique())); Kg = np.array(sorted(ber.K_dB.unique()))
    cube = np.full((len(sg), len(Kg), len(cfg)), np.log10(FLOOR))
    k2i = {(r, n, l): i for i, (r, n, l) in enumerate(zip(cfg.R, cfg.N, cfg.L))}
    for _, row in ber.iterrows():
        i = np.where(sg == row.snr_dB)[0][0]; j = np.where(Kg == row.K_dB)[0][0]
        cube[i, j, k2i[(row.R, row.N, row.L)]] = np.log10(max(row.ber, FLOOR))
    berint = RegularGridInterpolator((sg, Kg), cube, bounds_error=False, fill_value=None)
    return ber, cfg, berint


def coverage_all(snr_row, K_row, berint):
    # coverage of every code in one slot (share of sensors with BER below target)
    return (10**berint(np.column_stack([snr_row, K_row])) <= TARGET).mean(0)


def rate_order(cfg):
    # codes sorted by highest rate first, then lowest energy
    return cfg.sort_values(["R", "energy"], ascending=[False, True]).index.values


def label_coverage(snr_row, K_row, berint, cfg, order, Xcov=0.90):
    # Part A: highest rate that still reaches at least 90% of sensors
    cov = coverage_all(snr_row, K_row, berint)
    feas = np.where(cov >= Xcov)[0]
    if len(feas):
        for ci in order:
            if ci in feas:
                return ci
    return int(np.argmax(cov))   # deep fade: pick the best we can


def label_throughput(snr_row, K_row, berint, cfg):
    # Part B goal 1: largest delivered throughput R times coverage
    cov = coverage_all(snr_row, K_row, berint)
    T = cfg.R.values * cov
    best = np.where(T >= T.max() - 1e-9)[0]
    return int(best[np.argmin(cfg.energy.values[best])])


def label_fair(snr_row, K_row, berint, cfg, order):
    # Part B goal 2: highest rate that still reaches every sensor
    cov = coverage_all(snr_row, K_row, berint)
    full = np.where(cov >= 0.999)[0]
    if len(full):
        for ci in order:
            if ci in full:
                return ci
    return int(np.argmax(cov))
