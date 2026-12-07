import numpy as np
import tensorflow as tf
from channel import make_cluster, cluster_channel
from data import features, PCTL, F
from models import build_mlp, build_lstm, LOSS
from evaluate import train, to_cfg, coverage_at, meet90, code_index
from codes import coverage_all, rate_order, label_coverage

W = 10


def horizon_sweep(snr_list, K_list, berint, cfg, R_vals, N_vals, L_vals,
                  Hs=(1, 3, 5, 10, 15), epochs=35, seed=0):
    # for each delay H, retrain the reactive MLP and the predictive LSTM and compare
    key = code_index(cfg); order = rate_order(cfg)
    # features and coverage labels once per flight
    traj = []
    for snr, Kdb in zip(snr_list, K_list):
        T = snr.shape[0]
        X = np.array([features(snr[t], Kdb[t]) for t in range(T)], np.float32)
        y = np.array([label_coverage(snr[t], Kdb[t], berint, cfg, order) for t in range(T)], np.int64)
        traj.append((X, y, snr, Kdb))
    ids = np.arange(len(traj)); np.random.default_rng(seed).shuffle(ids)
    te = set(ids[:int(0.2 * len(traj))].tolist())

    def yheads(yv):
        c = cfg.iloc[yv]
        Rix = {v: i for i, v in enumerate(R_vals)}; Nix = {v: i for i, v in enumerate(N_vals)}; Lix = {v: i for i, v in enumerate(L_vals)}
        return {"R": c.R.map(Rix).values, "N": c.N.map(Nix).values, "L": c.L.map(Lix).values}

    rows = []
    for H in Hs:
        Xs, Xw, yv = [], [], []
        for ti, (X, y, snr, Kdb) in enumerate(traj):
            if ti in te: continue
            for t in range(W - 1, len(y) - H):
                Xs.append(X[t]); Xw.append(X[t - W + 1:t + 1]); yv.append(y[t + H])
        Xs = np.array(Xs); Xw = np.array(Xw); yv = np.array(yv)
        mu = Xs.mean(0); sd = Xs.std(0) + 1e-8
        Xsn = (Xs - mu) / sd; Xwn = (Xw - mu[None, None, :]) / sd[None, None, :]
        Xst, Xwt, snrs, Ks = [], [], [], []
        for ti, (X, y, snr, Kdb) in enumerate(traj):
            if ti not in te: continue
            for t in range(W - 1, len(y) - H):
                Xst.append(X[t]); Xwt.append(X[t - W + 1:t + 1]); snrs.append(snr[t + H]); Ks.append(Kdb[t + H])
        Xst = (np.array(Xst) - mu) / sd; Xwt = (np.array(Xwt) - mu[None, None, :]) / sd[None, None, :]
        mr = train(build_mlp(F, len(R_vals), len(N_vals), len(L_vals)), Xsn, yheads(yv), epochs=epochs, patience=5)
        ml = train(build_lstm(W, F, len(R_vals), len(N_vals), len(L_vals)), Xwn, yheads(yv), epochs=epochs, patience=5)
        r = meet90(coverage_at(to_cfg(mr.predict(Xst, batch_size=2048, verbose=0), key, R_vals, N_vals, L_vals), snrs, Ks, berint))
        l = meet90(coverage_at(to_cfg(ml.predict(Xwt, batch_size=2048, verbose=0), key, R_vals, N_vals, L_vals), snrs, Ks, berint))
        rows.append(dict(H=H, reactive=r, predictive=l, gain=l - r))
        print(f"  H={H:2d}: reactive {r:.1f}  predictive {l:.1f}  gain +{l-r:.1f}")
    return rows


def _prep(trajs, berint, cfg, order):
    seqs = []
    for snr, Kdb in trajs:
        T = snr.shape[0]
        X = np.array([features(snr[t], Kdb[t]) for t in range(T)], np.float32)
        y = np.array([label_coverage(snr[t], Kdb[t], berint, cfg, order) for t in range(T)], np.int64)
        seqs.append((X, y, snr, Kdb))
    return seqs


def _run_split(seqs, berint, cfg, R_vals, N_vals, L_vals, H=5, seed=0, epochs=30):
    key = code_index(cfg)
    Rix = {v: i for i, v in enumerate(R_vals)}; Nix = {v: i for i, v in enumerate(N_vals)}; Lix = {v: i for i, v in enumerate(L_vals)}
    def yheads(yv):
        c = cfg.iloc[yv]; return {"R": c.R.map(Rix).values, "N": c.N.map(Nix).values, "L": c.L.map(Lix).values}
    idx = np.arange(len(seqs)); np.random.default_rng(seed).shuffle(idx)
    te = set(idx[:max(1, int(0.2 * len(seqs)))].tolist())
    Xs, Xw, yv, Xst, Xwt, snA, KsA, chg = [], [], [], [], [], [], [], []
    for ti, (X, y, snr, Kdb) in enumerate(seqs):
        for t in range(W - 1, len(y) - H):
            if ti in te:
                Xst.append(X[t]); Xwt.append(X[t - W + 1:t + 1]); snA.append(snr[t + H]); KsA.append(Kdb[t + H])
                chg.append(int(cfg.R.values[y[t]] != cfg.R.values[y[t + H]]))
            else:
                Xs.append(X[t]); Xw.append(X[t - W + 1:t + 1]); yv.append(y[t + H])
    Xs = np.array(Xs); Xw = np.array(Xw); yv = np.array(yv); mu = Xs.mean(0); sd = Xs.std(0) + 1e-8
    Xsn = (Xs - mu) / sd; Xwn = (Xw - mu[None, None, :]) / sd[None, None, :]
    Xst = (np.array(Xst) - mu) / sd; Xwt = (np.array(Xwt) - mu[None, None, :]) / sd[None, None, :]
    mr = train(build_mlp(F, len(R_vals), len(N_vals), len(L_vals)), Xsn, yheads(yv), epochs=epochs, patience=5)
    ml = train(build_lstm(W, F, len(R_vals), len(N_vals), len(L_vals)), Xwn, yheads(yv), epochs=epochs, patience=5)
    covR = coverage_at(to_cfg(mr.predict(Xst, batch_size=4096, verbose=0), key, R_vals, N_vals, L_vals), snA, KsA, berint)
    covL = coverage_at(to_cfg(ml.predict(Xwt, batch_size=4096, verbose=0), key, R_vals, N_vals, L_vals), snA, KsA, berint)
    return dict(meetR=meet90(covR), meetL=meet90(covL), covR=covR, covL=covL, chg=np.array(chg))


def speed_sweep(berint, cfg, R_vals, N_vals, L_vals, speeds=(15, 25, 35, 45, 55), n_flights=90, runs=3):
    # fly at several speeds and measure how the look-ahead gain grows
    order = rate_order(cfg); rows = []; keep35 = None
    for sp in speeds:
        rng = np.random.default_rng(100 + sp); trajs = []
        for _ in range(n_flights):
            M = int(rng.integers(12, 30)); rc = rng.uniform(80, 160); sm = float(rng.choice([8., 11., 14.]))
            snr, Kdb, _ = cluster_channel(make_cluster(M, rc, rng), float(sp), sm, rng)
            trajs.append((snr.astype(np.float32), Kdb.astype(np.float32)))
        seqs = _prep(trajs, berint, cfg, order)
        mR, mL = [], []
        for s in range(runs):
            r = _run_split(seqs, berint, cfg, R_vals, N_vals, L_vals, seed=s)
            mR.append(r["meetR"]); mL.append(r["meetL"])
            if keep35 is None: keep35 = r            # fallback for the transition study
            if sp == 35 and s == 0: keep35 = r       # prefer the 35 m/s run
        mR = np.mean(mR); mL = np.mean(mL)
        rows.append(dict(speed=sp, reactive=mR, predictive=mL, gain=mL - mR))
        print(f"  speed {sp:2d} m/s: reactive {mR:.1f}  predictive {mL:.1f}  gain +{mL-mR:.1f}")
    return rows, keep35


def transition_split(keep):
    # split the test slots into steady and transition slots and compare
    chg = keep["chg"]; covR = keep["covR"]; covL = keep["covL"]; rows = []
    for name, mask in [("Steady (best rate stays)", chg == 0), ("Transition (best rate changes)", chg == 1)]:
        gR = meet90(covR[mask]); gL = meet90(covL[mask])
        rows.append(dict(group=name, share=mask.mean() * 100, reactive=gR, predictive=gL, gain=gL - gR))
    return rows
