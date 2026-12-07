import numpy as np, pandas as pd
from data import features, F
from models import build_mlp, build_cnn, build_lstm
from evaluate import train, to_cfg, coverage_at, code_index
from codes import coverage_all, rate_order, label_throughput, label_fair

W = 10; H = 5


def _label_flights(snr_list, K_list, berint, cfg, which):
    # label every flight with the throughput goal or the fairness goal
    order = rate_order(cfg); traj = []
    for snr, Kdb in zip(snr_list, K_list):
        T = snr.shape[0]
        X = np.array([features(snr[t], Kdb[t]) for t in range(T)], np.float32)
        if which == "throughput":
            y = np.array([label_throughput(snr[t], Kdb[t], berint, cfg) for t in range(T)], np.int64)
        else:
            y = np.array([label_fair(snr[t], Kdb[t], berint, cfg, order) for t in range(T)], np.int64)
        traj.append((X, y, snr, Kdb))
    return traj


def _views(traj, ids, is_test):
    Xs, Xw, yv, snrs, Ks = [], [], [], [], []
    for ti in ids:
        X, y, snr, Kdb = traj[ti]
        for t in range(W - 1, len(y) - H):
            Xs.append(X[t]); Xw.append(X[t - W + 1:t + 1]); yv.append(y[t + H])
            if is_test: snrs.append(snr[t + H]); Ks.append(Kdb[t + H])
    return np.array(Xs), np.array(Xw), np.array(yv), snrs, Ks


def run_goal(snr_list, K_list, berint, cfg, R_vals, N_vals, L_vals, which, seed=0):
    # train and test the four methods for one Part B goal
    key = code_index(cfg)
    Rix = {v: i for i, v in enumerate(R_vals)}; Nix = {v: i for i, v in enumerate(N_vals)}; Lix = {v: i for i, v in enumerate(L_vals)}
    def yheads(yv):
        c = cfg.iloc[yv]; return {"R": c.R.map(Rix).values, "N": c.N.map(Nix).values, "L": c.L.map(Lix).values}
    traj = _label_flights(snr_list, K_list, berint, cfg, which)
    ids = np.arange(len(traj)); np.random.default_rng(seed).shuffle(ids)
    te = set(ids[:int(0.2 * len(traj))].tolist()); tr = [i for i in range(len(traj)) if i not in te]
    Xs_tr, Xw_tr, y_tr, _, _ = _views(traj, tr, False)
    Xs_te, Xw_te, y_te, snrs, Ks = _views(traj, sorted(te), True)
    mu = Xs_tr.mean(0); sd = Xs_tr.std(0) + 1e-8
    Xs_tr = (Xs_tr - mu) / sd; Xs_te = (Xs_te - mu) / sd
    Xw_tr = (Xw_tr - mu[None, None, :]) / sd[None, None, :]; Xw_te = (Xw_te - mu[None, None, :]) / sd[None, None, :]
    nR, nN, nL = len(R_vals), len(N_vals), len(L_vals)
    mlp = train(build_mlp(F, nR, nN, nL), Xs_tr, yheads(y_tr))
    cnn = train(build_cnn(W, F, nR, nN, nL), Xw_tr, yheads(y_tr))
    lstm = train(build_lstm(W, F, nR, nN, nL), Xw_tr, yheads(y_tr))
    rng = np.random.default_rng(1); fixed_i = key[(0.5, 256, 8)]; cfg_R = cfg.R.values; cfg_E = cfg.energy.values
    picks = {"Random": rng.integers(0, len(cfg_R), size=len(Xs_te)),
             "Fixed": np.full(len(Xs_te), fixed_i),
             "Reactive (MLP)": to_cfg(mlp.predict(Xs_te, batch_size=2048, verbose=0), key, R_vals, N_vals, L_vals),
             "Predictive (CNN)": to_cfg(cnn.predict(Xw_te, batch_size=2048, verbose=0), key, R_vals, N_vals, L_vals),
             "Predictive (LSTM)": to_cfg(lstm.predict(Xw_te, batch_size=2048, verbose=0), key, R_vals, N_vals, L_vals)}
    rows = []
    for nm, c in picks.items():
        cov = coverage_at(c, snrs, Ks, berint)
        if which == "throughput":
            thr = cfg_R[c] * cov
            rows.append(dict(method=nm, throughput=thr.mean(), rate=cfg_R[c].mean(),
                             coverage=cov.mean() * 100, energy=cfg_E[c].mean()))
        else:
            allserved = (cov >= 0.999); maxmin = cfg_R[c] * allserved
            rows.append(dict(method=nm, maxmin_rate=maxmin.mean(), all_served=allserved.mean() * 100,
                             coverage=cov.mean() * 100, rate=cfg_R[c].mean(), energy=cfg_E[c].mean()))
    return pd.DataFrame(rows)
