import numpy as np

PCTL = [0, 10, 25, 50, 90]   # SNR percentiles we keep
F = len(PCTL) + 2            # 7 features per slot (5 SNR + 2 K)
FEATURE_NAMES = [f"SNR_p{p}" for p in PCTL] + ["K_p0", "K_p50"]


def features(snr_row, K_row):
    # 7-number summary of the cluster channel in one slot
    return np.concatenate([np.percentile(snr_row, PCTL),
                           np.percentile(K_row, [0, 50])]).astype(np.float32)


def label_flights(trajs, label_fn):
    # turn each flight into its features and its best-code labels
    seqs = []
    for tr in trajs:
        snr, Kdb = tr["snr"], tr["Kdb"]; T = snr.shape[0]
        X = np.array([features(snr[t], Kdb[t]) for t in range(T)], np.float32)
        y = np.array([label_fn(snr[t], Kdb[t]) for t in range(T)], np.int64)
        seqs.append((X, y, snr, Kdb))
    return seqs


def split_flights(n, test_frac=0.20, seed=0):
    # split whole flights into train and test, so no flight is in both
    idx = np.arange(n); np.random.default_rng(seed).shuffle(idx)
    n_test = int(test_frac * n)
    test_ids = set(idx[:n_test].tolist())
    train_ids = [i for i in range(n) if i not in test_ids]
    return train_ids, sorted(test_ids)


def build_views(seqs, ids, W=10, H=5, keep_target=False):
    # snapshot view (current slot) and window view (last W slots), label is H slots later
    Xs, Xw, yv, snrs, Ks, tj, tt = [], [], [], [], [], [], []
    for ti in ids:
        X, y, snr, Kdb = seqs[ti]
        for t in range(W - 1, len(y) - H):
            Xs.append(X[t]); Xw.append(X[t - W + 1:t + 1]); yv.append(y[t + H])
            tj.append(ti); tt.append(t + H)
            if keep_target:
                snrs.append(snr[t + H]); Ks.append(Kdb[t + H])
    out = dict(Xs=np.array(Xs, np.float32), Xw=np.array(Xw, np.float32),
               y=np.array(yv, np.int64), tj=np.array(tj), tt=np.array(tt))
    if keep_target:
        out["snrs"] = snrs; out["Ks"] = Ks
    return out


def scale(train, test, W):
    # shift and divide features to mean 0 and spread 1, using training stats only
    mu = train["Xs"].mean(0); sd = train["Xs"].std(0) + 1e-8
    for d in (train, test):
        d["Xs"] = (d["Xs"] - mu) / sd
        d["Xw"] = (d["Xw"] - mu[None, None, :]) / sd[None, None, :]
    return mu, sd


def heads(y, cfg, R_vals, N_vals, L_vals):
    # split a code label into its three parts R, N, L
    Rix = {v: i for i, v in enumerate(R_vals)}
    Nix = {v: i for i, v in enumerate(N_vals)}
    Lix = {v: i for i, v in enumerate(L_vals)}
    c = cfg.iloc[y]
    return {"R": c.R.map(Rix).values.astype(np.int64),
            "N": c.N.map(Nix).values.astype(np.int64),
            "L": c.L.map(Lix).values.astype(np.int64)}
