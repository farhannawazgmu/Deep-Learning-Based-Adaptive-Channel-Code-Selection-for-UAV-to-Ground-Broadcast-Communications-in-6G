import numpy as np

# fly-over channel settings
P = dict(
    H          = 100.0,   # drone height above ground, in meters
    D          = 400.0,   # half the length of one straight pass, in meters
    alpha      = 2.5,     # how fast signal drops with distance
    K0_linear  = 10.0,    # K-factor at the reference angle
    theta0_deg = 30.0,    # reference angle, in degrees
    beta       = 0.6,     # how fast K grows with angle
    frame_dt   = 0.20,    # seconds in one slot
    n_pass     = 3,       # number of straight passes in one flight
)

# how the flights are varied so the data is diverse
N_TRAJ    = 120
M_RANGE   = (12, 30)
RC_RANGE  = (80., 160.)
SPEEDS    = [25., 35., 45.]
SNR_MEANS = [8., 11., 14.]


def make_cluster(M, r_cluster, rng):
    # drop M sensors evenly inside a circle of radius r_cluster
    rho = r_cluster * np.sqrt(rng.uniform(0, 1, M))
    phi = rng.uniform(0, 2 * np.pi, M)
    return np.column_stack([rho * np.cos(phi), rho * np.sin(phi)])


def cluster_channel(nodes, speed, snr_mean, rng, P=P):
    # fly the drone over the cluster and return SNR and K for every slot and every sensor
    D = P["D"]; seg = 2 * D / speed; nfr = int(seg / P["frame_dt"])
    snrs = []; Ks = []; uavs = []
    for p in range(P["n_pass"]):
        yoff = rng.uniform(-60, 60)
        xs = np.linspace(-D, D, nfr) * (1 if p % 2 == 0 else -1)   # go one way, then back
        ux = xs; uy = np.full_like(xs, yoff)
        dx = ux[:, None] - nodes[None, :, 0]; dy = uy[:, None] - nodes[None, :, 1]
        rh = np.sqrt(dx**2 + dy**2); d3 = np.sqrt(rh**2 + P["H"]**2)   # flat distance, then true distance
        th = np.degrees(np.arctan2(P["H"], rh))                        # look-up angle
        Kdb = 10 * np.log10(P["K0_linear"] * (th / P["theta0_deg"])**P["beta"])
        d_ref = np.sqrt((D / 2)**2 + P["H"]**2)
        snr = snr_mean - 10 * P["alpha"] * np.log10(d3 / d_ref)
        snrs.append(snr); Ks.append(Kdb); uavs.append(np.column_stack([ux, uy]))
    return np.vstack(snrs), np.vstack(Ks), np.vstack(uavs)


def make_flights(seed=42):
    # build all the flights with different layouts, speeds and signal levels
    rng = np.random.default_rng(seed); trajs = []
    for _ in range(N_TRAJ):
        M = int(rng.integers(*M_RANGE)); rc = rng.uniform(*RC_RANGE)
        nodes = make_cluster(M, rc, rng)
        sp = float(rng.choice(SPEEDS)); sm = float(rng.choice(SNR_MEANS))
        snr, Kdb, _ = cluster_channel(nodes, sp, sm, rng)
        trajs.append(dict(snr=snr.astype(np.float32), Kdb=Kdb.astype(np.float32),
                          M=M, speed=sp, snr_mean=sm))
    return trajs
