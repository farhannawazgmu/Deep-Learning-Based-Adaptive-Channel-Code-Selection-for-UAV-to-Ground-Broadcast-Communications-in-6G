import numpy as np
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from models import LOSS


def train(model, X, y_heads, epochs=100, patience=8):
    # train with Adam and stop early when the validation loss stops improving
    model.compile(optimizer=Adam(1e-3), loss=LOSS)
    es = EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)
    model.fit(X, y_heads, validation_split=0.15, epochs=epochs, batch_size=256,
              verbose=0, callbacks=[es])
    return model


def code_index(cfg):
    # map a (R, N, L) triple to its row in the config table
    return {(r, n, l): i for i, (r, n, l) in enumerate(zip(cfg.R, cfg.N, cfg.L))}


def to_cfg(pred, key, R_vals, N_vals, L_vals):
    # turn the three softmax outputs into one chosen code per slot
    return np.array([key[(R_vals[a], N_vals[b], L_vals[c])]
                     for a, b, c in zip(pred["R"].argmax(1),
                                        pred["N"].argmax(1),
                                        pred["L"].argmax(1))])


def coverage_at(ci_arr, tgt_snr, tgt_K, berint, TARGET=1e-4):
    # coverage of each chosen code on the real channel at the future slot
    cov = np.empty(len(ci_arr))
    for m, ci in enumerate(ci_arr):
        cov[m] = np.mean(10**berint(np.column_stack([tgt_snr[m], tgt_K[m]]))[:, ci] <= TARGET)
    return cov


def meet90(cov):
    # share of slots that reach the 90% coverage target
    return np.mean(cov >= 0.90) * 100
