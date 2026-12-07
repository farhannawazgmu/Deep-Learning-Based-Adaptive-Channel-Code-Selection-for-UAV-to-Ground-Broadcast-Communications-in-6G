import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
from tensorflow.keras import layers, Model, Input

# every model trains all three heads with the summed cross-entropy loss
LOSS = {k: "sparse_categorical_crossentropy" for k in ["R", "N", "L"]}


def three_heads(x, n_R, n_N, n_L):
    # one softmax output per code part
    return {"R": layers.Dense(n_R, activation="softmax", name="R")(x),
            "N": layers.Dense(n_N, activation="softmax", name="N")(x),
            "L": layers.Dense(n_L, activation="softmax", name="L")(x)}


def build_mlp(F, n_R, n_N, n_L):
    # reactive model: reads the current slot only
    inp = Input((F,))
    x = layers.Dense(64, activation="relu")(inp)
    x = layers.Dense(32, activation="relu")(x)
    return Model(inp, three_heads(x, n_R, n_N, n_L), name="MLP")


def build_cnn(W, F, n_R, n_N, n_L):
    # predictive model: slides filters over the window of past slots
    inp = Input((W, F))
    x = layers.Conv1D(24, 3, activation="relu", padding="causal")(inp)
    x = layers.Conv1D(24, 3, activation="relu", padding="causal")(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(32, activation="relu")(x)
    return Model(inp, three_heads(x, n_R, n_N, n_L), name="CNN")


def build_lstm(W, F, n_R, n_N, n_L):
    # predictive model: reads the window one slot at a time and keeps a memory
    inp = Input((W, F))
    x = layers.LSTM(24)(inp)
    x = layers.Dense(32, activation="relu")(x)
    return Model(inp, three_heads(x, n_R, n_N, n_L), name="LSTM")
