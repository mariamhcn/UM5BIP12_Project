#Reusable Keras functions for the autoencoder (Vanilla / DAE) testings

import pandas as pd
import keras
from keras import layers, regularizers

#Build a Vanilla autoencoder or a densing autoencoder (DAE) with a shared encoder
def build_autoencoder(input_dim, latent_dim, noise_std, learning_rate=1e-3, l2_strength=1e-4):
    penalty = regularizers.l2(l2_strength)
    inputs = keras.Input(shape=(input_dim,), name="expression")
    x = layers.GaussianNoise(noise_std, name="input_noise")(inputs)
    x = layers.Dense(128, activation="relu", kernel_regularizer=penalty)(x)
    x = layers.Dense(64, activation="relu", kernel_regularizer=penalty)(x)
    latent = layers.Dense(latent_dim, activation="linear", name="latent")(x)
    x = layers.Dense(64, activation="relu", kernel_regularizer=penalty)(latent)
    x = layers.Dense(128, activation="relu", kernel_regularizer=penalty)(x)
    outputs = layers.Dense(input_dim, activation="linear", name="reconstruction")(x)

    autoencoder = keras.Model(inputs, outputs, name="autoencoder")
    encoder = keras.Model(inputs, latent, name="encoder")
    autoencoder.compile(optimizer = keras.optimizers.Adam(learning_rate=learning_rate),
                        loss = keras.losses.MeanSquaredError(),
                        metrics = [keras.metrics.MeanSquaredError(name="mse")])
    return autoencoder, encoder


#Reconstruct clean inputs as Gaussian noise is only active during training
def fit_autoencoder(model, X_train, X_val, epochs=200, batch_size=32, patience=15):
    early_stopping = keras.callbacks.EarlyStopping(monitor="val_mse",
                                                   mode="min",
                                                   patience=patience,
                                                   restore_best_weights=True)
    return model.fit(X_train, X_train, 
                     validation_data=(X_val, X_val),
                     epochs=epochs,
                     batch_size=batch_size,
                     callbacks=[early_stopping],
                     shuffle=True,
                     verbose=0)


#Save trained models, learning history and latent representations
def save_autoencoder_run(autoencoder, encoder, history, run_dir, X_train, X_val, train_ids, val_ids):
    run_dir.mkdir(parents=True, exist_ok=True)
    autoencoder.save(run_dir / "autoencoder.keras")
    encoder.save(run_dir / "encoder.keras")
    pd.DataFrame(history.history).to_csv(run_dir / "history.csv", index=False)

    #Extract latent representations
    for name, X, ids in [("train", X_train, train_ids), ("val", X_val, val_ids)]:
        Z = encoder.predict(X, verbose=0)
        pd.DataFrame(Z, index=ids, columns=[f"z{i+1}" for i in range(Z.shape[1])]).to_csv(run_dir / f"latent_{name}.csv")