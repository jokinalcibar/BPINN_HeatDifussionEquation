#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 10/2/24 at 10:52:15

@author: jalcibar
"""
# %% imports
import tensorflow as tf
import tensorflow_probability as tfp

tfd = tfp.distributions
tfpl = tfp.layers


def transfer_learning(source_model, new_model, X_new, y_new, epochs=50, fine_tune_layers=None):
    new_model = BNN(X_new.shape)
    new_model.build(X_new.shape)  # Build the model with the new input shape

    # Transfer weights and biases
    weights_biases = source_model.get_weights_biases()
    new_model.set_weights_biases(weights_biases)

    # Optionally freeze layers or adjust learning rates
    if fine_tune_layers is not None:
        for i, layer in enumerate(new_model.layers):
            if isinstance(layer, tfpl.DenseFlipout):
                layer.trainable = (i in fine_tune_layers)

    new_model.compile(optimizer=tf.optimizers.Adam(learning_rate=0.001), loss=lambda y, p_y: -p_y.log_prob(y))
    new_model.fit(X_new, y_new, epochs=epochs, verbose=1)

    return new_model
