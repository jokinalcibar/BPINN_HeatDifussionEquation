#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 5/5/25 at 15:52:21

@author: jalcibar
"""

import pickle
import tensorflow as tf
import tensorflow_probability as tfp
import numpy as np
import matplotlib.pyplot as plt
from keras.metrics import Mean, MeanSquaredError
from keras.src.engine.data_adapter import unpack_x_y_sample_weight

tfd = tfp.distributions
tfpl = tfp.layers


class MCDPINN(tf.keras.Model):
    def __init__(self, params, layer_dims_list, T_, A_, O_, K_):
        super(MCDPINN, self).__init__()
        self.params = params
        self.history = None
        self.T_ = T_
        self.A_ = A_
        self.O_ = O_
        self.K_ = K_

        # ? Metrics
        self.loss_tracker = Mean(name="loss")
        self.initial_tracker = Mean(name="loss_initial")
        self.pde_tracker = Mean(name='loss_pde')
        self.boundary_tracker = Mean(name='loss_boundary')
        self.mse_tracker = MeanSquaredError(name="mse")

        # Dropout rate for Monte Carlo Dropout
        self.dropout_rate = params.get("dropout_rate", 0.01)

        # Network architecture
        input_dim = layer_dims_list[0]

        # Define layers with dropout for MC Dropout
        self.dense1 = tf.keras.layers.Dense(
            units=50,
            activation=params["activation"],
            kernel_initializer='glorot_uniform'
        )
        self.dropout1 = tf.keras.layers.Dropout(self.dropout_rate)

        self.dense2 = tf.keras.layers.Dense(
            units=50,
            activation=params["activation"],
            kernel_initializer='glorot_uniform'
        )
        self.dropout2 = tf.keras.layers.Dropout(self.dropout_rate)

        self.output_dim = layer_dims_list[-1]

        if self.output_dim == 1:
            # ? Homoscedastic: single output for mean, constant variance
            self.dense3 = tf.keras.layers.Dense(
                units=1,
                activation=None,
                kernel_initializer='glorot_uniform'
            )
            self.log_scale = tf.Variable(tf.math.log(1.0), trainable=True)
            self.distribution_lambda = tfpl.DistributionLambda(lambda t: tfd.Normal(
                loc=t[..., :1],
                scale=1e-6 + tf.math.softplus(self.log_scale)
            ))

        else:
            # ? Heteroscedastic: two outputs for mean and variance
            # Output layer: 2 units for mean and variance
            self.dense3 = tf.keras.layers.Dense(
                units=2,
                activation=None,
                kernel_initializer='glorot_uniform'
            )
            self.distribution_lambda = tfpl.DistributionLambda(
                lambda t: tfd.Normal(
                    loc=t[..., :1],
                    scale=1e-3 + tf.math.softplus(0.01 * t[..., 1:])
                )
            )

        # Negative log likelihood loss (same as before)
        negloglik = lambda y, rv_y: -rv_y.log_prob(y)
        self.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=self.params["learning_rate"]),
            loss=negloglik
        )

    def call(self, inputs, training=None, mask=None):
        # Apply dropout during training AND testing (for MC Dropout)
        x = self.dense1(inputs)
        x = self.dropout1(x, training=True)  # Always use dropout for MC

        x = self.dense2(x)
        x = self.dropout2(x, training=True)  # Always use dropout for MC

        x = self.dense3(x)
        return self.distribution_lambda(x)

    def train_step(self, data):
        x, y, sample_weight = unpack_x_y_sample_weight(data)
        with tf.GradientTape() as tape:
            # Note: training=True enables dropout during forward pass
            y_pred = self(x, training=True)
            loss = self.compute_loss(x, y, y_pred, sample_weight)

        # Compute gradients and update weights
        gradients = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.trainable_variables))

        return self.compute_metrics(x, y, y_pred, sample_weight)

    def compute_loss(self, x=None, y=None, y_pred=None, sample_weight=None):
        # Extract weights from parameters
        weight_ic = self.params.get("weight_ic", 1.0)
        weight_res = self.params.get("weight_res", 1.0)
        weight_bcu = self.params.get("weight_bcu", 1.0)
        weight_bcd = self.params.get("weight_bcd", 1.0)

        # ! Initial condition loss
        x0 = tf.random.uniform((self.params["n0_points"], 1))
        u0 = abs(self.O_[0] - self.A_[0]) * x0 + tf.minimum(self.O_[0], self.A_[0])
        input0 = tf.concat([tf.zeros_like(x0), x0], axis=-1)
        u0_dist = self(input0, training=True)  # training=True for dropout
        loglik_i = tf.reduce_sum(u0_dist.log_prob(u0))

        # ! Boundary condition losses
        Nbc = self.params["nbc_points"]
        max_time_idx = tf.shape(self.T_)[0]
        t_bc = tf.random.uniform((Nbc, 1), maxval=max_time_idx, dtype=tf.int32)
        tau_bc = tf.gather(self.T_, t_bc[:, 0])

        # ? Down boundary (x=0)
        input_down = tf.concat([tau_bc, tf.zeros_like(tau_bc)], axis=-1)
        u_down_dist = self(input_down, training=True)
        # ? Up boundary (x=1)
        input_up = tf.concat([tau_bc, tf.ones_like(tau_bc)], axis=-1)
        u_up_dist = self(input_up, training=True)

        A_selected = tf.gather(self.A_, t_bc[:, 0])
        O_selected = tf.gather(self.O_, t_bc[:, 0])

        loglik_bc_d = tf.reduce_sum(u_down_dist.log_prob(A_selected))
        loglik_bc_u = tf.reduce_sum(u_up_dist.log_prob(O_selected))

        # ! Residual losses
        # ? Collocation points
        x_rand = tf.random.uniform((self.params["n_respoints"], 1))
        t_rand_idx = tf.random.uniform((self.params["n_respoints"], 1), maxval=tf.shape(self.T_)[0], dtype=tf.int32)
        tau_rand = tf.gather(self.T_, t_rand_idx[:, 0])
        A_u = tf.gather(self.A_, t_rand_idx[:, 0])
        K_u = tf.gather(self.K_, t_rand_idx[:, 0])

        # ? Physics log likelihood
        u_dist, u_t, _, u_xx = self.compute_physics(tau_rand, x_rand)
        param_k = 50 / 1000
        param_h = 1000 / 1000
        pde_res = ((0.910 * 1.960) / param_k) * u_t - u_xx - (0.846 + K_u ** 2 * 9.8 - (param_h / 1000) * (u_dist.mean() - A_u)) / param_k
        loglik_f = tf.reduce_sum(tfd.Normal(loc=pde_res, scale=u_dist.stddev()).log_prob(tf.zeros_like(pde_res)))

        # ! Total negative log likelihood (loss)
        total_neg_log_likelihood = -(weight_ic * loglik_i +
                                     weight_res * loglik_f +
                                     weight_bcu * loglik_bc_u +
                                     weight_bcd * loglik_bc_d)

        # Update metrics
        self.initial_tracker.update_state(loglik_i)
        self.pde_tracker.update_state(loglik_f)
        self.boundary_tracker.update_state(loglik_bc_u + loglik_bc_d)
        self.loss_tracker.update_state(total_neg_log_likelihood)

        return total_neg_log_likelihood

    def compute_physics(self, t, x):
        # Ensure inputs are watched by the tape
        t = tf.convert_to_tensor(t)
        x = tf.convert_to_tensor(x)

        # Create persistent gradient tapes
        with tf.GradientTape(persistent=True) as tape2:
            tape2.watch(t)
            tape2.watch(x)

            with tf.GradientTape(persistent=True) as tape1:
                tape1.watch(t)
                tape1.watch(x)

                # Combine inputs and pass through network (with dropout)
                combined_input = tf.concat([t, x], axis=-1)
                u_dist = self(combined_input, training=True)  # training=True for dropout
                u = u_dist.mean()

            # Compute first derivatives
            u_t = tape1.gradient(u, t)
            u_x = tape1.gradient(u, x)

        # Compute second derivative
        if u_x is not None:
            u_xx = tape2.gradient(u_x, x)
        else:
            u_xx = None

        # Clean up persistent tapes
        del tape1, tape2

        # Handle None gradients by returning zeros
        if u_t is None:
            u_t = tf.zeros_like(u)
        if u_x is None:
            u_x = tf.zeros_like(u)
        if u_xx is None:
            u_xx = tf.zeros_like(u)

        return u_dist, u_t, u_x, u_xx

    def compute_metrics(self, x, y, y_pred, sample_weight):
        # Get base metrics
        self.mse_tracker.update_state(y, y_pred.mean())

        metric_results = {
            'loss': self.loss_tracker.result(),
            'mse': self.mse_tracker.result(),
            'log_lik_i': self.initial_tracker.result(),
            'log_lik_bc': self.boundary_tracker.result(),
            'log_lik_f': self.pde_tracker.result(),
        }
        return metric_results

    @property
    def metrics(self):
        return [self.loss_tracker, self.initial_tracker, self.pde_tracker,
                self.boundary_tracker, self.mse_tracker]

    def train_model(self, X_train, Y_train, check_path, history_path):
        model_checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
            filepath=check_path,
            save_weights_only=True,
            monitor='loss',
            mode='min',
            verbose=1,
            save_best_only=True)

        reduce_lr_on_plateau = tf.keras.callbacks.ReduceLROnPlateau(
            monitor='loss',
            factor=0.75,
            min_lr=1e-5,
            patience=100,
            min_delta=1e-9,
            verbose=1,
            mode='min')

        early_stopping_callback = tf.keras.callbacks.EarlyStopping(
            monitor='loss',
            patience=400,
            verbose=1,
            mode='min',
            min_delta=1e-9,
            restore_best_weights=True)

        callbacks = [reduce_lr_on_plateau, model_checkpoint_callback, early_stopping_callback]

        print('')
        print('** Fitting MCD model for {} epochs **'.format(self.params["epochs"]))
        self.history = self.fit(
            X_train,
            Y_train,
            batch_size=self.params["batch_size"],
            epochs=self.params["epochs"],
            callbacks=callbacks,
            validation_split=0.2,
            shuffle=True,
            verbose=True)

        print('** Final loss MCD model: {} **'.format(np.min(self.history.history['loss'])))
        self.load_weights(check_path)

        # Save training history
        print("Saving History")
        with open(history_path, 'wb') as file_pi:
            pickle.dump(self.history.history, file_pi)

        return self.history.history

    def evaluate_model(self, x_test, mc_iterations=100):
        predictions = []
        aleatoric_variances = []

        # Multiple forward passes with dropout enabled
        for _ in range(mc_iterations):
            pred_distribution = self(x_test, training=True)  # training=True for MC Dropout
            predictions.append(pred_distribution.mean().numpy())
            aleatoric_variances.append(pred_distribution.variance().numpy())

        predictions = np.stack(predictions, axis=1)
        aleatoric_variances = np.stack(aleatoric_variances, axis=1)

        # ? Epistemic uncertainty from variance across MC samples
        prediction_mean = np.mean(predictions, axis=1)
        epistemic_variance = np.var(predictions, axis=1)

        # ? Aleatoric uncertainty (average of the model's predicted variances)
        aleatoric_variance = np.mean(aleatoric_variances, axis=1)

        # ? Total uncertainty (law of total variance)
        total_variance = epistemic_variance + aleatoric_variance

        return {
            'Pred_mean': np.squeeze(prediction_mean),
            'Epistemic': np.squeeze(np.sqrt(epistemic_variance)),
            'Aleatoric': np.squeeze(np.sqrt(aleatoric_variance)),
            'Total_Unc': np.squeeze(np.sqrt(total_variance))
        }


    def predict_deterministic(self, x_test):
        """Make deterministic predictions without dropout"""
        # Temporary set dropout to 0 for deterministic prediction
        original_dropout1 = self.dropout1.rate
        original_dropout2 = self.dropout2.rate

        self.dropout1.rate = 0.0
        self.dropout2.rate = 0.0

        pred_distribution = self(x_test, training=False)

        # Restore original dropout rates
        self.dropout1.rate = original_dropout1
        self.dropout2.rate = original_dropout2

        return pred_distribution.mean().numpy(), pred_distribution.variance().numpy()