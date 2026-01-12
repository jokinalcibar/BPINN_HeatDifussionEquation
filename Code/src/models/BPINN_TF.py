#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 5/5/25 at 15:52:21

@author: jalcibar
"""

# !/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 4/1/24 at 16:51:57

@author: jalcibar
"""
import pickle

import arviz as az
import matplotlib.pyplot as plt
from keras.metrics import Mean, MeanSquaredError
from keras.src.engine.data_adapter import unpack_x_y_sample_weight
import tensorflow as tf
import tensorflow_probability as tfp
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import cm
from Code.src.Prior.priors import *


# from keras.models import Sequential

tfd = tfp.distributions
tfpl = tfp.layers


class BayesPINN(tf.keras.Model):
    def __init__(self, params, layer_dims_list, T_, A_, O_, K_):
        super(BayesPINN, self).__init__()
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

        # KL divergence scaling factor
        self.num_batches = params["n_respoints"] // params["batch_size"]

        # Define KL divergence function with proper normalization
        def kl_divergence_fn(q, p, _):
            return tfd.kl_divergence(q, p) / self.num_batches

        self.layers_list = []

        input_dim = layer_dims_list[0]

        self.dense1 = tfpl.DenseReparameterization(
            input_shape=(input_dim,),
            units=50,
            activation=params["activation"],
            kernel_prior_fn=laplace_prior,
            kernel_posterior_fn=laplace_posterior(),
            kernel_divergence_fn=kl_divergence_fn,
            bias_prior_fn=laplace_prior,
            bias_posterior_fn=laplace_posterior(),
            bias_divergence_fn=kl_divergence_fn,
        )

        self.dense2 = tfpl.DenseReparameterization(
            units=50,
            activation=params["activation"],
            kernel_prior_fn=laplace_prior,
            kernel_posterior_fn=laplace_posterior(),
            kernel_divergence_fn=kl_divergence_fn,
            bias_prior_fn=laplace_prior,
            bias_posterior_fn=laplace_posterior(),
            bias_divergence_fn=kl_divergence_fn,
        )

        self.output_dim = layer_dims_list[-1]

        if self.output_dim == 1:
            # ? Homoscedastic: single output for mean, constant variance
            self.dense3 = tfpl.DenseReparameterization(
                units=1,  # Outputting only mean
                activation=None,
                kernel_prior_fn=laplace_prior,
                kernel_posterior_fn=laplace_posterior(),
                kernel_divergence_fn=kl_divergence_fn,
                bias_prior_fn=laplace_prior,
                bias_posterior_fn=laplace_posterior(),
                bias_divergence_fn=kl_divergence_fn,
            )
            self.log_scale = tf.Variable(tf.math.log(1.0), trainable=True)
            self.distribution_lambda = tfpl.DistributionLambda(lambda t: tfd.Normal(
                loc=t[..., :1],
                scale=1e-6 + tf.math.softplus(self.log_scale)
            ))

        else:
            # ? Heteroscedastic: two outputs for mean and variance
            self.dense3 = tfpl.DenseReparameterization(
                units=2,  # Outputting mean and variance
                activation=None,
                kernel_prior_fn=laplace_prior,
                kernel_posterior_fn=laplace_posterior(),
                kernel_divergence_fn=kl_divergence_fn,
                bias_prior_fn=laplace_prior,
                bias_posterior_fn=laplace_posterior(),
                bias_divergence_fn=kl_divergence_fn,
            )

            self.distribution_lambda = tfpl.DistributionLambda(lambda t: tfd.Normal(
                loc=t[..., :1],
                scale=1e-3 + tf.math.softplus(0.01 * t[..., 1:])
            ))

        negloglik = lambda y, rv_y: -rv_y.log_prob(y)
        self.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=self.params["learning_rate"]), loss=negloglik)

    def call(self, inputs, training=None, mask=None):
        x = self.dense1(inputs)
        x = self.dense2(x)
        x = self.dense3(x)
        return self.distribution_lambda(x)

    def train_step(self, data):
        x, y, sample_weight = unpack_x_y_sample_weight(data)
        with tf.GradientTape() as tape:
            # y_pred = self(x, training=True)
            y_pred = None
            loss = self.compute_loss(x, y, y_pred, sample_weight)
        # self._validate_target_and_loss(y, loss)
        # Run backwards pass.
        self.optimizer.minimize(loss, self.trainable_variables, tape=tape)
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
        u0_dist = self(input0)
        loglik_i = tf.reduce_sum(u0_dist.log_prob(u0))

        # ! Boundary condition losses
        Nbc = self.params["nbc_points"]
        max_time_idx = tf.shape(self.T_)[0]
        t_bc = tf.random.uniform((Nbc, 1), maxval=max_time_idx, dtype=tf.int32)
        tau_bc = tf.gather(self.T_, t_bc[:, 0])

        # ? Down boundary (x=0)
        input_down = tf.concat([tau_bc, tf.zeros_like(tau_bc)], axis=-1)
        u_down_dist = self(input_down)
        # ? Up boundary (x=1)
        input_up = tf.concat([tau_bc, tf.ones_like(tau_bc)], axis=-1)
        u_up_dist = self(input_up)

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
        param_k = 50 / 1000  # 1.691 #0.1691 #0.17 #0.1691
        param_h = 1000 / 1000  # 000 #1000/1000
        pde_res = ((0.910 * 1.960) / param_k) * u_t - u_xx - (0.846 + K_u ** 2 * 9.8 - (param_h / 1000) * (u_dist.mean() - A_u)) / param_k
        loglik_f = tf.reduce_sum(tfd.Normal(loc=pde_res, scale=u_dist.stddev()).log_prob(tf.zeros_like(pde_res)))

        # ! Evidence Lower Bound (ELBO)
        # ? Total log likelihood
        log_likelihood = (weight_ic * loglik_i +
                          weight_res * loglik_f +
                          weight_bcu * loglik_bc_u +
                          weight_bcd * loglik_bc_d)

        # ? KL divergence
        kl = sum(self.losses) / self.params["batch_size"]

        # ? Free energy
        elbo = kl - log_likelihood

        # Update metrics
        self.initial_tracker.update_state(loglik_i)
        self.pde_tracker.update_state(loglik_i)
        self.boundary_tracker.update_state(loglik_bc_u + loglik_bc_d)
        self.loss_tracker.update_state(elbo)

        return elbo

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

                # Combine inputs and pass through network
                combined_input = tf.concat([t, x], axis=-1)
                u_dist = self(combined_input)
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
        metric_results = super().compute_metrics(x, y, y_pred, sample_weight)

        metric_results.update({
            'log_lik_i': self.initial_tracker.result(),
            'log_lik_bc': self.boundary_tracker.result(),
            'elbo': self.loss_tracker.result(),
            'log_lik_f': self.pde_tracker.result(),
        })
        return metric_results


    @property
    def metrics(self):
        return [self.loss_tracker, self.initial_tracker, self.pde_tracker, self.boundary_tracker]

    def train_model(self, X_train, Y_train, check_path, history_path):
        # Delete results path images to save the new ones
        # delete_all_files(cfg.ckpt_path)
        # delete_all_files(cfg.his_path)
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
            patience=400,  # Number of epochs with no improvement after which training will be stopped
            verbose=1,
            mode='min',
            min_delta=1e-9,  # Minimum change to qualify as an improvement
            restore_best_weights=True)

        callbacks = [reduce_lr_on_plateau, model_checkpoint_callback, early_stopping_callback]
        # self.summary()

        print('')
        print('** Fiting models for {} epochs **'.format(self.params["epochs"]))
        self.history = self.fit(
            X_train,
            Y_train,
            batch_size=self.params["batch_size"],
            epochs=self.params["epochs"],
            callbacks=callbacks,
            validation_split=0.2,
            shuffle=True,
            verbose=True)

        print('** Final loss models: {} **'.format(np.min(self.history.history['loss'])))
        self.load_weights(check_path)
        # print('Model Weights:', self.model.get_weights())

        # Save training history
        print("Saving History")
        with open(history_path, 'wb') as file_pi:
            pickle.dump(self.history.history, file_pi)

        return self.history.history

    def evaluate_model(self, x_test, mc_iterations=100):
        predictions = []
        aleatoric_variances = []

        for _ in range(mc_iterations):
            pred_distribution = self(x_test)
            predictions.append(pred_distribution.mean().numpy())
            aleatoric_variances.append(pred_distribution.variance().numpy())

        predictions = np.stack(predictions, axis=1)
        aleatoric_variances = np.stack(aleatoric_variances, axis=1)

        # ? Epistemic uncertainty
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


# params = {
#     "prior": "isotropic", "Kernel_size_1D": 1, "Kernel_size_2D": 2, "Kernel_size_3D": 2,
#     "Initializer": "GlorotUniform", "Dropout_1D": 0.1, "Dropout_2D": 0.1, "Dropout_3D": 0,
#     "FC_layer1": 16, "FC_layer2": 8, "epochs": 100, "batch_size": 8, "optimizer": "Adam",
#     "activation": "relu", "learning_rate": 0.01, "betas": (0.8, 0.99), "loss": "gaussian_nll",
#     "mc_inference": 100, "lambda_elbo": 1.0, "lambda_phy": 5.0, "alpha": 1, "lambda_factor": 0.05,
#     "Nc": 10000, "N0": 1000, "Nbc": 1000, "sigma_i": 1 / (2 * np.pi * 1000), "sigma_f": 1 / (2 * np.pi * 1.0),
#     "sigma_bc": 1 / (2 * np.pi * 1000)
# }
#
# X_train = tf.random.uniform((1000, 2))  # 1000 samples, 2 features (t and x)
# Y_train = tf.random.uniform((1000, 1))  # 1000 corresponding target values
#
# # ! Train Model
# model = BayesPINN(params, X_train)
# check_path = "../../results/BPINN/model_artifact/Checkpoints"
# history_path = "../../results/BPINN/model_artifact/History/training_history.pkl"
# history = model.train_model(X_train=X_train, Y_train=Y_train, check_path=check_path, history_path=history_path)
#
#
# # ! Evaluate Model
# def create_test_data(n_points=100):
#     """Create a grid of test points for evaluation"""
#     t_test = np.linspace(0, 1, n_points)
#     x_test = np.linspace(0, 1, n_points)
#     T, X = np.meshgrid(t_test, x_test)
#
#     # Flatten for model input
#     t_flat = T.flatten()[:, None]
#     x_flat = X.flatten()[:, None]
#     X_test = np.concatenate([t_flat, x_flat], axis=1)
#
#     return X_test, T, X, t_test, x_test
#
# print("Evaluating model...")
# X_test, T, X, t_test, x_test = create_test_data(50)
# results = model.evaluate_model(X_test, mc_iterations=100)

