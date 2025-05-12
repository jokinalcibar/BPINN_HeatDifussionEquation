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

from Code.src.Prior.priors import *

# from keras.models import Sequential

tfd = tfp.distributions
tfpl = tfp.layers


class BayesPINN(tf.keras.Model):
    def __init__(self, params, X_train):
        super(BayesPINN, self).__init__()
        self.input_shp = X_train.shape[1:]  # X_train shape ndarray(2400,3955,4)
        self.params = params
        self.history = None
        self.loss_tracker = Mean(name="loss")
        self.initial_tracker = Mean(name="loss_initial")
        self.pde_tracker = Mean(name='loss_pde')
        self.boundary_tracker = Mean(name='loss_boundary')
        self.mse_tracker = MeanSquaredError(name="mse")

        # kl_divergence_fn = lambda q, p, _: tfd.kl_divergence(q, p) / X_train.shape[0]

        # KL divergence scaling factor
        self.num_batches = params["Nc"] // params["batch_size"]

        # Define KL divergence function with proper normalization
        def kl_divergence_fn(q, p, _):
            return tfd.kl_divergence(q, p) / (self.num_batches * params["batch_size"])

        self.dense1 = tfpl.DenseReparameterization(
            input_shape=self.input_shp,
            units=params["FC_layer1"],  # Outputting mean and variance
            activation=params["activation"],
            kernel_prior_fn=isotropic_gaussian_prior,
            kernel_posterior_fn=isotropic_posterior_fn(scale=1e-2),
            kernel_divergence_fn=kl_divergence_fn,
            bias_prior_fn=isotropic_gaussian_prior,
            bias_posterior_fn=isotropic_posterior_fn(scale=1e-2),
            bias_divergence_fn=kl_divergence_fn,
        )

        self.dense2 = tfpl.DenseReparameterization(
            units=2,  # Outputting mean and variance
            activation=None,
            kernel_prior_fn=isotropic_gaussian_prior,
            kernel_posterior_fn=isotropic_posterior_fn(scale=1e-2),
            kernel_divergence_fn=kl_divergence_fn,
            bias_prior_fn=isotropic_gaussian_prior,
            bias_posterior_fn=isotropic_posterior_fn(scale=1e-2),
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
        return self.distribution_lambda(x)

    # def compute_physics(self, t, x):
    #     combined_input = tf.concat([t, x], axis=-1)
    #
    #     with tf.GradientTape(persistent=True) as tape2:
    #         with tf.GradientTape(persistent=True) as tape1:
    #             tape1.watch([t, x])
    #             u_dist = self(combined_input)
    #             u = u_dist.mean()
    #
    #         # First derivatives
    #         u_t = tape1.gradient(u, t)
    #         u_x = tape1.gradient(u, x)
    #
    #         tape2.watch(x)
    #
    #     # Second derivative
    #     u_xx = tape2.gradient(u_x, x)
    #
    #     del tape1, tape2  # Clean up the persistent tapes
    #
    #     return u_dist, u_t, u_x, u_xx

    def compute_physics(self, t, x):
        # Combine t and x into a single input tensor
        combined_input = tf.concat([t, x], axis=-1)

        with tf.GradientTape(persistent=True) as tape2:
            with tf.GradientTape(persistent=True) as tape1:
                tape1.watch(t)
                tape1.watch(x)
                u_dist = self(combined_input)
                u = u_dist.mean()

            # First derivatives
            u_t = tape1.gradient(u, t)
            u_x = tape1.gradient(u, x)

            # Watch x again for second derivative
            tape2.watch(x)

            # Compute second derivative only if first derivative exists
            u_xx = None
            if u_x is not None:
                u_xx = tape2.gradient(u_x, x)

        del tape1, tape2  # Clean up the persistent tapes

        if u_x is None or u_xx is None:
            # Return zeros if gradients couldn't be computed
            shape = tf.shape(u)
            zeros = tf.zeros(shape)
            return u_dist, u_t, zeros, zeros

        return u_dist, u_t, u_x, u_xx

    def train_step(self, data):
        x, y, sample_weight = unpack_x_y_sample_weight(data)
        # Run forward pass.
        with tf.GradientTape() as tape:
            # features, y_pred = self(x, training=True)
            loss = self.compute_loss()
        # self._validate_target_and_loss(y, loss)
        # Run backwards pass.
        self.optimizer.minimize(loss, self.trainable_variables, tape=tape)
        return self.compute_metrics(x, y, y_pred, sample_weight)

    def compute_loss(self, x=None, y=None, y_pred=None, sample_weight=None):
        # ! Initial condition points
        x0 = tf.random.uniform((self.params["N0"], 1))
        u0 = tf.sin(np.pi * x0)
        input0 = tf.concat([tf.zeros_like(x0), x0], axis=-1)
        u0_dist = self(input0)
        loglik_i = tf.reduce_sum(u0_dist.log_prob(u0))

        # ! Collocation points
        x_c = tf.random.uniform((self.params["Nc"], 1))
        t_c = tf.random.uniform((self.params["Nc"], 1))
        tau_c = self.params["lambda_factor"] * t_c
        input_c = tf.concat([tau_c, x_c], axis=-1)

        # ! Compute PDE residual
        # _, u_t, _, u_xx = self.compute_physics(tau_c, x_c)
        # pde_res = u_t - (self.params["alpha"] / self.params["lambda_factor"]) * u_xx
        # loglik_f = tf.reduce_sum(tfd.Normal(0, self.params["sigma_f"]).log_prob(pde_res))

        # ! Boundary conditions
        t_bc = tf.random.uniform((self.params["Nbc"], 1))
        tau_bc = self.params["lambda_factor"] * t_bc
        # ? Left boundary (x=0)
        input_left = tf.concat([tau_bc, tf.zeros_like(tau_bc)], axis=-1)
        u_left = self(input_left)
        # ? Right boundary (x=1)
        input_right = tf.concat([tau_bc, tf.ones_like(tau_bc)], axis=-1)
        u_right = self(input_right)

        loglik_bc = tf.reduce_sum(tfd.Normal(0, self.params["sigma_bc"]).log_prob(u_left.mean())) + \
                    tf.reduce_sum(tfd.Normal(0, self.params["sigma_bc"]).log_prob(u_right.mean()))

        # ? Combine losses
        # log_likelihood = loglik_i + loglik_f + loglik_bc
        log_likelihood = loglik_i + loglik_bc
        kl = sum(self.losses) / self.params["batch_size"]  # Normalize KL
        elbo = kl - log_likelihood

        # Update metrics
        self.initial_tracker.update_state(loglik_i)
        self.pde_tracker.update_state(loglik_i)
        self.boundary_tracker.update_state(loglik_bc)
        self.loss_tracker.update_state(elbo)

        return elbo


    def compute_metrics(self, x, y, y_pred, sample_weight):
        metric_results = super().compute_metrics(x, y, y_pred, sample_weight)

        metric_results.update({
            'loglik_i': self.initial_tracker.result(),
            'loglik_bc': self.boundary_tracker.result(),
            'elbo': self.loss_tracker.result(),
            'loss_pde': self.pde_tracker.result(),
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
            patience=200,  # Number of epochs with no improvement after which training will be stopped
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
            features, pred_distribution = self(x_test)
            predictions.append(pred_distribution.mean().numpy())
            aleatoric_variances.append(pred_distribution.variance().numpy())

        predictions = np.stack(predictions, axis=1)
        aleatoric_variances = np.stack(aleatoric_variances, axis=1)

        # Epistemic uncertainty
        prediction_mean = np.mean(predictions, axis=1)
        epistemic_variance = np.var(predictions, axis=1)

        # Aleatoric uncertainty (average of the model's predicted variances)
        aleatoric_variance = np.mean(aleatoric_variances, axis=1)

        # Total uncertainty (law of total variance)
        total_variance = epistemic_variance + aleatoric_variance

        return {
            'Pred_mean': np.squeeze(prediction_mean),
            'Epistemic': np.squeeze(np.sqrt(epistemic_variance)),
            'Aleatoric': np.squeeze(np.sqrt(aleatoric_variance)),
            'Total_Unc': np.squeeze(np.sqrt(total_variance))
        }


params = {
    "prior": "isotropic", "Kernel_size_1D": 1, "Kernel_size_2D": 2, "Kernel_size_3D": 2,
    "Initializer": "GlorotUniform", "Dropout_1D": 0.1, "Dropout_2D": 0.1, "Dropout_3D": 0,
    "FC_layer1": 16, "FC_layer2": 8, "epochs": 100, "batch_size": 8, "optimizer": "Adam",
    "activation": "relu", "learning_rate": 0.01, "betas": (0.8, 0.99), "loss": "gaussian_nll",
    "mc_inference": 100, "lambda_elbo": 1.0, "lambda_phy": 5.0, "alpha": 1, "lambda_factor": 0.05,
    "Nc": 10000, "N0": 1000, "Nbc": 1000, "sigma_i": 1 / (2 * np.pi * 1000), "sigma_f": 1 / (2 * np.pi * 1.0),
    "sigma_bc": 1 / (2 * np.pi * 1000)
}

X_train = tf.random.uniform((1000, 2))  # 1000 samples, 2 features (t and x)
Y_train = tf.random.uniform((1000, 1))  # 1000 corresponding target values

model = BayesPINN(params, X_train)
check_path = "../../results/BPINN/model_artifact/Checkpoints"
history_path = "../../results/BPINN/model_artifact/History/training_history.pkl"
history = model.train_model(X_train=X_train, Y_train=Y_train, check_path=check_path, history_path=history_path)
