#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 5/9/25 at 12:48:13

@author: jalcibar
"""
import pickle
import os

import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Normal

import configs.config as cfg
from src.Prior.priors import *
from src.utils.file_processing import delete_all_files


class BayesianLinear(nn.Module):
    """
    Bayesian Linear Layer
    """

    def __init__(self, in_features, out_features, prior_dist, mu_init=0.0, rho_init=-3.0):
        super(BayesianLinear, self).__init__()

        # Initialize parameters
        self.weight_mu = nn.Parameter(torch.Tensor(out_features, in_features).normal_(mu_init, 0.1))
        self.weight_rho = nn.Parameter(torch.Tensor(out_features, in_features).normal_(rho_init, 0.1))
        self.bias_mu = nn.Parameter(torch.Tensor(out_features).normal_(mu_init, 0.1))
        self.bias_rho = nn.Parameter(torch.Tensor(out_features).normal_(rho_init, 0.1))

        # Initialize prior distributions
        self.prior_class = type(prior_dist)
        self.weight_prior = prior_dist
        self.bias_prior = prior_dist

        # Initialize variational posterior distributions
        self.weight_posterior = None
        self.bias_posterior = None

        # Initialize log_prior and log_posterior
        self.log_prior = 0
        self.log_posterior = 0

    def forward(self, x):
        # Convert rho to sigma using softplus
        weight_sigma = torch.log(1 + torch.exp(self.weight_rho))
        bias_sigma = torch.log(1 + torch.exp(self.bias_rho))

        # Sample weights and bias from their distributions
        weight_epsilon = torch.randn_like(self.weight_mu)
        bias_epsilon = torch.randn_like(self.bias_mu)

        weight = self.weight_mu + weight_epsilon * weight_sigma
        bias = self.bias_mu + bias_epsilon * bias_sigma

        # ! Calculate log probabilities for the KL divergence
        self.log_prior = self.weight_prior.log_prob(weight).sum() + self.bias_prior.log_prob(bias).sum()

        self.weight_posterior = self.prior_class(self.weight_mu, weight_sigma)
        self.bias_posterior = self.prior_class(self.bias_mu, bias_sigma)

        self.log_posterior = self.weight_posterior.log_prob(weight).sum() + self.bias_posterior.log_prob(bias).sum()

        #  Standard linear operation
        return F.linear(x, weight, bias)

    def kl_divergence(self):
        """Calculate KL divergence between posterior and prior distributions"""
        return self.log_posterior - self.log_prior


class BayesianNeuralNetwork(nn.Module):
    """
    Bayesian Neural Network implementation with multiple Bayesian Linear layers
    """

    def __init__(self, input_dim, hidden_dims, output_dim, prior_dist, mu_init=0.0, rho_init=-3.0):
        super(BayesianNeuralNetwork, self).__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim

        # Create a list of BayesianLinear layers
        layer_sizes = [input_dim] + hidden_dims + [output_dim]
        self.layers = nn.ModuleList([
            BayesianLinear(
                in_features=layer_sizes[i],
                out_features=layer_sizes[i + 1],
                prior_dist=prior_dist,
                mu_init=mu_init,
                rho_init=rho_init
            )
            for i in range(len(layer_sizes) - 1)
        ])

    def forward(self, x, num_samples=1):
        """
        Forward pass with multiple Monte Carlo samples and physics-informed components

        Args:
            x: input tensor (should contain both spatial and temporal coordinates)
            num_samples: number of Monte Carlo forward passes

        Returns:
            Tuple of (outputs, kl_divergence, physics_outputs)
            outputs: tensor of shape (num_samples, batch_size, 2) containing mean and variance
            physics_outputs: dictionary containing u_t, u_x, u_xx for each sample
        """
        batch_size = x.size(0)
        outputs = torch.zeros(num_samples, batch_size, self.output_dim)

        for i in range(num_samples):
            current_x = x
            for j, layer in enumerate(self.layers):
                current_x = layer(current_x)
                if j < len(self.layers) - 1:  # Apply ReLU to all except the last layer
                    current_x = F.relu(current_x)

            # Split into mean and variance components
            mean = current_x[..., 0].unsqueeze(-1)
            raw_var = current_x[..., 1].unsqueeze(-1)

            # Apply softplus to variance with small epsilon for numerical stability
            var = F.softplus(raw_var) + 1e-6

            # mean and positive variance
            outputs[i] = torch.cat([mean, var], dim=-1)

        kl_divergence = 0
        for layer in self.layers:
            kl_divergence += layer.kl_divergence()

        return outputs, kl_divergence

    def fit(self, xt, u0, xt_rand, xt_rand_bc_tamb, u_tamb, xt_rand_bc_tot, u_tot, load, n_epochs=1000, lr=0.01, lambda_factor=0.05, alpha=1.0,
            check_path=None, history_path=None, verbose=True):

        delete_all_files(cfg.ckpt_path)
        delete_all_files(cfg.his_path)

        optimizer = optim.Adam(self.parameters(), lr=lr)

        history = {
            'epoch': [],
            'log_lik_i': [],
            'log_lik_f': [],
            'log_lik_bc': [],
            'loss': [],
            'elbo': [],
            'kl_div': []
        }

        # Training Loop
        n_samples = 1  # Number of Monte Carlo samples during training
        best_loss = float('inf')

        for epoch in range(n_epochs):
            optimizer.zero_grad()

            # ! Initial conditions log likelihood
            outputs_initial, kl_div = self(xt, num_samples=n_samples)
            log_lik_i = Normal(outputs_initial[..., 0].mean(dim=0).unsqueeze(-1), outputs_initial[..., 1].mean(dim=0).unsqueeze(-1)).log_prob(u0).sum()

            # ! Collocation Points
            outputs_CP, _ = self(xt_rand, num_samples=n_samples)
            u = outputs_CP[..., 0].mean(dim=0).unsqueeze(-1)
            grads = torch.autograd.grad(u, xt_rand, create_graph=True, retain_graph=True, grad_outputs=torch.ones_like(u))[0]
            u_t = grads[:, 1:2]
            u_x = grads[:, 0:1]
            # u_xx = torch.autograd.grad(u_x, xt_rand, create_graph=True, retain_graph=True, grad_outputs=torch.ones_like(u_x))[0][:, 0:1]
            grads2 = torch.autograd.grad(u_x, xt_rand, create_graph=True, retain_graph=True, grad_outputs=torch.ones_like(u_x))[0]
            u_xx = grads2[:, 0:1]
            u_xt = grads2[:, 1:2]
            param_k = 50 / 1000
            param_h = 1000 / 1000
            ###TODO k and a from self.k and self.tamb
            a = torch.index_select(torch.tensor(u_tamb), 0, torch.tensor(xt_rand[1,:]*60,dtype=torch.int32))
            k = torch.index_select(torch.tensor(load), 0, torch.tensor(xt_rand[1,:]*60,dtype=torch.int32))
            pde = ((0.910 * 1.960) / param_k) * u_t - u_xx - (0.846 + k ** 2 * 9.8 - (param_h / 1000) * (u - a)) / param_k
            #pde = (u_t - (alpha / lambda_factor) * u_xx)
            log_lik_f = Normal(pde, outputs_CP[..., 1].mean(dim=0).unsqueeze(-1)).log_prob(torch.zeros_like(pde)).sum()

            # ! Boundary condition losses
            outputs_BC_tamb, _ = self(xt_rand_bc_tamb, num_samples=n_samples)
            outputs_BC_tot, _ = self(xt_rand_bc_tot, num_samples=n_samples)
            u_bc = outputs_BC_tamb[..., 0].mean(dim=0).unsqueeze(-1) + outputs_BC_tot[..., 0].mean(dim=0).unsqueeze(-1)
            log_lik_bc = Normal(u_bc, outputs_BC_tot[..., 1].mean(dim=0).unsqueeze(-1)).log_prob(torch.index_select(torch.tensor(u_tot,dtype=torch.float32),0,torch.tensor(xt_rand_bc_tot[1,:]*60,dtype=torch.int32))).sum()
            #log_lik_bc = Normal(u_bc, outputs_BC_tot[..., 1].mean(dim=0).unsqueeze(-1)).log_prob(torch.zeros_like(u_bc)).sum()

            # ! Total log likelihood
            log_likelihood = log_lik_i + log_lik_f + log_lik_bc
            elbo = log_likelihood - kl_div / len(xt)  # Scale KL div by dataset size
            loss = -elbo  # Minimize negative ELBO

            loss.backward(retain_graph=True)
            optimizer.step()

            # ? ===Store history ===
            history['epoch'].append(epoch)
            history['log_lik_i'].append(log_lik_i.item())
            history['log_lik_f'].append(log_lik_f.item())
            history['log_lik_bc'].append(log_lik_bc.item())
            history['loss'].append(loss.item())
            history['elbo'].append(elbo.item())
            history['kl_div'].append(kl_div.item())

            # ? ===ModelCheckpoint ===
            if check_path is not None and loss.item() < best_loss:
                best_loss = loss.item()
                torch.save(self.state_dict(), check_path)
                if verbose:
                    print(f"Epoch {epoch + 1}: loss improved to {best_loss:.6f}")

            # ? === Progress Print ===
            if verbose and (epoch + 1) % 100 == 0:
                print(f"Epoch {epoch + 1}/{n_epochs}, Loss: {loss.item():.4f}")

        print('** Final loss models: {} **'.format(np.min(history['loss'])))


        # ? === Load the best model found during training ===
        if check_path is not None and os.path.exists(check_path):
            self.load_state_dict(torch.load(check_path, weights_only=True))
            if verbose:
                print(f"Loaded best model from {check_path}")

        # ? === Save training history ===
        if history_path is not None:
            print("Saving History")
            # Make sure the directory exists
            os.makedirs(os.path.dirname(history_path), exist_ok=True)
            with open(history_path, 'wb') as file_pi:
                pickle.dump(history, file_pi)

        return history

    def evaluate(self, x_test, mc_iterations=100):
        with torch.no_grad():
            outputs, _ = self(x_test, num_samples=mc_iterations)

            # Separate mean and variance predictions
            pred_means = outputs[..., 0]
            pred_vars = outputs[..., 1]

            # Epistemic uncertainty (variance of mean predictions)
            prediction_mean = pred_means.mean(dim=0)
            epistemic_variance = pred_means.var(dim=0)

            # Aleatoric uncertainty (average of the predicted variances)
            aleatoric_variance = pred_vars.mean(dim=0)

            # Total uncertainty (law of total variance)
            total_variance = epistemic_variance + aleatoric_variance

        return {
            'Pred_mean': np.squeeze(prediction_mean),
            'Epistemic': np.squeeze(np.sqrt(epistemic_variance)),
            'Aleatoric': np.squeeze(np.sqrt(aleatoric_variance)),
            'Total_Unc': np.squeeze(np.sqrt(total_variance))
        }
