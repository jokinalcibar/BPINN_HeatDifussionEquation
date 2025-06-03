#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 5/29/25 at 15:59:12

@author: jalcibar
"""

import os
import pickle

import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

import configs.config as cfg
from src.Prior.priors import *
from src.utils.file_processing import delete_all_files

# Use GPU if available
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class Gaussian(object):
    """
    Re-parametrised Gaussian distribution where
        z = mu + log(1 + exp(rho)) * N(0, I)
    """

    def __init__(self, mu, rho):
        """
        Constructor

        :param mu: mean with shape [batch_size, dim]
        :param rho: re-parametrised standard deviation parameter with shape
            [batch_size, dim]
        """
        super().__init__()
        # Mean of Gaussian
        self.mu = mu
        # variance parameter where sigma = log(1 + exp(rho))
        self.rho = rho
        # epsilon = N(0, I)
        self.normal = torch.distributions.Normal(0, 1)

    @property
    def sigma(self):
        """
        Return the standard deviation, which is computed from self.rho
        """
        # sigma = log(1 + exp(rho))
        return torch.log1p(torch.exp(self.rho))

    def sample(self):
        """
        Sample from the Gaussian distribution

        :return: Sample with shape [batch_size, dim]
        """
        # Sample epsilon from N(0,I)
        epsilon = self.normal.sample(self.rho.size()).to(DEVICE)
        # Return z = mu + log(1 + exp(rho)) * N(0, I)
        return self.mu + self.sigma * epsilon

    def log_prob(self, input):
        """
        Compute the log probability of the factorized Gaussian:
          p(z) = \prod_j N(z^{(j)}| \mu, \sigma^2)
               = \sum_j [-log(2 pi) - log(sigma) - (x - \mu)^2 / (2 \sigma^2)]
        :param input: input tensor with shape [batch_size, dim]
        :return: scalar log probability value
        """
        return (-math.log(math.sqrt(2 * math.pi))
                - torch.log(self.sigma)
                - ((input - self.mu) ** 2) / (2 * self.sigma ** 2)).sum()


class ScaleMixtureGaussian(object):
    """
    This implements the spike and slap prior with Gaussian distributions denoted
    by N(mu, sigma) (see [2]):
        p(z) ~ pi N(0, sigma_1^2) + (1-pi) N(0, sigma_2^2)
    where
        sigma_1 > sigma_2 and sigma_2 << 1
    """

    def __init__(self, pi, sigma1, sigma2):
        """
        Constructor

        :param pi: mixture weight (scalar)
        :param sigma1: standard deviation of the slab mixture as a tensor with
            shape [1]
        :param sigma2: standard deviation of the spike mixture as a tensor with
            shape [1]
        """
        super().__init__()
        # Weighting between the two Gaussians
        self.pi = pi
        # Standard deviation of the first and second Gaussians
        self.sigma1 = sigma1
        self.sigma2 = sigma2
        # Distributions of the first and second Gaussians
        self.gaussian1 = torch.distributions.Normal(0, sigma1)
        self.gaussian2 = torch.distributions.Normal(0, sigma2)

    def log_prob(self, input):
        """
        Compute the log probability of the scale mixture distribution, which is
        the sum ofthe log probability of each Gaussian (see the Gaussian class).

        :param input: input tensor with shape [batch_size, dim]
        :return: scalar log probability value
        """
        prob1 = torch.exp(self.gaussian1.log_prob(input))
        prob2 = torch.exp(self.gaussian2.log_prob(input))
        return (torch.log(self.pi * prob1 + (1 - self.pi) * prob2)).sum()


class BayesianLinear(nn.Module):
    """
    Custom linear layer which replaces nn.Linear. The layer contains mean and
    rho parameters for the model weights, the model biases, and the spike and
    slab prior for the weights and biases.
    """

    def __init__(self, in_features, out_features):
        """
        Constructor

        :param in_features: size of each input sample
        :param out_features: size of each output sample
        """
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        # Weight parameters
        self.weight_mu = nn.Parameter(torch.Tensor(out_features, in_features).uniform_(-0.2, 0.2))
        self.weight_rho = nn.Parameter(torch.Tensor(out_features, in_features).uniform_(-5, -4))
        # Use the reparameterised Gaussian
        self.weight = Gaussian(self.weight_mu, self.weight_rho)
        # Bias parameters
        self.bias_mu = nn.Parameter(torch.Tensor(out_features).uniform_(-0.2, 0.2))
        self.bias_rho = nn.Parameter(torch.Tensor(out_features).uniform_(-5, -4))
        # Use the reparameterised Gaussian
        self.bias = Gaussian(self.bias_mu, self.bias_rho)
        # Prior distributions
        PI = 0.5
        SIGMA_1 = torch.FloatTensor([math.exp(-0)]).to(DEVICE)
        SIGMA_2 = torch.FloatTensor([math.exp(-6)]).to(DEVICE)
        self.weight_prior = ScaleMixtureGaussian(PI, SIGMA_1, SIGMA_2)
        self.bias_prior = ScaleMixtureGaussian(PI, SIGMA_1, SIGMA_2)
        self.log_prior = 0
        self.log_variational_posterior = 0

    def forward(self, input, sample=True, calculate_log_probs=False):
        """
        Apply the Bayesian linear layer to an input.

        :param input: input tensor with shape [*, in_features]
        :param sample: if true return a sample from the distribution otherwise
            return the means, defaults to True. This is typically set to
        :param calculate_log_probs: if true, compute the log probabilities which
            can be retrieved as objects of the class, defaults to False
        :return: the output tensor with shape [*, out_features]
        """
        if self.training or sample:
            # When training or sampling, we take samples from the
            # re-parametrised Gaussians
            weight = self.weight.sample()
            bias = self.bias.sample()
        else:
            # Otherwise, we return the means
            weight = self.weight.mu
            bias = self.bias.mu
        if self.training or calculate_log_probs:
            # Update the prior and variational posterior based on the samples
            self.log_prior = self.weight_prior.log_prob(weight) + self.bias_prior.log_prob(bias)
            self.log_variational_posterior = self.weight.log_prob(weight) + self.bias.log_prob(bias)
        else:
            # No samples were taken, so zero the prior and variational posterior
            self.log_prior = 0
            self.log_variational_posterior = 0
        return F.linear(input, weight, bias)


class MLP_Bayesian(nn.Module):
    """
    MLP model with a Bayesian Linear function.
    """

    def __init__(self, layer_dims_list, activation_function='relu'):
        """
        Constructor

        :param layer_dims_list: A list of the dimensions of each layer including
            the input and output layers (referred to as input_dim and output_dim
            respectively)
        :param activation_function: Activation function to use: 'relu' (default)
            or 'tanh'
        """
        super(MLP_Bayesian, self).__init__()
        self.layer_dims_list = layer_dims_list
        self.n_layers = len(layer_dims_list) - 1
        self.activation_function = activation_function
        assert len(layer_dims_list) > 1, "Dimensions of at least two layers (input and output) need to be specified"
        # Layers
        self.layers = nn.ModuleList([BayesianLinear(layer_dims_list[i - 1], layer_dims_list[i])
                                     for i in range(1, len(layer_dims_list))])

    def forward(self, x, sample=True):
        """
        Forward propagation of the MLP model.

        :param x: Input data in the form [batch_size, input_dim]
        :param sample: if true return a sample from the distribution otherwise
            return the means, defaults to True
        :return: the output tensor with shape [batch_size, output_dim]
        """
        output = self.layers[0](x, sample)
        for i in range(1, self.n_layers):
            if self.activation_function == 'relu':
                output = torch.relu(output)
            elif self.activation_function == 'tanh':
                output = torch.tanh(output)
            elif self.activation_function == 'silu':
                output = F.silu(output)
            output = self.layers[i](output, sample)
        return output


class PINN_Bayesian(nn.Module):
    def __init__(self, layer_dims_list, activation_function='relu'):
        """
        Constructor

        :param layer_dims_list: list containing the number of units in each
            layer (including the input and output layers) of the MLP for u_model
        :param activation_function: activation function in the MLP. Options:
            relu, tanh, and silu. Defaults to 'relu'
        """
        super(PINN_Bayesian, self).__init__()
        self.layer_dims_list = layer_dims_list
        # Number of Monte Carlo samples of the weights z drawn from the
        # variational posterior
        self.n_mc_samples = 1
        # Model
        self.u_model = MLP_Bayesian(layer_dims_list, activation_function=activation_function)
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.u_model.to(self.device)

    def log_prior(self):
        """
        Calculate the log of the prior distribution of the weights over all
        layers in the network

        :return: log prior probability (scalar)
        """
        log_prior = 0
        for layer in self.u_model.layers:
            log_prior += layer.log_prior
        return log_prior

    def log_variational_posterior(self):
        """
        Calculate the log of the posterior of the weights given the data over
        all layers in the network

        :return: log of the posterior probability (scalar)
        """
        log_variational_posterior = 0
        for layer in self.u_model.layers:
            log_variational_posterior += layer.log_variational_posterior
        return log_variational_posterior

    def gaussian_log_likelihood(self, y, y_hat, sigma):
        """
        Calculate the Gaussian log likelihood of the data given the model.
        The Gaussian has mean at y_hat and standard deviation given by
        noise_tol. The log likelihood is calculated for the data sample y.

        :param y: The ground truth data
        :param y_hat: The model prediction
        :param noise_tol: the standard deviation of the distribution
        :return: the log likelihood of the data given the model (scalar)
        """
        log_gauss = (-math.log(math.sqrt(2 * math.pi * sigma))
                     - ((y - y_hat) ** 2) / (2 * sigma)).sum()
        return log_gauss

    def forward(self, t, x, training=True):
        """
        Predict residual function given a set of inputs

        :param t: time tensor with shape [batch_size, 1]
        :param x: tensor over x-spatial dimension with shape [batch_size, 1]
        :param training: Boolean to define if the model is training
        :return: the level set function prediction and the partial derivatives
            of the level set function with respect to time and space
        """
        t = t.to(self.device)
        x = x.to(self.device)
        # Compute u_t using the neural network
        # xt = torch.cat([x,t], dim=1).to(self.device)
        xt = torch.cat((x, t), dim=1).to(self.device).requires_grad_(True)  # check if xt as input is OK?
        u = self.u_model(xt, sample=True)
        # u, _ = self.u_model(xt, sample=True)

        if training:
            grads = torch.autograd.grad(u, xt, create_graph=True, retain_graph=True, grad_outputs=torch.ones_like(u))
            u_t = grads[0][:, 1:2]
            u_x = grads[0][:, 0:1]
            u_xx = torch.autograd.grad(u_x, xt, create_graph=True, retain_graph=True, grad_outputs=torch.ones_like(u_x))[0][:, 0:1]

            return u, u_t, u_x, u_xx
        else:
            return u


    def fit(self, T_, A_, O_, K_, weight_ic, weight_bcu, weight_bcd, weight_res, n_epochs=1000,
            lr=1e-3, check_path=None, history_path=None, verbose=True, optimizer_2=None, n2_epochs=5000):

        delete_all_files(cfg.ckpt_path)
        delete_all_files(cfg.his_path)

        # if optimizer_2 is not None:
        #     optimizer2 = optim.LBFGS(self.parameters(), lr=lr / 10)
        #     nepochs = n_epochs + n2_epochs
        # else:
        #     nepochs = n_epochs

        Nc = 2000  # number of collocation points to be evaluated the model; 100
        N0 = 100  # number of initial condition samples; 10
        Nbc = 5760  # number of BC samples; 10
        PDE_X_NUM = 160
        RES_X_NUM = 80
        MAX_TIME_RANGE_IDX = 5759  # int(T_[-1,0]) #max T value. Min is 0, same for K (max is 1.2).
        num_batches = 1

        sigma_i = 1.0  # 1 / (2 * np.pi * 1000) #initial condition uncertainty
        sigma_f = 1.0  # 0.1 #1 / (2 * np.pi * 1.0) #residual uncertainty - initially 1.0
        sigma_bcu = 1.0  # 1 / (2 * np.pi * 1000) # BC uncertainty
        sigma_bcd = 1.0  # 1 / (2 * np.pi * 1000) # BC uncertainty

        best_loss = float('inf')

        # Model optimiser
        optimizer = torch.optim.Adam(self.parameters(), lr=lr, weight_decay=0.0)
        # optimizer = torch.optim.Adam(self.parameters(), lr=0.001, betas=(0.9, 0.999))
        # scheduler = lr_scheduler.ExponentialLR(optimizer, gamma=0.9, verbose=True)
        # optimizer = torch.optim.LBFGS(self.parameters(), lr=0.1, max_iter=1, max_eval=50000, tolerance_change=1.0 * np.finfo(float).eps) #REQUIRES CLOSURE
        history = {
            'epoch': [],
            'elbo': [],
            'kl_div': [],
            'log_lik_i': [],
            'log_lik_f': [],
            'log_lik_bc': [],
            'log_prior': [],
            'log_var_post': []
        }

        self.train()
        for epoch in range(n_epochs):
            optimizer.zero_grad()
            x0 = torch.rand(N0, 1)
            # u0 = initial_solution(x0)
            u0 = abs(O_[0] - A_[0]) * torch.tensor(x0) + min(O_[0], A_[0])

            # ! Initial conditions loss
            u0_hat, _, _, _ = self(torch.zeros_like(x0), x0)  # t=0
            loglik_i = self.gaussian_log_likelihood(u0_hat, u0.to(self.device), sigma_i)

            # ! Collocation Points
            x_rand = torch.rand(Nc, 1)
            t_rand_idx = torch.randint(MAX_TIME_RANGE_IDX, (Nc, 1), device=self.device)
            # t_rand_idx = torch.sort(t_rand_idx[:,0])
            # t_rand = torch.index_select(T_,0,t_rand_idx[:,0])
            tau_rand = torch.index_select(T_, 0, t_rand_idx[:, 0])  # t_rand_idx #lambda_factor * t_rand
            u, u_t, u_x, u_xx = self(tau_rand, x_rand)

            # ! Boundary condition losses
            t_bc = torch.randint(MAX_TIME_RANGE_IDX, (Nbc, 1), device=self.device)
            tau_rand_bc = T_  # torch.index_select(T_,0,t_bc[:,0]) #t_bc #lambda_factor * t_bc
            u_down, _, _, _ = self(tau_rand_bc, torch.zeros_like(tau_rand_bc))
            u_up, _, _, _ = self(tau_rand_bc, torch.ones_like(tau_rand_bc))
            # u_bc = u_down + u_up #= (u_down - torch.index_select(A_,0,t_bc[:,0],)) + (u_up - torch.index_select(O_,0,t_bc[:,0])) #0
            A_sel = torch.index_select(A_, 0, t_bc[:, 0])
            K_sel = torch.index_select(K_, 0, t_bc[:, 0])
            O_sel = torch.index_select(O_, 0, t_bc[:, 0])
            A_u = torch.index_select(A_, 0, t_rand_idx[:, 0])
            K_u = torch.index_select(K_, 0, t_rand_idx[:, 0])
            O_u = torch.index_select(O_, 0, t_rand_idx[:, 0])
            # loglik_bc_d = self.gaussian_log_likelihood(u_down, A_sel, sigma_bcu)
            # loglik_bc_u = self.gaussian_log_likelihood(u_up, O_sel, sigma_bcd)
            loglik_bc_d = self.gaussian_log_likelihood(u_down, A_, sigma_bcu)
            loglik_bc_u = self.gaussian_log_likelihood(u_up, O_, sigma_bcd)
            # loglik_bc = self.gaussian_log_likelihood(u_bc, torch.zeros_like(u_bc, device=self.device), sigma_bc)
            # loglik_bc_r = self.gaussian_log_likelihood(u_right, torch.zeros_like(u_t, device=self.device), sigma_bc)

            # ! Physics log likelihood
            param_k = 16 / 1000  # 1.691 #0.1691 #0.17 #0.1691
            param_h = 1000 / 1000  # 000 #1000/1000
            k = K_u  # K_ #HEATING TEST...
            a = A_u  # A_ #TAMB #FACTORY TEST...
            pde = ((0.910 * 1.960) / param_k) * u_t - u_xx - (0.846 + k ** 2 * 9.8 - (param_h / 1000) * (u - a)) / param_k
            # pde=(u_t - (alpha/lambda_factor)*u_xx)
            loglik_f = self.gaussian_log_likelihood(pde, torch.zeros_like(pde, device=self.device), sigma_f)

            # ! Total log likelihood
            log_likelihood = weight_ic * loglik_i + weight_res * loglik_f + weight_bcu * loglik_bc_u + weight_bcd * loglik_bc_d
            # ? Prior over weights
            log_prior = self.log_prior()
            # ? log of the variational posterior
            log_var_post = self.log_variational_posterior()
            kl_loss = (log_var_post - log_prior) / num_batches
            # ? Negative evidence lower bound
            elbo = kl_loss - log_likelihood
            # kontuz balio negatiboak dauzkate log_prior eta log_likhd

            elbo.backward()
            optimizer.step()

            # ? ===Store history ===
            history['epoch'].append(epoch)
            history['elbo'].append(elbo.item())
            history['kl_div'].append(kl_loss.item())
            history['log_lik_i'].append(loglik_i.item())
            history['log_lik_f'].append(loglik_f.item())
            history['log_lik_bc'].append((loglik_bc_u + loglik_bc_d).item())
            history['log_prior'].append(log_prior.item())
            history['log_var_post'].append(log_var_post.item())

            # ? ===ModelCheckpoint ===
            if check_path is not None and elbo.item() < best_loss:
                best_loss = elbo.item()
                torch.save(self.state_dict(), check_path)
                if verbose:
                    print(f"Epoch {epoch + 1}: loss improved to {best_loss:.6f}")

            # ? === Progress Print ===
            if verbose and (epoch + 1) % 100 == 0:
                print(f"Epoch {epoch + 1}/{n_epochs}, Loss: {elbo.item():.4f}")

        print('** Final loss models: {} **'.format(np.min(history['elbo'])))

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

    # def evaluate(self, x_test, mc_iterations=100):
    #     with torch.no_grad():
    #         outputs, _ = self(x_test, num_samples=mc_iterations)
    #
    #         # Separate mean and variance predictions
    #         pred_means = outputs[..., 0]
    #         pred_vars = outputs[..., 1]
    #
    #         # Epistemic uncertainty (variance of mean predictions)
    #         prediction_mean = pred_means.mean(dim=0)
    #         epistemic_variance = pred_means.var(dim=0)
    #
    #         # Aleatoric uncertainty (average of the predicted variances)
    #         aleatoric_variance = pred_vars.mean(dim=0)
    #
    #         # Total uncertainty (law of total variance)
    #         total_variance = epistemic_variance + aleatoric_variance
    #
    #     return {
    #         'Pred_mean': np.squeeze(prediction_mean),
    #         'Epistemic': np.squeeze(np.sqrt(epistemic_variance)),
    #         'Aleatoric': np.squeeze(np.sqrt(aleatoric_variance)),
    #         'Total_Unc': np.squeeze(np.sqrt(total_variance))
    #     }


    def evaluate(self, tau_test, x_test, mc_iterations=100, res_x_num=80):
        RES_X_NUM = res_x_num
        with torch.no_grad():
            u = np.zeros((mc_iterations, RES_X_NUM))
            tau = torch.tensor([[tau_test]])
            tau = tau.repeat(RES_X_NUM, 1)
            for i in range(mc_iterations):
                u_ = self(tau, x_test, training=False)
                u[i, :] = u_.reshape((RES_X_NUM)).detach().cpu().numpy()

            u_mean = np.mean(u, axis=0)
            u_std = np.std(u, axis=0)
            return u_mean, u_std



