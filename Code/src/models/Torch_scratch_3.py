#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 5/5/25 at 15:52:21

@author: jalcibar
"""
import matplotlib.pyplot as plt
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Normal, Laplace

from Code.src.Prior.priors import *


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
        Forward pass with multiple Monte Carlo samples

        Args:
            x: input tensor
            num_samples: number of Monte Carlo forward passes

        Returns:
            Tuple of (outputs, kl_divergence)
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

    def fit(self, x_tr, y_tr, n_epochs=1000, lr=0.01):

        optimizer = optim.Adam(self.parameters(), lr=lr)

        # Training Loop
        n_samples = 1  # Number of Monte Carlo samples during training

        for epoch in range(n_epochs):
            optimizer.zero_grad()

            # Forward pass with multiple samples
            outputs, kl_div = self(x_tr, num_samples=n_samples)

            # Negative Log Likelihood loss (assuming Gaussian likelihood)
            log_likelihood = Normal(outputs[..., 0].mean(dim=0).unsqueeze(-1), outputs[..., 1].mean(dim=0).unsqueeze(-1)).log_prob(y_tr).sum()

            # ELBO = log likelihood - KL divergence
            elbo = log_likelihood - kl_div / len(x_tr)  # Scale KL div by dataset size
            loss = -elbo  # Minimize negative ELBO

            loss.backward()
            optimizer.step()

            if (epoch + 1) % 100 == 0:
                print(f'Epoch {epoch + 1}/{n_epochs}, Loss: {loss.item():.4f}')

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


def generate_toy_data(n_samples=100):
    """Generate a toy dataset for regression"""
    np.random.seed(42)
    X = np.linspace(-3, 3, n_samples).reshape(-1, 1)
    y = np.sin(X) + 0.3 * np.random.randn(n_samples, 1)
    return X, y


def plot_results(X_tr, y_tr, X_te, y_te, X_plt, pred_mu, epistemic, aleatoric, total_unc):
    plt.figure(figsize=(12, 6))

    # Plot training and test data
    plt.scatter(X_tr.numpy(), y_tr.numpy(), alpha=0.3, label='Training data')
    plt.scatter(X_te.numpy(), y_te.numpy(), alpha=0.3, label='Test data')

    # Plot predicted mean
    plt.plot(X_plt.numpy(), pred_mu.numpy(), 'r-', label='Predicted mean')

    # Plot TOTAL uncertainty (mean ± 2 * total_std)
    plt.fill_between(
        X_plt.reshape(-1).numpy(),
        (pred_mu - 2 * total_unc).reshape(-1).numpy(),
        (pred_mu + 2 * total_unc).reshape(-1).numpy(),
        alpha=0.1, color='r', label='Total uncertainty (2σ)'
    )

    # Plot EPISTEMIC uncertainty (mean ± 2 * epistemic_std)
    plt.fill_between(
        X_plt.reshape(-1).numpy(),
        (pred_mu - 2 * epistemic).reshape(-1).numpy(),
        (pred_mu + 2 * epistemic).reshape(-1).numpy(),
        alpha=0.2, color='b', label='Epistemic uncertainty (2σ)'
    )

    # Plot ALEATORIC uncertainty (mean ± 2 * aleatoric_std)
    plt.fill_between(
        X_plt.reshape(-1).numpy(),
        (pred_mu - 2 * aleatoric).reshape(-1).numpy(),
        (pred_mu + 2 * aleatoric).reshape(-1).numpy(),
        alpha=0.2, color='g', label='Aleatoric uncertainty (2σ)'
    )

    plt.legend(loc='upper left')
    plt.title('Bayesian Neural Network: Predictive Uncertainty Decomposition')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    X, y = generate_toy_data(n_samples=150)
    X_train, y_train = torch.FloatTensor(X[:100]), torch.FloatTensor(y[:100])
    X_test, y_test = torch.FloatTensor(X[100:]), torch.FloatTensor(y[100:])
    X_plot = torch.linspace(-5, 5, 200).reshape(-1, 1)

    # Prior definition
    Lpl_prior = Laplace(0, 1)
    Gauss_prior = Normal(0, 1)

    model = BayesianNeuralNetwork(input_dim=1, hidden_dims=[20, 20], output_dim=2, prior_dist=Lpl_prior)

    model.fit(X_train, y_train, n_epochs=1000)
    results = model.evaluate(X_plot, mc_iterations=30)
    plot_results(
        X_train, y_train, X_test, y_test, X_plot,
        results["Pred_mean"],
        results["Epistemic"],
        results["Aleatoric"],
        results["Total_Unc"]
    )
