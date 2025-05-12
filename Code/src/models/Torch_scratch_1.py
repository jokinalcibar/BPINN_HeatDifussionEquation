#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 5/5/25 at 15:52:21

@author: jalcibar
"""
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Normal


class BayesianLinear(nn.Module):
    """
    Bayesian Linear Layer that uses weight distributions instead of point estimates
    """

    def __init__(self, in_features, out_features, prior_sigma=1.0):
        super(BayesianLinear, self).__init__()

        # Weight parameters (mean and variance for weight distributions)
        self.weight_mu = nn.Parameter(torch.Tensor(out_features, in_features).normal_(0, 0.1))
        self.weight_rho = nn.Parameter(torch.Tensor(out_features, in_features).normal_(-3, 0.1))

        # Bias parameters (mean and variance for bias distributions)
        self.bias_mu = nn.Parameter(torch.Tensor(out_features).normal_(0, 0.1))
        self.bias_rho = nn.Parameter(torch.Tensor(out_features).normal_(-3, 0.1))

        # Prior distributions
        self.prior_sigma = prior_sigma
        self.weight_prior = Normal(0, prior_sigma)
        self.bias_prior = Normal(0, prior_sigma)

        # Initilize log_prior and log_posterior
        self.log_prior = 0
        self.log_posterior = 0

    def forward(self, x):
        # Convert rho to sigma using softplus to ensure positivity
        weight_sigma = torch.log(1 + torch.exp(self.weight_rho))
        bias_sigma = torch.log(1 + torch.exp(self.bias_rho))

        # Sample weights and bias from their distributions
        weight_epsilon = torch.randn_like(self.weight_mu)
        bias_epsilon = torch.randn_like(self.bias_mu)

        weight = self.weight_mu + weight_epsilon * weight_sigma
        bias = self.bias_mu + bias_epsilon * bias_sigma

        # Calculate log probabilities for the KL divergence
        self.log_prior = self.weight_prior.log_prob(weight).sum() + self.bias_prior.log_prob(bias).sum()

        weight_posterior = Normal(self.weight_mu, weight_sigma)
        bias_posterior = Normal(self.bias_mu, bias_sigma)
        self.log_posterior = weight_posterior.log_prob(weight).sum() + bias_posterior.log_prob(bias).sum()

        # Standard linear operation
        return F.linear(x, weight, bias)

    def kl_divergence(self):
        """
        Calculate KL divergence between posterior and prior distributions
        """
        return self.log_posterior - self.log_prior


class BayesianNeuralNetwork(nn.Module):
    """
    Bayesian Neural Network implementation with multiple Bayesian Linear layers
    """

    def __init__(self, input_dim, hidden_dims, output_dim, prior_sigma=1.0):
        super(BayesianNeuralNetwork, self).__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim

        # Create a list of BayesianLinear layers
        layer_sizes = [input_dim] + hidden_dims + [output_dim]
        self.layers = nn.ModuleList([
            BayesianLinear(layer_sizes[i], layer_sizes[i + 1], prior_sigma)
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

            outputs[i] = current_x

        kl_divergence = 0
        for layer in self.layers:
            kl_divergence += layer.kl_divergence()

        return outputs, kl_divergence

    def predict(self, x, num_samples=10):
        """
        Make predictions with uncertainty estimates

        Args:
            x: input tensor
            num_samples: number of Monte Carlo samples

        Returns:
            Tuple of (mean, variance) of predictions
        """
        with torch.no_grad():
            outputs, _ = self(x, num_samples=num_samples)
            mean = outputs.mean(dim=0)
            variance = outputs.var(dim=0)
            return mean, variance

    def fit(self, x_tr, y_tr, n_epochs=1000, lr=0.01):

        optimizer = optim.Adam(model.parameters(), lr=lr)

        # Training Loop
        n_samples = 3  # Number of Monte Carlo samples during training

        for epoch in range(n_epochs):
            optimizer.zero_grad()

            # Forward pass with multiple samples
            outputs, kl_div = self(x_tr, num_samples=n_samples)

            # Negative Log Likelihood loss (assuming Gaussian likelihood)
            log_likelihood = Normal(outputs.mean(dim=0), 0.1).log_prob(y_tr).sum()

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

            # Epistemic uncertainty
            prediction_mean = outputs.mean(dim=0)
            epistemic_variance = outputs.var(dim=0)

            # Aleatoric uncertainty (average of the model's predicted variances)
            # aleatoric_variance = np.mean(aleatoric_variances, axis=1)

            # Total uncertainty (law of total variance)
            total_variance = epistemic_variance #+ aleatoric_variance

        return {
            'Pred_mean': np.squeeze(prediction_mean),
            'Epistemic': np.squeeze(np.sqrt(epistemic_variance)),
            # 'Aleatoric': np.squeeze(np.sqrt(aleatoric_variance)),
            'Total_Unc': np.squeeze(np.sqrt(total_variance))
        }


def generate_toy_data(n_samples=100):
    """Generate a toy dataset for regression"""
    np.random.seed(42)
    X = np.linspace(-3, 3, n_samples).reshape(-1, 1)
    y = np.sin(X) + 0.3 * np.random.randn(n_samples, 1)
    return X, y


def plot_results(X_tr, y_tr, X_te, y_te, X_plt, pred_mu, pred_sigma):
    plt.figure(figsize=(10, 6))
    plt.scatter(X_tr.numpy(), y_tr.numpy(), alpha=0.3, label='Training data')
    plt.scatter(X_te.numpy(), y_te.numpy(), alpha=0.3, label='Test data')
    plt.plot(X_plt.numpy(), pred_mu.numpy(), 'r-', label='Predicted mean')

    # Plot uncertainty as shaded area (mean ± 2*std)
    pred_std = torch.sqrt(pred_sigma)
    plt.fill_between(
        X_plot.reshape(-1).numpy(),
        (pred_mu - 2 * pred_std).reshape(-1).numpy(),
        (pred_mu + 2 * pred_std).reshape(-1).numpy(),
        alpha=0.2, color='r', label='Uncertainty (2 std)'
    )

    plt.legend()
    plt.title('Bayesian Neural Network Regression with Uncertainty')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    X, y = generate_toy_data(n_samples=150)
    X_train, y_train = torch.FloatTensor(X[:100]), torch.FloatTensor(y[:100])
    X_test, y_test = torch.FloatTensor(X[100:]), torch.FloatTensor(y[100:])
    X_plot = torch.linspace(-5, 5, 200).reshape(-1, 1)

    model = BayesianNeuralNetwork(input_dim=1, hidden_dims=[20, 20], output_dim=1, prior_sigma=0.1)
    model.fit(X_train, y_train)
    results = model.evaluate(X_plot, mc_iterations=30)
    plot_results(X_train, y_train, X_test, y_test, X_plot, results["Pred_mean"], results["Total_Unc"])





