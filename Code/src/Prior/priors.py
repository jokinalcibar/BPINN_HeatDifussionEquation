# from pyro.distributions.torch_distribution import TorchDistribution
# import pyro.distributions as pyro_dist


import numpy as np
import torch
import torch.distributions as dist
from torch.distributions import constraints


class Horseshoe(dist.Distribution):
    arg_constraints = {'scale': constraints.positive}
    has_rsample = True

    def __init__(self, scale, validate_args=False):
        self.scale = scale
        # Create a proper HalfCauchy distribution without validation issues
        self._cauchy = dist.Cauchy(torch.zeros_like(scale), torch.ones_like(scale))
        super().__init__(scale.shape, validate_args=validate_args)

    def log_prob(self, value):
        if self._validate_args:
            self._validate_sample(value)

        scale = self.scale
        xx = (value / scale) ** 2 / 2
        g = 0.5614594835668851  # exp(-0.5772156649015328606)
        b = 1.0420764938351215  # sqrt(2 * (1-g) / (g * (2-g)))
        h_inf = 1.0801359952503342  # (1-g)*(g*g-6*g+12) / (3*g * (2-g)**2 * b)
        q = 20. / 47. * xx ** 1.0919284281983377
        h = 1. / (1 + xx ** (1.5)) + h_inf * q / (1 + q)
        c = -0.5 * np.log(2 * np.pi ** 3) - torch.log(g * scale)
        z = np.log1p(-g) - np.log(g)

        softplus_z_minus_xx = torch.log1p(torch.exp(z - xx / (1 - g)))
        log_term = torch.log(torch.log1p(g / xx - (1 - g) / (h + b * xx) ** 2))

        return -softplus_z_minus_xx + log_term + c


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
        return (torch.log(self.pi * prob1 + (1 - self.pi) * prob2))
