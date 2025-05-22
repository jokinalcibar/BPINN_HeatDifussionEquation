import math

import torch
import torch.distributions as dist
from torch.distributions import Categorical, constraints
#from pyro.distributions.torch_distribution import TorchDistribution
#import pyro.distributions as pyro_dist


class Horseshoe(dist.Distribution):
    def __init__(self, scale=1.0, validate_args=None):
        self.scale = scale
        super().__init__(validate_args=validate_args)

    def rsample(self, sample_shape=torch.Size()):
        # Horseshoe: lambda ~ HalfCauchy(0, scale), weight ~ N(0, lambda^2)
        half_cauchy = dist.HalfCauchy(scale=self.scale)
        lambda_ = half_cauchy.rsample(sample_shape)
        normal = dist.Normal(0, lambda_)
        return normal.rsample()

    def log_prob(self, value):
        # Not trivial to implement; approximate if needed
        raise NotImplementedError("Horseshoe log_prob not implemented")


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


#class GaussianScaleMixture(TorchDistribution):
#    """
#    Mixture of Normal distributions with zero mean and diagonal covariance
#    matrices.
#
#    That is, this distribution is a mixture with K components, where each
#    component distribution is a D-dimensional Normal distribution with zero
#    mean and a D-dimensional diagonal covariance matrix. The K different
#    covariance matrices are controlled by the parameters `coord_scale` and
#    `component_scale`.  That is, the covariance matrix of the k'th component is
#    given by
#
#    Sigma_ii = (component_scale_k * coord_scale_i) ** 2   (i = 1, ..., D)
#
#    where `component_scale_k` is a positive scale factor and `coord_scale_i`
#    are positive scale parameters shared between all K components. The mixture
#    weights are controlled by a K-dimensional vector of softmax logits,
#    `component_logits`. This distribution implements pathwise derivatives for
#    samples from the distribution. This distribution does not currently
#    support batched parameters.
#
#    See reference [1] for details on the implementations of the pathwise
#    derivative. Please consider citing this reference if you use the pathwise
#    derivative in your research.
#
#    [1] Pathwise Derivatives for Multivariate Distributions, Martin Jankowiak &
#    Theofanis Karaletsos. arXiv:1806.01856
#
#    Note that this distribution supports both even and odd dimensions, but the
#    former should be more a bit higher precision, since it doesn't use any erfs
#    in the backward call. Also note that this distribution does not support
#    D = 1.
#
#    :param torch.tensor coord_scale: D-dimensional vector of scales
#    :param torch.tensor component_logits: K-dimensional vector of logits
#    :param torch.tensor component_scale: K-dimensional vector of scale multipliers
#    """
#
#    has_rsample = True
#    arg_constraints = {
#        "component_scale": constraints.positive,
#        "coord_scale": constraints.positive,
#        "component_logits": constraints.real,
#    }
#
#    def __init__(self, coord_scale, component_logits, component_scale):
#        self.dim = coord_scale.size(0)
#        if self.dim < 2:
#            raise NotImplementedError("This distribution does not support D = 1")
#        assert (
#                coord_scale.dim() == 1
#        ), "The coord_scale parameter in GaussianScaleMixture should be D dimensional"
#        assert (
#                component_scale.dim() == 1
#        ), "The component_scale parameter in GaussianScaleMixture should be K dimensional"
#        assert (
#                component_logits.dim() == 1
#        ), "The component_logits parameter in GaussianScaleMixture should be K dimensional"
#        assert (
#                component_logits.shape == component_scale.shape
#        ), "The component_logits and component_scale parameters in GaussianScaleMixture should be K dimensional"
#        self.coord_scale = coord_scale
#        self.component_logits = component_logits
#        self.component_scale = component_scale
#        self.coeffs = self._compute_coeffs()
#        self.categorical = Categorical(logits=component_logits)
#        super().__init__(event_shape=(self.dim,))
#
#    def _compute_coeffs(self):
#        """
#        These coefficients are used internally in the backward call.
#        """
#        dimov2 = int(self.dim / 2)  # this is correct for both even and odd dimensions
#        coeffs = torch.ones(dimov2)
#        for k in range(dimov2 - 1):
#            coeffs[k + 1:] *= self.dim - 2 * (k + 1)
#        return coeffs
#
#    def log_prob(self, value):
#        assert value.dim() == 1 and value.size(0) == self.dim
#        epsilon_sqr = torch.pow(value / self.coord_scale, 2.0).sum()
#        component_scale_log_power = self.component_scale.log() * -self.dim
#        # logits in Categorical is already normalized
#        result = torch.logsumexp(
#            component_scale_log_power
#            + self.categorical.logits
#            + -0.5 * epsilon_sqr / torch.pow(self.component_scale, 2.0),
#            dim=-1,
#        )  # K
#        result -= 0.5 * math.log(2.0 * math.pi) * float(self.dim)
#        result -= self.coord_scale.log().sum()
#        return result
#
#
# D = 3  # dimensionality
# K = 2  # number of mixture components
#
# coord_scale = torch.tensor([1.0, 0.8, 1.2])  # shape (D,)
# component_logits = torch.tensor([0.0, 1.0])  # shape (K,)
# component_scale = torch.tensor([1.0, 2.0])   # shape (K,)
#
# # Instantiate the distribution
# gsm = GaussianScaleMixture(coord_scale, component_logits, component_scale)
#
# # Compute log-probability of the sample
# value = torch.tensor([1.0, 0.5, 0.3], dtype=torch.float32)
# value.dim()
# value.size(0)
# logp = gsm.log_prob(value)
# print("Log-probability:", logp)
#
#
# gssm = pyro_dist.GaussianScaleMixture(coord_scale, component_logits, component_scale)
# gssm.log_prob(value)

