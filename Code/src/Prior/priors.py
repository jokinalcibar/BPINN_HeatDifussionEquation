# from pyro.distributions.torch_distribution import TorchDistribution
# import pyro.distributions as pyro_dist


import numpy as np
import torch
import torch.distributions as dist
from torch.distributions import constraints
import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp
from tensorflow_probability.python.layers.util import default_loc_scale_fn

tfd = tfp.distributions
tfpl = tfp.layers
tfb = tfp.bijectors




def isotropic_gaussian_prior(dtype, shape, name, trainable, add_variable_fn):
    distribution = tfd.Normal(loc=tf.zeros(shape, dtype),
                              scale=tf.ones(shape, dtype))
    batch_ndims = tf.size(distribution.batch_shape_tensor())
    return tfd.Independent(distribution,
                           reinterpreted_batch_ndims=batch_ndims)

def isotropic_posterior_fn(scale=1e-5):
    return tfpl.default_mean_field_normal_fn(
        is_singular=False,
        loc_initializer=tf.initializers.zeros(),
        untransformed_scale_initializer=tf.initializers.constant(np.log(np.expm1(scale)))
    )



def laplace_prior(dtype, shape, name, trainable, add_variable_fn):
    return tfd.Independent(
        tfd.Laplace(loc=tf.zeros(shape, dtype),
                    scale=tf.ones(shape, dtype)),
        reinterpreted_batch_ndims=len(shape)
    )



# def laplace_posterior(dtype, shape, name, trainable, add_variable_fn):
#     """Trainable Laplace posterior"""
#     loc = add_variable_fn(
#         name=f'{name}_loc',
#         shape=shape,
#         initializer=tf.keras.initializers.zeros(),
#         dtype=dtype,
#         trainable=trainable
#     )
#
#     untransformed_scale = add_variable_fn(
#         name=f'{name}_untransformed_scale',
#         shape=shape,
#         initializer=tf.keras.initializers.ones(),
#         # initializer=tf.keras.initializers.constant(np.log(np.expm1(1e-3))),
#         dtype=dtype,
#         trainable=trainable
#     )
#
#     scale = tf.nn.softplus(untransformed_scale)
#
#     return tfd.Independent(
#         tfd.Laplace(loc=loc, scale=scale),
#         reinterpreted_batch_ndims=len(shape)
#     )



def laplace_posterior(
        loc_initializer=tf.keras.initializers.RandomNormal(stddev=0.1),
        untransformed_scale_initializer=tf.keras.initializers.RandomNormal(
            mean=-3., stddev=0.1),
        loc_regularizer=None,
        untransformed_scale_regularizer=None,
        loc_constraint=None,
        untransformed_scale_constraint=None):

    loc_scale_fn = default_loc_scale_fn(
        is_singular=False,
        loc_initializer=loc_initializer,
        untransformed_scale_initializer=untransformed_scale_initializer,
        loc_regularizer=loc_regularizer,
        untransformed_scale_regularizer=untransformed_scale_regularizer,
        loc_constraint=loc_constraint,
        untransformed_scale_constraint=untransformed_scale_constraint)

    def _fn(dtype, shape, name, trainable, add_variable_fn):
        loc, scale = loc_scale_fn(dtype, shape, name, trainable, add_variable_fn)
        dist = tfd.Laplace(loc=loc, scale=scale)
        batch_ndims = tf.size(dist.batch_shape_tensor())
        return tfd.Independent(
            dist, reinterpreted_batch_ndims=batch_ndims)

    return _fn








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
