#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 4/1/24 at 17:35:24

@author: jalcibar
"""
import matplotlib.pyplot as plt
import seaborn as sns
# %% imports
import tensorflow as tf
import tensorflow_probability as tfp
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

tfd = tfp.distributions
tfpl = tfp.layers
print(f"TF version {tf.__version__}")
print(f"TFP version {tfp.__version__}")


def plot_weight_posteriors(names, qm_vals, qs_vals, save_fig_path, fname):
    """
    Save a PNG plot with distributions of weight means and stddevs.

    Args:
      names: A Python `iterable` of `str` variable names.
      qm_vals: A Python `iterable`, the same length as `names`,
        whose elements are Numpy `array`s, of any shape, containing
        posterior means of weight variables.
      qs_vals: A Python `iterable`, the same length as `names`,
        whose elements are Numpy `array`s, of any shape, containing
        posterior standard deviations of weight variables.
      save_fig_path: The directory path where the figure will be saved.
      fname: The file name for the saved figure.
    """
    fig, axs = plt.subplots(nrows=1, ncols=2, figsize=(12, 6))

    # Plotting distribution of weight means using KDE with filled area
    for n, qm in zip(names, qm_vals):
        sns.kdeplot(qm.reshape([-1]), ax=axs[0], fill=True, label=n)  # Added fill=True
    axs[0].set_title('Weight Means')
    # axs[0].set_xlim([-1.5, 1.5])
    axs[0].legend()

    # Plotting distribution of weight stddevs using KDE with filled area
    for n, qs in zip(names, qs_vals):
        sns.kdeplot(qs.reshape([-1]), ax=axs[1], fill=True)  # Added fill=True
    axs[1].set_title('Weight Stddevs')
    # axs[1].set_xlim([0, 2.])

    plt.tight_layout()
    # plt.savefig(f"{save_fig_path}/{fname}.png")  # Save the figure to the specified path
    plt.show()
    plt.close(fig)  # Close the plot to free up memory



# def plot_weight_posteriors(names, qm_vals, qs_vals, fname):
#     fig = figure.Figure(figsize=(6, 3))
#     canvas = backend_agg.FigureCanvasAgg(fig)
#
#     ax = fig.add_subplot(1, 2, 1)
#     for n, qm in zip(names, qm_vals):
#         sns.distplot(qm.flatten(), ax=ax, label=n)
#     ax.set_title("weight means")
#     ax.set_xlim([-1.5, 1.5])
#     ax.legend()
#
#     ax = fig.add_subplot(1, 2, 2)
#     for n, qs in zip(names, qs_vals):
#         sns.distplot(qs.flatten(), ax=ax)
#     ax.set_title("weight stddevs")
#     ax.set_xlim([0, 1.])
#
#     fig.tight_layout()
#     canvas.print_figure(fname, format="png")
#     print("saved {}".format(fname))


np.random.seed(42)

# Generate three sets of weights with different distributions
# Layer 1: Normal distribution with mean 0 and std 0.5
layer1_means = np.random.normal(0, 0.5, size=1000)
layer1_stds = np.abs(np.random.normal(0.3, 0.1, size=1000))

# Layer 2: Normal distribution with mean 0.5 and std 0.3
layer2_means = np.random.normal(0.5, 0.3, size=1000)
layer2_stds = np.abs(np.random.normal(0.5, 0.15, size=1000))

# Layer 3: Mixture of two normals for means
layer3_means = np.concatenate([
    np.random.normal(-0.5, 0.2, size=500),
    np.random.normal(0.5, 0.2, size=500)
])
layer3_stds = np.abs(np.random.normal(0.7, 0.2, size=1000))

# Prepare inputs for the plotting function
names = ['Layer 1', 'Layer 2', 'Layer 3']
qm_vals = [layer1_means, layer2_means, layer3_means]
qs_vals = [layer1_stds, layer2_stds, layer3_stds]


# Create output directory if it doesn't exist
output_dir = "weight_plots"

# Call the plotting function
plot_weight_posteriors(names, qm_vals, qs_vals, output_dir, "weight_distributions")