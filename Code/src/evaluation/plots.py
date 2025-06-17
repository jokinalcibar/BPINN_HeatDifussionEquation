#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 5/9/25 at 12:44:35

@author: jalcibar
"""
import matplotlib.pyplot as plt
import numpy as np
import uncertainty_toolbox as uct



def plot_training_history(history, save_fig_path):
    fig = plt.figure(figsize=(10, 6))

    plt.plot(history['epoch'], history['elbo'], label='Total Loss (-ELBO)', linewidth=2)
    plt.plot(history['epoch'], history['log_lik_i'], '--', label='Initial Condition')
    plt.plot(history['epoch'], history['log_lik_f'], '--', label='PDE Residual')
    plt.plot(history['epoch'], history['log_lik_bc'], '--', label='Boundary Condition')
    plt.plot(history['epoch'], history['log_prior'], '--', label='Log Prior')
    plt.plot(history['epoch'], history['log_var_post'], '--', label='Log Variational Posterior')
    plt.plot(history['epoch'], history['kl_div'], label='KL Divergence')

    plt.xlabel('Epoch')
    plt.ylabel('Value')
    plt.title('Training History')
    plt.legend()
    plt.grid(True)
    fig.savefig(f"{save_fig_path}/training_losses.svg")
    # plt.show()
    plt.close(fig)


def plot_sol_conf(results_df, img_path=None):
    instants = results_df['Instant'].unique()
 
    full_mean = None
    full_true = None
    

    for instant in instants:
        instant_data = results_df[results_df['Instant'] == instant]
        instant_data = instant_data.sort_values('X')

        if full_mean is None:
            full_mean = np.array( instant_data["Pred_mean"] )
            full_true = np.array(instant_data["Ground_truth"])
        else:
            full_mean = np.vstack( ( full_mean, np.array(instant_data["Pred_mean"]) ) )
            full_true = np.vstack( ( full_mean, np.array(instant_data["Ground_truth"]) ) )
        

        plt.figure(figsize=(12, 8))
        plt.plot(instant_data["X"], instant_data["Ground_truth"], 'r-', linewidth=2, label='Ground Truth')
        plt.plot(instant_data["X"], instant_data["Pred_mean"], 'b-', linewidth=2, label='Predictive Mean')
        plt.fill_between(
            instant_data["X"],
            instant_data['Pred_mean'] - 2 * instant_data['Epistemic'],
            instant_data['Pred_mean'] + 2 * instant_data['Epistemic'],
            alpha=0.2, color='blue', linewidth=0.5,
            label='Epistemic Unc. (2σ)'
        )
        plt.fill_between(
            instant_data["X"],
            instant_data['Pred_mean'] - 2 * instant_data['Aleatoric'],
            instant_data['Pred_mean'] + 2 * instant_data['Aleatoric'],
            alpha=0.2, color='green', linewidth=0.5,
            label='Aleatoric Unc. (2σ)'
        )
        plt.fill_between(
            instant_data["X"],
            instant_data['Pred_mean'] - 2 * instant_data['Total_Unc'],
            instant_data['Pred_mean'] + 2 * instant_data['Total_Unc'],
            alpha=0.1, color='red', edgecolor='darkred', linewidth=0.5,
            label='Total Unc. (2σ)'
        )

        plt.title(f'1D Heat Equation at t = {instant:.1e}', fontsize=14, pad=20)
        plt.xlabel('Position (x)', fontsize=12, labelpad=10)
        plt.ylabel('Temperature', fontsize=12, labelpad=10)
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.legend(fontsize=10, loc='upper right', framealpha=1)
        plt.xlim(instant_data["X"].min(), instant_data["X"].max())
        plt.ylim(
            min(instant_data["Ground_truth"].min(), (instant_data["Pred_mean"] - 2 * instant_data["Total_Unc"]).min()) - 0.1,
            max(instant_data["Ground_truth"].max(), (instant_data["Pred_mean"] + 2 * instant_data["Total_Unc"]).max()) + 0.1
        )
        plt.savefig(f"{img_path}/instant_{instant:.4f}.svg")
        plt.tight_layout()
        plt.close()
    plt.figure(figsize=(12, 8))
    plt.title(f'1D Heat Equation heatmap', fontsize=14, pad=20)
    plt.xlabel('Position (x)', fontsize=12, labelpad=10)
    plt.ylabel('Time', fontsize=12, labelpad=10)
    #plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(fontsize=10, loc='upper right', framealpha=1)
    im = plt.imshow(full_mean.T)
    cbar = plt.colorbar(im)
    #plt.xlim(instant_data["X"].min(), instant_data["X"].max())
    #plt.ylim(
    #    min(instant_data["Ground_truth"].min(), (instant_data["Pred_mean"] - 2 * instant_data["Total_Unc"]).min()) - 0.1,
    #    max(instant_data["Ground_truth"].max(), (instant_data["Pred_mean"] + 2 * instant_data["Total_Unc"]).max()) + 0.1
    #)
    plt.savefig(f"{img_path}/heatmap.svg")
    plt.tight_layout()
    plt.close()

def plot_sol_conf_epistemic(results_df, img_path=None):
    instants = results_df['Instant'].unique()

    full_mean = None
    full_unc = None
    full_true = None


    for instant in instants:
        instant_data = results_df[results_df['Instant'] == instant]
        instant_data = instant_data.sort_values('X')

        if full_mean is None:
            full_mean = np.array( instant_data["Pred_mean"] )
            full_true = np.array(instant_data["Ground_truth"])
            full_unc = np.array(instant_data["Total_Unc"])
        else:
            full_mean = np.vstack( ( full_mean, np.array(instant_data["Pred_mean"]) ) )
            full_true = np.vstack( ( full_true, np.array(instant_data["Ground_truth"]) ) )
            full_unc = np.vstack( ( full_unc, np.array(instant_data["Total_Unc"]) ) )


        plt.figure(figsize=(12, 8))
        plt.plot(instant_data["X"], instant_data["Ground_truth"], 'r-', linewidth=2, label='Ground Truth')
        plt.plot(instant_data["X"], instant_data["Pred_mean"], 'b-', linewidth=2, label='Predictive Mean')
        plt.fill_between(
            instant_data["X"],
            instant_data['Pred_mean'] - 2 * instant_data['Total_Unc'],
            instant_data['Pred_mean'] + 2 * instant_data['Total_Unc'],
            alpha=0.1, color='blue', edgecolor='darkblue', linewidth=0.5,
            label='Total Unc. (2σ)'
        )

        plt.title(f'1D Heat Equation at t = {instant:.1e}', fontsize=14, pad=20)
        plt.xlabel('Position (x)', fontsize=12, labelpad=10)
        plt.ylabel('Temperature', fontsize=12, labelpad=10)
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.legend(fontsize=10, loc='upper right', framealpha=1)
        plt.xlim(instant_data["X"].min(), instant_data["X"].max())
        plt.ylim(
            min(instant_data["Ground_truth"].min(), (instant_data["Pred_mean"] - 2 * instant_data["Total_Unc"]).min()) - 0.1,
            max(instant_data["Ground_truth"].max(), (instant_data["Pred_mean"] + 2 * instant_data["Total_Unc"]).max()) + 0.1
        )
        plt.savefig(f"{img_path}/instant_{instant:.4f}.svg")
        plt.tight_layout()
        plt.close()
    plt.figure(figsize=(12, 8))
    plt.title(f'1D Heat Equation heatmap', fontsize=14, pad=20)
    plt.ylabel('Position (x)', fontsize=12, labelpad=10)
    plt.xlabel('Time', fontsize=12, labelpad=10)
    #plt.legend(fontsize=10, loc='upper right', framealpha=1)
    im = plt.imshow(full_mean.T, interpolation='nearest', cmap='rainbow', 
                   extent=[0,96, 0, 1.0], 
                   origin='lower', aspect='auto')
    cbar = plt.colorbar(im)
    plt.savefig(f"{img_path}/heatmap.svg")
    plt.tight_layout()
    plt.close()

    plt.figure(figsize=(12, 8))
    plt.title(f'1D Heat FEM heatmap', fontsize=14, pad=20)
    plt.ylabel('Position (x)', fontsize=12, labelpad=10)
    plt.xlabel('Time', fontsize=12, labelpad=10)
    #plt.legend(fontsize=10, loc='upper right', framealpha=1)
    im = plt.imshow(full_true.T, interpolation='nearest', cmap='rainbow', 
                   extent=[0,96, 0, 1.0], 
                   origin='lower', aspect='auto')
    cbar = plt.colorbar(im)
    plt.savefig(f"{img_path}/heatmap_fem.svg")
    plt.tight_layout()
    plt.close()

    plt.figure(figsize=(12, 8))
    plt.title(f'1D Heat uncertainty heatmap', fontsize=14, pad=20)
    plt.ylabel('Position (x)', fontsize=12, labelpad=10)
    plt.xlabel('Time', fontsize=12, labelpad=10)
    #plt.legend(fontsize=10, loc='upper right', framealpha=1)
    im = plt.imshow(full_unc.T, interpolation='nearest', cmap='rainbow', 
                   extent=[0,96, 0, 1.0], 
                   origin='lower', aspect='auto')
    cbar = plt.colorbar(im)
    plt.savefig(f"{img_path}/heatmap_std.svg")
    plt.tight_layout()
    plt.close()

    plt.figure(figsize=(12, 8))
    plt.title(f'1D Heat difference heatmap', fontsize=14, pad=20)
    plt.ylabel('Position (x)', fontsize=12, labelpad=10)
    plt.xlabel('Time', fontsize=12, labelpad=10)
    #plt.legend(fontsize=10, loc='upper right', framealpha=1)
    im = plt.imshow( abs(full_true-full_mean).T, interpolation='nearest', cmap='rainbow', 
                   extent=[0,96, 0, 1.0], 
                   origin='lower', aspect='auto')
    cbar = plt.colorbar(im)
    plt.savefig(f"{img_path}/heatmap_diff.svg")
    plt.tight_layout()
    plt.close()

    uerror = np.clip(abs(full_true-full_mean)-(2*full_unc),0,None) 
    npicp = np.count_nonzero( uerror )
    plt.figure(figsize=(12, 8))
    plt.title(f'1D Heat difference heatmap with uncertainty ' + str(npicp), fontsize=14, pad=20)
    plt.ylabel('Position (x)', fontsize=12, labelpad=10)
    plt.xlabel('Time', fontsize=12, labelpad=10)
    #plt.legend(fontsize=10, loc='upper right', framealpha=1)
    im = plt.imshow( uerror.T, interpolation='nearest', cmap='rainbow', 
                   extent=[0,96, 0, 1.0], 
                   origin='lower', aspect='auto')
    cbar = plt.colorbar(im)
    plt.savefig(f"{img_path}/heatmap_udiff.svg")
    plt.tight_layout()
    plt.close()

    return np.max( abs(full_true-full_mean) ),np.mean( abs(full_true-full_mean) )


def model_cal_sharp(results_df, results_path):
    # Assuming uct.viz.set_style() sets the desired style for both subplots
    uct.viz.update_rc('figure.dpi', 130)
    uct.viz.update_rc('text.usetex', False)

    # Create a figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.7, 4.29))

    uct.viz.plot_calibration(results_df["Pred_mean"].values[::], results_df["Total_Unc"].values[::],
                             results_df["Ground_truth"].values[::], ax=ax1)
    ax1.set_title('Model Calibration')

    uct.viz.plot_sharpness(results_df["Total_Unc"].values[::], ax=ax2, n_subset=20)
    ax2.set_title('Model Sharpness')

    # Adjust layout and save the figure
    plt.tight_layout()
    plt.savefig(f"{results_path}/model_cal_sharp.svg")
    plt.close(fig)


def metrics_image(df_metrics, results_path):
    cell_values = np.array([[round(x, 4) if isinstance(x, float) else x for x in row] for row in df_metrics.values])
    fig, ax = plt.subplots(figsize=(8, 10))  # Adjust the figsize as needed
    ax.axis('off')
    table = ax.table(cellText=cell_values, colLabels=df_metrics.columns, loc='center',
                     cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1.2, 1.2)  # Adjust scaling as needed for table appearance
    fig.savefig(f"{results_path}")
    plt.close(fig)
