#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 5/9/25 at 12:44:35

@author: jalcibar
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import uncertainty_toolbox as uct
import pandas as pd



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

def Init_HST_1(K, k21=2.32, D_Theta_HST_R=15.1, y=1.6):
    HST_1 = k21*D_Theta_HST_R*pow(K, y)
    return HST_1

def Init_HST_2(K, k21=2.32, D_Theta_HST_R=15.1, y=1.6):
    HST_2 = (k21-1)*D_Theta_HST_R*pow(K, y)
    return HST_2


def Delta_HST1(prev_HST1, K, delta_T, D_Theta_HST_R, y, tau_W, k22, k21):
    kte=delta_T/(k22*tau_W)
    delta_HST1=kte*(k21*D_Theta_HST_R*pow(K,y)-prev_HST1)
    return delta_HST1

def Delta_HST2(prev_HST2, K, delta_T, D_Theta_HST_R, y, tau_TO, k22, k21):
    kte=(k22*delta_T)/tau_TO
    delta_HST2=kte*((k21-1)*D_Theta_HST_R*pow(K,y)-prev_HST2)
    return delta_HST2

def HST_from_TOT(K, v_theta_TOT_meas,
                 D_Theta_TO_R=54.26, D_Theta_HST_R=15.1, tau_TO=266.8,
                 tau_W=9.75, R=9800/842, y=1.6, x=0.8, k11=0.75,
                 k21=2.32, k22=2.05, delta_T=1):
    v_HST1_mTOT=[0]*len(K)
    v_HST2_mTOT=[0]*len(K)
    v_HST_mTOT=[0]*len(K)
    v_D_HST_mTOT=[0]*len(K)

    v_HST1_mTOT[0]=Init_HST_1(K[0], k21, D_Theta_HST_R, y)
    v_HST2_mTOT[0]=Init_HST_2(K[0], k21, D_Theta_HST_R, y)
    v_D_HST_mTOT[0] = v_HST1_mTOT[0] - v_HST2_mTOT[0]
    v_HST_mTOT[0] = v_theta_TOT_meas[0] + v_D_HST_mTOT[0]

    for i in range(len(K)-1):
        v_HST1_mTOT[i+1] = v_HST1_mTOT[i] + Delta_HST1(v_HST1_mTOT[i], K[i+1], delta_T, D_Theta_HST_R, y, tau_W, k22, k21)
        v_HST2_mTOT[i+1] = v_HST2_mTOT[i] + Delta_HST2(v_HST2_mTOT[i], K[i+1], delta_T, D_Theta_HST_R, y, tau_TO, k22, k21)
        v_D_HST_mTOT[i+1] = v_HST1_mTOT[i+1] - v_HST2_mTOT[i+1]
        v_HST_mTOT[i+1] = v_theta_TOT_meas[i+1] + v_D_HST_mTOT[i+1]
    return v_HST_mTOT

def FAA_from_HST(hst):
    result = 2**((hst - 98)/6)
    return result

def collect_artists(plot):
    """
    Collect relevant artists from a figure or axis.

    Parameters:
    plot : matplotlib.figure.Figure or matplotlib.axes.Axes
        The figure or axis object from which to collect artists.

    Returns:
    artists : list
        A list of collected artists.
    """
    artists = []
    if isinstance(plot, mpl.figure.Figure):
        for ax in plot.axes:
            artists.extend(_collect_artists(ax))

    if isinstance(plot, mpl.axes.Axes):
        artists.extend(_collect_artists(plot))

    return artists

def plot_sol_conf_epistemic(results_df,load, img_path=None):
    instants = results_df['Instant'].unique()

    full_mean = None
    full_unc = None
    full_true = None
    full_vanilla = None

    for instant in instants:
        instant_data = results_df[results_df['Instant'] == instant]
        instant_data = instant_data.sort_values('X')

        if full_mean is None:
            full_mean = np.array( instant_data["Pred_mean"] )
            full_true = np.array(instant_data["Ground_truth"])
            full_unc = np.array(instant_data["Total_Unc"])
            full_vanilla = np.array(instant_data["Vanilla"])
        else:
            full_mean = np.vstack( ( full_mean, np.array(instant_data["Pred_mean"]) ) )
            full_true = np.vstack( ( full_true, np.array(instant_data["Ground_truth"]) ) )
            full_unc = np.vstack( ( full_unc, np.array(instant_data["Total_Unc"]) ) )
            full_vanilla = np.vstack((full_vanilla, np.array(instant_data["Vanilla"])))
        if instant % 30 == 0:
            plt.figure(figsize=(12, 8))
            plt.plot(instant_data["X"], instant_data["Ground_truth"], 'r-', linewidth=2, label='Ground Truth')
            plt.plot(instant_data["X"], instant_data["Vanilla"], 'o-', linewidth=2, label='Vanilla PINN')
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
                min(instant_data["Ground_truth"].min(), instant_data["Vanilla"].min(),
                        (instant_data["Pred_mean"] - 2 * instant_data["Total_Unc"]).min()) - 0.1,
                max(instant_data["Ground_truth"].max(), instant_data["Vanilla"].max(),
                    (instant_data["Pred_mean"] + 2 * instant_data["Total_Unc"]).max()) + 0.1
            )
            plt.savefig(f"{img_path}/instant_{instant:.4f}.svg", 
                        bbox_extra_artists=collect_artists(plt),
                        bbox_inches="tight")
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

    if False:
        meanHST = np.full_like(full_mean.T,-666)
        meanFAA = np.full_like(meanHST,-333)
        meanFAA_ACC = np.full_like(meanHST,-1)
        for idx in full_mean:
            print(idx)
        df = pd.DataFrame(full_mean)
        id = 0
        for idx, col in df.items():
            if idx == 'Unnamed: 0':
                continue
            meanHST[:,int(id)] = HST_from_TOT(load, col.to_numpy())
            meanFAA[:,int(id)] = np.array(list(map(FAA_from_HST,meanHST[:,int(id)])))
            meanFAA_ACC[:,int(id)] = np.cumsum(meanFAA[:,int(id)])
            id = id + 1

        plt.figure(figsize=(12, 8))
        plt.title(f'1D HST heatmap', fontsize=14, pad=20)
        plt.ylabel('Position (x)', fontsize=12, labelpad=10)
        plt.xlabel('Time', fontsize=12, labelpad=10)
        # plt.legend(fontsize=10, loc='upper right', framealpha=1)
        im = plt.imshow(meanHST.T, interpolation='nearest', cmap='rainbow',
                        extent=[0, 96, 0, 1.0],
                        origin='lower', aspect='auto')
        cbar = plt.colorbar(im)
        plt.savefig(f"{img_path}/heatmap_hst.svg")

        plt.tight_layout()
        plt.close()


        plt.figure(figsize=(12, 8))
        plt.title(f'1D FAA heatmap', fontsize=14, pad=20)
        plt.ylabel('Position (x)', fontsize=12, labelpad=10)
        plt.xlabel('Time', fontsize=12, labelpad=10)
        #plt.legend(fontsize=10, loc='upper right', framealpha=1)
        im = plt.imshow( meanFAA.T, interpolation='nearest', cmap='rainbow',
                       extent=[0,96, 0, 1.0],
                       origin='lower', aspect='auto')
        cbar = plt.colorbar(im)
        plt.savefig(f"{img_path}/heatmap_faa.svg")
        plt.tight_layout()
        plt.close()
        plt.figure(figsize=(12, 8))
        plt.title(f'1D FAA ACC heatmap', fontsize=14, pad=20)
        plt.ylabel('Position (x)', fontsize=12, labelpad=10)
        plt.xlabel('Time', fontsize=12, labelpad=10)
        #plt.legend(fontsize=10, loc='upper right', framealpha=1)
        im = plt.imshow( meanFAA_ACC.T, interpolation='nearest', cmap='rainbow',
                       extent=[0,96, 0, 1.0],
                       origin='lower', aspect='auto')
        cbar = plt.colorbar(im)
        plt.savefig(f"{img_path}/heatmap_faa_acc.svg")
        plt.tight_layout()
        plt.close()
        plt.figure(figsize=(12, 8))
        plt.title(f'1D vanilla PINN heatmap', fontsize=14, pad=20)
        plt.ylabel('Position (x)', fontsize=12, labelpad=10)
        plt.xlabel('Time', fontsize=12, labelpad=10)
        #plt.legend(fontsize=10, loc='upper right', framealpha=1)
        im = plt.imshow( full_vanilla.T, interpolation='nearest', cmap='rainbow',
                       extent=[0,96, 0, 1.0],
                       origin='lower', aspect='auto')
        cbar = plt.colorbar(im)
        plt.savefig(f"{img_path}/heatmap_vanilla.svg")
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
