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
from matplotlib.gridspec import GridSpec

def plot_training_history_PINN_TF(history, save_fig_path):
    fig = plt.figure(figsize=(10, 6))

    epochs = range(1, len(history['loss']) + 1)

    plt.plot(epochs, history['loss'], label='Total Loss', linewidth=2)
    plt.plot(epochs, history['loss_initial'], '--', label='Initial Condition Loss')
    plt.plot(epochs, history['loss_pde'], '--', label='PDE Loss')
    plt.plot(epochs, history['loss_boundary'], '--', label='Boundary Condition Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss Value')
    plt.title('PINN Training History')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    fig.savefig(f"{save_fig_path}/training_losses.svg", dpi=300, bbox_inches='tight')
    plt.close(fig)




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


def plot_training_history_TF(history, save_fig_path):
    fig = plt.figure(figsize=(10, 6))

    epochs = range(1, len(history['elbo']) + 1)

    plt.plot(epochs, history['elbo'], label='Training ELBO', linewidth=2)
    plt.plot(epochs, history['log_lik_i'], '--', label='Initial Condition Likelihood')
    plt.plot(epochs, history['log_lik_f'], '--', label='PDE Likelihood')
    plt.plot(epochs, history['log_lik_bc'], '--', label='Boundary Condition Likelihood')
    plt.xlabel('Epoch')
    plt.ylabel('Value')
    plt.title('Training History')
    plt.legend()
    plt.grid(True)
    fig.savefig(f"{save_fig_path}/training_losses.svg")
    # plt.show()
    plt.close(fig)

def plot_training_history_MCD_TF(history, save_fig_path):
    fig = plt.figure(figsize=(10, 6))

    epochs = range(1, len(history['loss']) + 1)

    plt.plot(epochs, history['loss'], label='Training NLL', linewidth=2)
    plt.plot(epochs, history['log_lik_i'], '--', label='Initial Condition Likelihood')
    plt.plot(epochs, history['log_lik_f'], '--', label='PDE Likelihood')
    plt.plot(epochs, history['log_lik_bc'], '--', label='Boundary Condition Likelihood')
    plt.xlabel('Epoch')
    plt.ylabel('Value')
    plt.title('Training History')
    plt.legend()
    plt.grid(True)
    fig.savefig(f"{save_fig_path}/training_losses.svg")
    # plt.show()
    plt.close(fig)


def plot_training_history_MCD(history, save_fig_path):
    fig = plt.figure(figsize=(10, 6))

    plt.plot(history['epoch'], history['loss'], label='Total Loss (-ELBO)', linewidth=2)
    plt.plot(history['epoch'], history['mse_i'], '--', label='Initial Condition')
    plt.plot(history['epoch'], history['mse_f'], '--', label='PDE Residual')
    plt.plot(history['epoch'], history['mse_bc'], '--', label='Boundary Condition')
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

        plt.title(f'1D Heat Equation at t = {instant:.1e}', fontsize=28, pad=20)
        plt.xlabel('Position (x)', fontsize=24, labelpad=5)
        plt.ylabel('Temperature', fontsize=24, labelpad=5)
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.legend(fontsize=20, loc='upper right', framealpha=1)
        plt.xlim(instant_data["X"].min(), instant_data["X"].max())
        plt.ylim(
            min(instant_data["Ground_truth"].min(), (instant_data["Pred_mean"] - 2 * instant_data["Total_Unc"]).min()) - 0.1,
            max(instant_data["Ground_truth"].max(), (instant_data["Pred_mean"] + 2 * instant_data["Total_Unc"]).max()) + 0.1
        )
        plt.tight_layout(pad=0)
        plt.savefig(f"{img_path}/instant_{instant:.4f}.svg")
        plt.close()
    plt.figure(figsize=(12, 8))
    #plt.title(f'1D Heat Equation heatmap', fontsize=32, pad=20)
    plt.xlabel('Position (x)', fontsize=24, labelpad=5)
    plt.ylabel('Time (hours)', fontsize=24, labelpad=5)
    #plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(fontsize=10, loc='upper right', framealpha=1)
    im = plt.imshow(full_mean.T)
    cbar = plt.colorbar(im)
    #plt.xlim(instant_data["X"].min(), instant_data["X"].max())
    #plt.ylim(
    #    min(instant_data["Ground_truth"].min(), (instant_data["Pred_mean"] - 2 * instant_data["Total_Unc"]).min()) - 0.1,
    #    max(instant_data["Ground_truth"].max(), (instant_data["Pred_mean"] + 2 * instant_data["Total_Unc"]).max()) + 0.1
    #)
    plt.tight_layout(pad=0)
    plt.savefig(f"{img_path}/heatmap.svg")
    plt.tight_layout(pad=0)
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

def plot_data(TOT,Tamb,Load,Time,img_path=None):
    fig, ax = plt.subplots(figsize=(12, 8))
    #plt.title(f'1D Heat Equation heatmap', fontsize=22, pad=20)
    ax.set_ylim([20,55])
    axt = ax.twinx()
    axt.set_ylim([0,0.4])
    l1 = axt.plot(Time, Load, label=r"$K(t)$",color='purple')
    axt.set_ylabel("Load Factor(K(t)) (p.u.)", fontsize=28, labelpad=5)
    l2 = ax.plot(Time,TOT, label=r"$\Theta_{TO}(t)$",color='red')
    l3 = ax.plot(Time,Tamb, label=r"$\Theta_A(t)$",color='blue')
    ax.set_ylabel(r"Temperature ($\circ C$)", fontsize=28, labelpad=5)
    ax.set_xlabel('Time (hours)', fontsize=28, labelpad=5)
    lns = l1 + l2 + l3
    labs = [l.get_label() for l in lns]
    ax.legend(lns, labs, fontsize=24, loc='upper center',ncols=3)#, framealpha=1)
    fig.tight_layout(pad=0)
    #fig.show()
    fig.savefig(f"{img_path}/TimeSeries.svg",bbox_inches='tight',pad_inches = 0)
    #fig.close()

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
        if True: #instant % 20 == 0:
            plt.figure(figsize=(12, 8))
            plt.plot(instant_data["X"], instant_data["Ground_truth"], 'r-', linewidth=2, label='Ground Truth')
            plt.plot(instant_data["X"], instant_data["Vanilla"], 'g-', linewidth=2, label='Vanilla PINN')
            plt.plot(instant_data["X"], instant_data["Pred_mean"], 'b-', linewidth=2, label='Predictive Mean')
            plt.fill_between(
                instant_data["X"],
                instant_data['Pred_mean'] - 2 * instant_data['Total_Unc'],
                instant_data['Pred_mean'] + 2 * instant_data['Total_Unc'],
                alpha=0.1, color='blue', edgecolor='darkblue', linewidth=0.5,
                label='Total Unc. (2σ)'
            )

            plt.title(f'1D Heat Equation at t = {instant/60:.2f} (hours)', fontsize=28, pad=20)
            plt.xlabel('Position (x)', fontsize=28, labelpad=5)
            plt.ylabel(r'Temperature ($\circ C$)', fontsize=28, labelpad=5)
            plt.grid(True, linestyle='--', alpha=0.5)
            plt.legend(fontsize=28, loc='best', framealpha=1)
            plt.xlim(instant_data["X"].min(), instant_data["X"].max())
            plt.ylim(
                min(instant_data["Ground_truth"].min(), instant_data["Vanilla"].min(),
                        (instant_data["Pred_mean"] - 2 * instant_data["Total_Unc"]).min()) - 0.1,
                max(instant_data["Ground_truth"].max(), instant_data["Vanilla"].max(),
                    (instant_data["Pred_mean"] + 2 * instant_data["Total_Unc"]).max()) + 0.1
            )
            plt.tight_layout(pad=0)
            plt.savefig(f"{img_path}/instant_{instant:.2f}.svg", 
                        bbox_extra_artists=collect_artists(plt),
                        bbox_inches="tight")
            plt.close()

    plt.figure(figsize=(12, 8))
    #plt.title(f'1D Heat Equation heatmap', fontsize=22, pad=20)
    plt.ylabel('Position (x)', fontsize=28, labelpad=5)
    plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
    #plt.legend(fontsize=10, loc='upper right', framealpha=1)
    im = plt.imshow(full_mean.T, interpolation='nearest', cmap='rainbow', 
                   extent=[0,96, 0, 1.0], 
                   origin='lower', aspect='auto')
    cbar = plt.colorbar(im,pad=0.04)
    cbar.set_label(r"Temperature ($\circ C$)",fontsize=28)
    plt.tight_layout(pad=0)
    plt.savefig(f"{img_path}/heatmap.svg")
    plt.close()

    plt.figure(figsize=(12, 8))
    #plt.title(f'1D Heat FEM heatmap', fontsize=22, pad=20)
    plt.ylabel('Position (x)', fontsize=28, labelpad=5)
    plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
    im = plt.imshow(full_true.T, interpolation='nearest', cmap='rainbow',
                   extent=[0,96, 0, 1.0], 
                   origin='lower', aspect='auto')
    cbar = plt.colorbar(im)
    cbar.set_label(r"Temperature ($\circ C$)",fontsize=28)
    plt.tight_layout(pad=0)
    plt.savefig(f"{img_path}/heatmap_fem.svg")
    plt.close()

    plt.figure(figsize=(12, 8))
    #plt.title(f'1D Heat vanilla PINN diff heatmap', fontsize=22, pad=20)
    plt.ylabel('Position (x)', fontsize=28, labelpad=5)
    plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
    #plt.legend(fontsize=10, loc='upper right', framealpha=1)
    im = plt.imshow(abs(full_true - full_vanilla).T, interpolation='nearest', cmap='rainbow', 
                   extent=[0,96, 0, 1.0], 
                   origin='lower', aspect='auto')
    cbar = plt.colorbar(im)
    cbar.set_label(r"Temperature ($\circ C$)",fontsize=28)
    plt.tight_layout(pad=0)
    plt.savefig(f"{img_path}/heatmap_vdiff.svg")
    plt.close()
    
    plt.figure(figsize=(12, 8))
    #plt.title(f'1D Heat vanilla PINN heatmap', fontsize=22, pad=20)
    plt.ylabel('Position (x)', fontsize=28, labelpad=5)
    plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
    #plt.legend(fontsize=10, loc='upper right', framealpha=1)
    im = plt.imshow(full_vanilla.T, interpolation='nearest', cmap='rainbow', 
                   extent=[0,96, 0, 1.0], 
                   origin='lower', aspect='auto')
    cbar = plt.colorbar(im)
    cbar.set_label(r"Temperature ($\circ C$)",fontsize=28)
    plt.tight_layout(pad=0)
    plt.savefig(f"{img_path}/heatmap_v.svg")
    plt.close()

    plt.figure(figsize=(12, 8))
    #plt.title(f'1D Heat BPINN uncertainty heatmap ' + str(np.max(full_unc)), fontsize=22, pad=20)
    plt.ylabel('Position (x)', fontsize=28, labelpad=5)
    plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
    #plt.legend(fontsize=10, loc='upper right', framealpha=1)
    im = plt.imshow(full_unc.T, interpolation='nearest', cmap='rainbow', 
                   extent=[0,96, 0, 1.0], 
                   origin='lower', aspect='auto')
    cbar = plt.colorbar(im)
    cbar.set_label(r"Temperature ($\circ C$)",fontsize=28)
    plt.tight_layout(pad=0)
    plt.savefig(f"{img_path}/heatmap_std.svg")
    plt.close()

    plt.figure(figsize=(12, 8))
    #plt.title(f'1D Heat BPINN difference heatmap', fontsize=22, pad=20)
    plt.ylabel('Position (x)', fontsize=28, labelpad=5)
    plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
    #plt.legend(fontsize=10, loc='upper right', framealpha=1)
    im = plt.imshow( abs(full_true-full_mean).T, interpolation='nearest', cmap='rainbow', 
                   extent=[0,96, 0, 1.0], 
                   origin='lower', aspect='auto')
    cbar = plt.colorbar(im)
    cbar.set_label(r"Temperature ($\circ C$)",fontsize=28)
    plt.tight_layout(pad=0)
    plt.savefig(f"{img_path}/heatmap_diff.svg")
    plt.close()

    uerror = np.clip(abs(full_true-full_mean)-(2*full_unc),0,None) 
    npicp = np.count_nonzero( uerror )
    picp = 1 - (npicp / (81*5760))
    
    plt.figure(figsize=(12, 8))
    #plt.title(f'1D Heat difference heatmap with uncertainty ' + str(npicp), fontsize=22, pad=20)
    plt.ylabel('Position (x)', fontsize=28, labelpad=5)
    plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
    #plt.legend(fontsize=10, loc='upper right', framealpha=1)
    im = plt.imshow( uerror.T, interpolation='nearest', cmap='rainbow', 
                   extent=[0,96, 0, 1.0], 
                   origin='lower', aspect='auto')
    cbar = plt.colorbar(im)
    cbar.set_label(r"Temperature ($\circ C$)",fontsize=28)
    plt.tight_layout(pad=0)
    plt.savefig(f"{img_path}/heatmap_udiff.svg")
    plt.close()

    if True:
        meanHST = np.full_like(full_mean.T,-666)
        meanFAA = np.full_like(meanHST,-333)
        meanFAA_ACC = np.full_like(meanHST,-1)

        pinnHST = np.full_like(full_mean.T,-666)
        pinnFAA = np.full_like(meanHST,-333)
        pinnFAA_ACC = np.full_like(meanHST,-1)

        trueHST = np.full_like(full_mean.T,-666)
        trueFAA = np.full_like(meanHST,-333)
        trueFAA_ACC = np.full_like(meanHST,-1)

        meanHSTM = np.full_like(full_mean.T,-666)
        meanFAAM = np.full_like(meanHST,-333)
        meanFAA_ACCM = np.full_like(meanHST,-1)

        meanHSTm = np.full_like(full_mean.T,-666)
        meanFAAm = np.full_like(meanHST,-333)
        meanFAA_ACCm = np.full_like(meanHST,-1)
        id = 0
        for col in full_mean.T:
            true = full_true.T[id,:]
            pinn = full_vanilla.T[id,:]
            tmp = full_unc.T[id,:]
            meanHST[id,:] = np.array(HST_from_TOT(load, col)).flatten()
            meanHSTM[id, :] = np.array(HST_from_TOT(load, col + tmp*2)).flatten()
            meanHSTm[id, :] = np.array(HST_from_TOT(load, col - tmp*2)).flatten()
            pinnHST[id,:] = np.array(HST_from_TOT(load, pinn)).flatten()
            trueHST[id,:] = np.array(HST_from_TOT(load, true)).flatten()

            meanFAA[id,:] = np.array(list(map(FAA_from_HST,meanHST[id,:])))
            meanFAAM[id,:] = np.array(list(map(FAA_from_HST,meanHSTM[id,:])))
            meanFAAm[id,:] = np.array(list(map(FAA_from_HST,meanHSTm[id,:])))
            pinnFAA[id,:] = np.array(list(map(FAA_from_HST,pinnHST[id,:])))
            trueFAA[id,:] = np.array(list(map(FAA_from_HST,trueHST[id,:])))

            meanFAA_ACC[id,:] = np.cumsum(meanFAA[id,:])
            meanFAA_ACCM[id, :] = np.cumsum(meanFAAM[id, :])
            meanFAA_ACCm[id, :] = np.cumsum(meanFAAm[id, :])
            pinnFAA_ACC[id,:] = np.cumsum(pinnFAA[id,:])
            trueFAA_ACC[id,:] = np.cumsum(trueFAA[id,:])

            id = id + 1

        plt.figure(figsize=(12, 8))
        #plt.title(f'1D HST heatmap', fontsize=22, pad=20)
        plt.ylabel('Position (x)', fontsize=28, labelpad=5)
        plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
        # plt.legend(fontsize=10, loc='upper right', framealpha=1)
        im = plt.imshow(meanHST, interpolation='nearest', cmap='rainbow',
                        extent=[0, 96, 0, 1.0],
                        origin='lower', aspect='auto')
        cbar = plt.colorbar(im)
        cbar.set_label(r"Temperature ($\circ C$)",fontsize=28)
        plt.tight_layout(pad=0)
        plt.savefig(f"{img_path}/heatmap_hst.svg")
        plt.close()


        plt.figure(figsize=(12, 8))
        #plt.title(f'1D HST heatmap', fontsize=22, pad=20)
        plt.ylabel('Position (x)', fontsize=28, labelpad=5)
        plt.xlabel('Time (hours) (hours)', fontsize=28, labelpad=5)
        im = plt.imshow(meanHSTm, interpolation='nearest', cmap='rainbow',
                        extent=[0, 96, 0, 1.0],
                        origin='lower', aspect='auto')
        cbar = plt.colorbar(im)
        cbar.set_label(r"Temperature ($\circ C$)",fontsize=28)
        plt.tight_layout(pad=0)
        plt.savefig(f"{img_path}/heatmap_hstm.svg")
        plt.close()


        plt.figure(figsize=(12, 8))
        #plt.title(f'1D HST heatmap', fontsize=22, pad=20)
        plt.ylabel('Position (x)', fontsize=28, labelpad=5)
        plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
        # plt.legend(fontsize=10, loc='upper right', framealpha=1)
        im = plt.imshow(meanHSTM, interpolation='nearest', cmap='rainbow',
                        extent=[0, 96, 0, 1.0],
                        origin='lower', aspect='auto')
        cbar = plt.colorbar(im)
        cbar.set_label(r"Temperature ($\circ C$)",fontsize=28)
        plt.tight_layout(pad=0)
        plt.savefig(f"{img_path}/heatmap_hstM.svg")
        plt.close()

        plt.figure(figsize=(12, 8))
        #plt.title(f'1D FAA heatmap', fontsize=22, pad=20)
        plt.ylabel('Position (x)', fontsize=28, labelpad=5)
        plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
        #plt.legend(fontsize=10, loc='upper right', framealpha=1)
        im = plt.imshow( meanFAA, interpolation='nearest', cmap='rainbow',
                       extent=[0,96, 0, 1.0],
                       origin='lower', aspect='auto')
        cbar = plt.colorbar(im)
        cbar.set_label(r"Loss of life (minutes)",fontsize=28)
        plt.tight_layout(pad=0)
        plt.savefig(f"{img_path}/heatmap_faa.svg")
        plt.close()

        plt.figure(figsize=(12, 8))
        #plt.title(f'1D FAA ACC heatmap' + str(np.max(meanFAA_ACC)), fontsize=22, pad=20)
        plt.ylabel('Position (x)', fontsize=28, labelpad=5)
        plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
        #plt.legend(fontsize=10, loc='upper right', framealpha=1)
        im = plt.imshow( meanFAA_ACC, interpolation='nearest', cmap='copper_r',
                       extent=[0,96, 0, 1.0],
                       origin='lower', aspect='auto')
        cbar = plt.colorbar(im)
        cbar.set_label(r"Loss of life (minutes)",fontsize=28)
        plt.tight_layout(pad=0)
        plt.savefig(f"{img_path}/heatmap_faa_acc.svg")
        plt.close()

        #plt.figure(figsize=(12, 8))
        #plt.title(f'1D FAA ACC heatmap worst diff', fontsize=14, pad=20)
        #plt.ylabel('Position (x)', fontsize=24, labelpad=5)
        #plt.xlabel('Time', fontsize=24, labelpad=5)
        ## plt.legend(fontsize=10, loc='upper right', framealpha=1)
        #im = plt.imshow(abs(meanFAA_ACC - meanFAA_ACCM), interpolation='nearest', cmap='copper_r',
        #                extent=[0, 96, 0, 1.0],
        #                origin='lower', aspect='auto')
        #cbar = plt.colorbar(im)
        #plt.savefig(f"{img_path}/heatmap_faa_accM.svg")
        #plt.tight_layout(pad=0)
        #plt.close()

        plt.figure(figsize=(12, 8))
        #plt.title(f'1D FAA ACC uncertainty' + str(np.max(abs( meanFAA_ACCM - meanFAA_ACCm) ) ), fontsize=22, pad=20)
        plt.ylabel('Position (x)', fontsize=28, labelpad=5)
        plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
        # plt.legend(fontsize=10, loc='upper right', framealpha=1)
        im = plt.imshow(abs( meanFAA_ACCM - meanFAA_ACCm), interpolation='nearest', cmap='copper_r',
                        extent=[0, 96, 0, 1.0],
                        origin='lower', aspect='auto')
        cbar = plt.colorbar(im)
        cbar.set_label(r"Loss of life (minutes)",fontsize=28)
        plt.tight_layout(pad=0)
        plt.savefig(f"{img_path}/heatmap_faa_accu.svg")
        plt.close()

        plt.figure(figsize=(12, 8))
        #plt.title(f'1D vanilla PINN heatmap', fontsize=22, pad=20)
        plt.ylabel('Position (x)', fontsize=28, labelpad=5)
        plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
        #plt.legend(fontsize=10, loc='upper right', framealpha=1)
        im = plt.imshow( full_vanilla.T, interpolation='nearest', cmap='rainbow',
                       extent=[0,96, 0, 1.0],
                       origin='lower', aspect='auto')
        cbar = plt.colorbar(im)
        cbar.set_label(r"Temperature ($\circ C$)",fontsize=28)
        plt.tight_layout(pad=0)
        plt.savefig(f"{img_path}/heatmap_vanilla.svg")
        plt.close()

        plt.figure(figsize=(12, 8))
        #plt.title(f'1D FAA ACC FEM heatmap ' + str( np.max(trueFAA_ACC)), fontsize=22, pad=20)
        plt.ylabel('Position (x)', fontsize=28, labelpad=5)
        plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
        # plt.legend(fontsize=10, loc='upper right', framealpha=1)
        im = plt.imshow(trueFAA_ACC, interpolation='nearest', cmap='copper_r',
                        extent=[0, 96, 0, 1.0],
                        origin='lower', aspect='auto')
        cbar = plt.colorbar(im)
        cbar.set_label(r"Loss of life (minutes)",fontsize=28)
        plt.tight_layout(pad=0)
        plt.savefig(f"{img_path}/heatmap_faa_acc_true.svg")
        plt.close()

        plt.figure(figsize=(12, 8))
        #plt.title(f'1D FAA ACC PINN heatmap', fontsize=22, pad=20)
        plt.ylabel('Position (x)', fontsize=28, labelpad=5)
        plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
        # plt.legend(fontsize=10, loc='upper right', framealpha=1)
        im = plt.imshow(pinnFAA_ACC, interpolation='nearest', cmap='copper_r',
                        extent=[0, 96, 0, 1.0],
                        origin='lower', aspect='auto')
        cbar = plt.colorbar(im)
        cbar.set_label(r"Loss of life (minutes)",fontsize=28)
        plt.tight_layout(pad=0)
        plt.savefig(f"{img_path}/heatmap_faa_acc_pinn.svg")
        plt.close()

        plt.figure(figsize=(12, 8))
        #plt.title(f'1D FAA ACC PINN heatmap diff' + str( np.max(abs(trueFAA_ACC - pinnFAA_ACC)) ), fontsize=22, pad=20)
        plt.ylabel('Position (x)', fontsize=28, labelpad=5)
        plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
        # plt.legend(fontsize=10, loc='upper right', framealpha=1)
        im = plt.imshow(trueFAA_ACC - pinnFAA_ACC, interpolation='nearest', cmap='copper_r',
                        extent=[0, 96, 0, 1.0],
                        origin='lower', aspect='auto')
        cbar = plt.colorbar(im)
        cbar.set_label(r"Loss of life (minutes)",fontsize=28)
        plt.tight_layout(pad=0)
        plt.savefig(f"{img_path}/heatmap_faa_acc_pinn_d.svg")
        plt.close()

        plt.figure(figsize=(12, 8))
        #plt.title(f'1D FAA ACC BPINN heatmap diff' + str( np.max(abs(trueFAA_ACC - meanFAA_ACC)) ), fontsize=22, pad=20)
        plt.ylabel('Position (x)', fontsize=28, labelpad=5)
        plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
        # plt.legend(fontsize=10, loc='upper right', framealpha=1)
        im = plt.imshow( trueFAA_ACC - meanFAA_ACC, interpolation='nearest', cmap='copper_r',
                        extent=[0, 96, 0, 1.0],
                        origin='lower', aspect='auto')
        cbar = plt.colorbar(im)
        cbar.set_label(r"Loss of life (minutes)",fontsize=28)
        plt.tight_layout(pad=0)
        plt.savefig(f"{img_path}/heatmap_faa_acc_true_d.svg")
        plt.close()

    return np.max( abs(full_true-full_mean) ),np.mean( abs(full_true-full_mean) ),picp


def plot_sol_deterministic(results_df, load, img_path=None):
    instants = results_df['Instant'].unique()

    full_mean = None
    full_true = None
    full_vanilla = None

    for instant in instants:
        instant_data = results_df[results_df['Instant'] == instant]
        instant_data = instant_data.sort_values('X')

        if full_mean is None:
            full_mean = np.array(instant_data["Pred_mean"])
            full_true = np.array(instant_data["Ground_truth"])
            full_vanilla = np.array(instant_data["Vanilla"])
        else:
            full_mean = np.vstack((full_mean, np.array(instant_data["Pred_mean"])))
            full_true = np.vstack((full_true, np.array(instant_data["Ground_truth"])))
            full_vanilla = np.vstack((full_vanilla, np.array(instant_data["Vanilla"])))

        # ========= create single plot =========
        fig, ax = plt.subplots(figsize=(12, 6))

        ax.plot(instant_data["X"], instant_data["Ground_truth"],
                'r-', linewidth=2, label='Ground Truth')
        ax.plot(instant_data["X"], instant_data["Vanilla"],
                'g-', linewidth=2, label='Vanilla PINN')
        ax.plot(instant_data["X"], instant_data["Pred_mean"],
                'b-', linewidth=2, label='Prediction')

        ax.set_title(f'1D Heat Equation at t = {instant / 60:.2f} (hours)',
                     fontsize=20, pad=10)
        ax.set_xlabel('Position (x)', fontsize=16, labelpad=5)
        ax.set_ylabel(r'Temperature ($\circ C$)', fontsize=16, labelpad=5)
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.legend(fontsize=12, loc='best', framealpha=1)
        ax.set_xlim(instant_data["X"].min(), instant_data["X"].max())
        ax.set_ylim(
            min(instant_data["Ground_truth"].min(),
                instant_data["Vanilla"].min(),
                instant_data["Pred_mean"].min()) - 0.1,
            max(instant_data["Ground_truth"].max(),
                instant_data["Vanilla"].max(),
                instant_data["Pred_mean"].max()) + 0.1
        )

        plt.tight_layout(pad=0)
        plt.savefig(f"{img_path}/instant_{instant:.2f}.svg",
                    bbox_extra_artists=collect_artists(plt),
                    bbox_inches="tight")
        plt.close()

    # Prediction heatmap
    plt.figure(figsize=(12, 8))
    plt.ylabel('Position (x)', fontsize=28, labelpad=5)
    plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
    im = plt.imshow(full_mean.T, interpolation='nearest', cmap='rainbow',
                    extent=[0, 96, 0, 1.0],
                    origin='lower', aspect='auto')
    cbar = plt.colorbar(im, pad=0.04)
    cbar.set_label(r"Temperature ($\circ C$)", fontsize=28)
    plt.tight_layout(pad=0)
    plt.savefig(f"{img_path}/heatmap.svg")
    plt.close()

    # Ground truth (FEM) heatmap
    plt.figure(figsize=(12, 8))
    plt.ylabel('Position (x)', fontsize=28, labelpad=5)
    plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
    im = plt.imshow(full_true.T, interpolation='nearest', cmap='rainbow',
                    extent=[0, 96, 0, 1.0],
                    origin='lower', aspect='auto')
    cbar = plt.colorbar(im)
    cbar.set_label(r"Temperature ($\circ C$)", fontsize=28)
    plt.tight_layout(pad=0)
    plt.savefig(f"{img_path}/heatmap_fem.svg")
    plt.close()

    # Vanilla PINN difference heatmap
    plt.figure(figsize=(12, 8))
    plt.ylabel('Position (x)', fontsize=28, labelpad=5)
    plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
    im = plt.imshow(abs(full_true - full_vanilla).T, interpolation='nearest', cmap='rainbow',
                    extent=[0, 96, 0, 1.0],
                    origin='lower', aspect='auto')
    cbar = plt.colorbar(im)
    cbar.set_label(r"Temperature ($\circ C$)", fontsize=28)
    plt.tight_layout(pad=0)
    plt.savefig(f"{img_path}/heatmap_vdiff.svg")
    plt.close()

    # Vanilla PINN heatmap
    plt.figure(figsize=(12, 8))
    plt.ylabel('Position (x)', fontsize=28, labelpad=5)
    plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
    im = plt.imshow(full_vanilla.T, interpolation='nearest', cmap='rainbow',
                    extent=[0, 96, 0, 1.0],
                    origin='lower', aspect='auto')
    cbar = plt.colorbar(im)
    cbar.set_label(r"Temperature ($\circ C$)", fontsize=28)
    plt.tight_layout(pad=0)
    plt.savefig(f"{img_path}/heatmap_v.svg")
    plt.close()

    # Prediction difference heatmap
    plt.figure(figsize=(12, 8))
    plt.ylabel('Position (x)', fontsize=28, labelpad=5)
    plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
    im = plt.imshow(abs(full_true - full_mean).T, interpolation='nearest', cmap='rainbow',
                    extent=[0, 96, 0, 1.0],
                    origin='lower', aspect='auto')
    cbar = plt.colorbar(im)
    cbar.set_label(r"Temperature ($\circ C$)", fontsize=28)
    plt.tight_layout(pad=0)
    plt.savefig(f"{img_path}/heatmap_diff.svg")
    plt.close()

    # HST and FAA calculations (if needed)
    if True:
        meanHST = np.full_like(full_mean.T, -666)
        meanFAA = np.full_like(meanHST, -333)
        meanFAA_ACC = np.full_like(meanHST, -1)

        pinnHST = np.full_like(full_mean.T, -666)
        pinnFAA = np.full_like(meanHST, -333)
        pinnFAA_ACC = np.full_like(meanHST, -1)

        trueHST = np.full_like(full_mean.T, -666)
        trueFAA = np.full_like(meanHST, -333)
        trueFAA_ACC = np.full_like(meanHST, -1)

        id = 0
        for col in full_mean.T:
            true = full_true.T[id, :]
            pinn = full_vanilla.T[id, :]

            meanHST[id, :] = np.array(HST_from_TOT(load, col)).flatten()
            pinnHST[id, :] = np.array(HST_from_TOT(load, pinn)).flatten()
            trueHST[id, :] = np.array(HST_from_TOT(load, true)).flatten()

            meanFAA[id, :] = np.array(list(map(FAA_from_HST, meanHST[id, :])))
            pinnFAA[id, :] = np.array(list(map(FAA_from_HST, pinnHST[id, :])))
            trueFAA[id, :] = np.array(list(map(FAA_from_HST, trueHST[id, :])))

            meanFAA_ACC[id, :] = np.cumsum(meanFAA[id, :])
            pinnFAA_ACC[id, :] = np.cumsum(pinnFAA[id, :])
            trueFAA_ACC[id, :] = np.cumsum(trueFAA[id, :])

            id = id + 1

        # HST heatmap
        plt.figure(figsize=(12, 8))
        plt.ylabel('Position (x)', fontsize=28, labelpad=5)
        plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
        im = plt.imshow(meanHST, interpolation='nearest', cmap='rainbow',
                        extent=[0, 96, 0, 1.0],
                        origin='lower', aspect='auto')
        cbar = plt.colorbar(im)
        cbar.set_label(r"Temperature ($\circ C$)", fontsize=28)
        plt.tight_layout(pad=0)
        plt.savefig(f"{img_path}/heatmap_hst.svg")
        plt.close()

        # FAA heatmap
        plt.figure(figsize=(12, 8))
        plt.ylabel('Position (x)', fontsize=28, labelpad=5)
        plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
        im = plt.imshow(meanFAA, interpolation='nearest', cmap='rainbow',
                        extent=[0, 96, 0, 1.0],
                        origin='lower', aspect='auto')
        cbar = plt.colorbar(im)
        cbar.set_label(r"Loss of life (minutes)", fontsize=28)
        plt.tight_layout(pad=0)
        plt.savefig(f"{img_path}/heatmap_faa.svg")
        plt.close()

        # FAA accumulated heatmap
        plt.figure(figsize=(12, 8))
        plt.ylabel('Position (x)', fontsize=28, labelpad=5)
        plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
        im = plt.imshow(meanFAA_ACC, interpolation='nearest', cmap='copper_r',
                        extent=[0, 96, 0, 1.0],
                        origin='lower', aspect='auto')
        cbar = plt.colorbar(im)
        cbar.set_label(r"Loss of life (minutes)", fontsize=28)
        plt.tight_layout(pad=0)
        plt.savefig(f"{img_path}/heatmap_faa_acc.svg")
        plt.close()

        # FAA ACC FEM (ground truth) heatmap
        plt.figure(figsize=(12, 8))
        plt.ylabel('Position (x)', fontsize=28, labelpad=5)
        plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
        im = plt.imshow(trueFAA_ACC, interpolation='nearest', cmap='copper_r',
                        extent=[0, 96, 0, 1.0],
                        origin='lower', aspect='auto')
        cbar = plt.colorbar(im)
        cbar.set_label(r"Loss of life (minutes)", fontsize=28)
        plt.tight_layout(pad=0)
        plt.savefig(f"{img_path}/heatmap_faa_acc_true.svg")
        plt.close()

        # FAA ACC vanilla PINN heatmap
        plt.figure(figsize=(12, 8))
        plt.ylabel('Position (x)', fontsize=28, labelpad=5)
        plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
        im = plt.imshow(pinnFAA_ACC, interpolation='nearest', cmap='copper_r',
                        extent=[0, 96, 0, 1.0],
                        origin='lower', aspect='auto')
        cbar = plt.colorbar(im)
        cbar.set_label(r"Loss of life (minutes)", fontsize=28)
        plt.tight_layout(pad=0)
        plt.savefig(f"{img_path}/heatmap_faa_acc_pinn.svg")
        plt.close()

        # FAA ACC vanilla PINN difference
        plt.figure(figsize=(12, 8))
        plt.ylabel('Position (x)', fontsize=28, labelpad=5)
        plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
        im = plt.imshow(trueFAA_ACC - pinnFAA_ACC, interpolation='nearest', cmap='copper_r',
                        extent=[0, 96, 0, 1.0],
                        origin='lower', aspect='auto')
        cbar = plt.colorbar(im)
        cbar.set_label(r"Loss of life (minutes)", fontsize=28)
        plt.tight_layout(pad=0)
        plt.savefig(f"{img_path}/heatmap_faa_acc_pinn_d.svg")
        plt.close()

        # FAA ACC prediction difference
        plt.figure(figsize=(12, 8))
        plt.ylabel('Position (x)', fontsize=28, labelpad=5)
        plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
        im = plt.imshow(trueFAA_ACC - meanFAA_ACC, interpolation='nearest', cmap='copper_r',
                        extent=[0, 96, 0, 1.0],
                        origin='lower', aspect='auto')
        cbar = plt.colorbar(im)
        cbar.set_label(r"Loss of life (minutes)", fontsize=28)
        plt.tight_layout(pad=0)
        plt.savefig(f"{img_path}/heatmap_faa_acc_true_d.svg")
        plt.close()

    return np.max(abs(full_true - full_mean)), np.mean(abs(full_true - full_mean))


def plot_sol_conf_total(results_df, load, img_path=None):
    instants = results_df['Instant'].unique()

    full_mean = None
    full_unc = None
    full_true = None
    full_vanilla = None

    for instant in instants:
        instant_data = results_df[results_df['Instant'] == instant]
        instant_data = instant_data.sort_values('X')

        if full_mean is None:
            full_mean = np.array(instant_data["Pred_mean"])
            full_true = np.array(instant_data["Ground_truth"])
            full_unc = np.array(instant_data["Total_Unc"])
            full_vanilla = np.array(instant_data["Vanilla"])
        else:
            full_mean = np.vstack((full_mean, np.array(instant_data["Pred_mean"])))
            full_true = np.vstack((full_true, np.array(instant_data["Ground_truth"])))
            full_unc = np.vstack((full_unc, np.array(instant_data["Total_Unc"])))
            full_vanilla = np.vstack((full_vanilla, np.array(instant_data["Vanilla"])))

        x = instant_data["X"].values

        # ========= create composite figure (main + epistemic + aleatoric) =========
        fig = plt.figure(figsize=(16, 6))
        gs = GridSpec(
            nrows=2, ncols=2,
            width_ratios=[3.0, 1.5],
            height_ratios=[1.0, 1.0],
            wspace=0.25, hspace=0.25,
            figure=fig
        )

        # main plot (left, spans both rows)
        ax1 = fig.add_subplot(gs[:, 0])

        # epistemic (top-right)
        ax2 = fig.add_subplot(gs[0, 1])

        # aleatoric (bottom-right)
        ax3 = fig.add_subplot(gs[1, 1])

        # ======================== SUBPLOT 1: MAIN =========================
        ax1.plot(instant_data["X"], instant_data["Ground_truth"],
                 'r-', linewidth=2, label='Ground Truth')
        ax1.plot(instant_data["X"], instant_data["Vanilla"],
                 'g-', linewidth=2, label='Vanilla PINN')
        ax1.plot(instant_data["X"], instant_data["Pred_mean"],
                 'b-', linewidth=2, label='Predictive Mean')

        ax1.fill_between(
            instant_data["X"],
            instant_data['Pred_mean'] - 2 * instant_data['Total_Unc'],
            instant_data['Pred_mean'] + 2 * instant_data['Total_Unc'],
            alpha=0.1, color='blue', edgecolor='darkblue', linewidth=1, linestyle='--',
            label='Total Unc. (2σ)'
        )

        ax1.set_title(f'1D Heat Equation at t = {instant / 60:.2f} (hours)',
                      fontsize=20, pad=10)
        ax1.set_xlabel('Position (x)', fontsize=16, labelpad=5)
        ax1.set_ylabel(r'Temperature ($\circ C$)', fontsize=16, labelpad=5)
        ax1.grid(True, linestyle='--', alpha=0.5)
        ax1.legend(fontsize=12, loc='best', framealpha=1)
        ax1.set_xlim(instant_data["X"].min(), instant_data["X"].max())
        ax1.set_ylim(
            min(instant_data["Ground_truth"].min(),
                instant_data["Vanilla"].min(),
                (instant_data["Pred_mean"] - 2 * instant_data["Total_Unc"]).min()) - 0.1,
            max(instant_data["Ground_truth"].max(),
                instant_data["Vanilla"].max(),
                (instant_data["Pred_mean"] + 2 * instant_data["Total_Unc"]).max()) + 0.1
        )

        # =================== SUBPLOT 2: EPISTEMIC (TOP RIGHT) ===================
        ax2.scatter(x, instant_data["Epistemic"],
                    c='#8dd3c7', s=30, alpha=0.6, edgecolors='none')
        ax2.set_ylabel('Epistemic\nuncertainty', fontsize=12)
        ax2.tick_params(labelsize=11)
        ax2.grid(True, linestyle='--', alpha=0.4)
        # share x-axis visually, but hide tick labels
        ax2.tick_params(axis='x', labelbottom=False)

        # ================== SUBPLOT 3: ALEATORIC (BOTTOM RIGHT) =================
        ax3.scatter(x, instant_data["Aleatoric"],
                    c='#fc8d62', s=30, alpha=0.6, edgecolors='none')
        ax3.set_xlabel('Position (x)', fontsize=12)
        ax3.set_ylabel('Aleatoric\nuncertainty', fontsize=12)
        ax3.tick_params(labelsize=11)
        ax3.grid(True, linestyle='--', alpha=0.4)

        plt.tight_layout(pad=0)
        plt.savefig(f"{img_path}/instant_{instant:.2f}.svg",
                    bbox_extra_artists=collect_artists(plt),
                    bbox_inches="tight")
        plt.close()

    plt.figure(figsize=(12, 8))
    # plt.title(f'1D Heat Equation heatmap', fontsize=22, pad=20)
    plt.ylabel('Position (x)', fontsize=28, labelpad=5)
    plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
    # plt.legend(fontsize=10, loc='upper right', framealpha=1)
    im = plt.imshow(full_mean.T, interpolation='nearest', cmap='rainbow',
                    extent=[0, 96, 0, 1.0],
                    origin='lower', aspect='auto')
    cbar = plt.colorbar(im, pad=0.04)
    cbar.set_label(r"Temperature ($\circ C$)", fontsize=28)
    plt.tight_layout(pad=0)
    plt.savefig(f"{img_path}/heatmap.svg")
    plt.close()

    plt.figure(figsize=(12, 8))
    # plt.title(f'1D Heat FEM heatmap', fontsize=22, pad=20)
    plt.ylabel('Position (x)', fontsize=28, labelpad=5)
    plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
    im = plt.imshow(full_true.T, interpolation='nearest', cmap='rainbow',
                    extent=[0, 96, 0, 1.0],
                    origin='lower', aspect='auto')
    cbar = plt.colorbar(im)
    cbar.set_label(r"Temperature ($\circ C$)", fontsize=28)
    plt.tight_layout(pad=0)
    plt.savefig(f"{img_path}/heatmap_fem.svg")
    plt.close()

    plt.figure(figsize=(12, 8))
    # plt.title(f'1D Heat vanilla PINN diff heatmap', fontsize=22, pad=20)
    plt.ylabel('Position (x)', fontsize=28, labelpad=5)
    plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
    # plt.legend(fontsize=10, loc='upper right', framealpha=1)
    im = plt.imshow(abs(full_true - full_vanilla).T, interpolation='nearest', cmap='rainbow',
                    extent=[0, 96, 0, 1.0],
                    origin='lower', aspect='auto')
    cbar = plt.colorbar(im)
    cbar.set_label(r"Temperature ($\circ C$)", fontsize=28)
    plt.tight_layout(pad=0)
    plt.savefig(f"{img_path}/heatmap_vdiff.svg")
    plt.close()

    plt.figure(figsize=(12, 8))
    # plt.title(f'1D Heat vanilla PINN heatmap', fontsize=22, pad=20)
    plt.ylabel('Position (x)', fontsize=28, labelpad=5)
    plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
    # plt.legend(fontsize=10, loc='upper right', framealpha=1)
    im = plt.imshow(full_vanilla.T, interpolation='nearest', cmap='rainbow',
                    extent=[0, 96, 0, 1.0],
                    origin='lower', aspect='auto')
    cbar = plt.colorbar(im)
    cbar.set_label(r"Temperature ($\circ C$)", fontsize=28)
    plt.tight_layout(pad=0)
    plt.savefig(f"{img_path}/heatmap_v.svg")
    plt.close()

    plt.figure(figsize=(12, 8))
    # plt.title(f'1D Heat BPINN uncertainty heatmap ' + str(np.max(full_unc)), fontsize=22, pad=20)
    plt.ylabel('Position (x)', fontsize=28, labelpad=5)
    plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
    # plt.legend(fontsize=10, loc='upper right', framealpha=1)
    im = plt.imshow(full_unc.T, interpolation='nearest', cmap='rainbow',
                    extent=[0, 96, 0, 1.0],
                    origin='lower', aspect='auto')
    cbar = plt.colorbar(im)
    cbar.set_label(r"Temperature ($\circ C$)", fontsize=28)
    plt.tight_layout(pad=0)
    plt.savefig(f"{img_path}/heatmap_std.svg")
    plt.close()

    plt.figure(figsize=(12, 8))
    # plt.title(f'1D Heat BPINN difference heatmap', fontsize=22, pad=20)
    plt.ylabel('Position (x)', fontsize=28, labelpad=5)
    plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
    # plt.legend(fontsize=10, loc='upper right', framealpha=1)
    im = plt.imshow(abs(full_true - full_mean).T, interpolation='nearest', cmap='rainbow',
                    extent=[0, 96, 0, 1.0],
                    origin='lower', aspect='auto')
    cbar = plt.colorbar(im)
    cbar.set_label(r"Temperature ($\circ C$)", fontsize=28)
    plt.tight_layout(pad=0)
    plt.savefig(f"{img_path}/heatmap_diff.svg")
    plt.close()

    uerror = np.clip(abs(full_true - full_mean) - (2 * full_unc), 0, None)
    npicp = np.count_nonzero(uerror)
    picp = 1 - (npicp / (81 * 5760))

    plt.figure(figsize=(12, 8))
    # plt.title(f'1D Heat difference heatmap with uncertainty ' + str(npicp), fontsize=22, pad=20)
    plt.ylabel('Position (x)', fontsize=28, labelpad=5)
    plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
    # plt.legend(fontsize=10, loc='upper right', framealpha=1)
    im = plt.imshow(uerror.T, interpolation='nearest', cmap='rainbow',
                    extent=[0, 96, 0, 1.0],
                    origin='lower', aspect='auto')
    cbar = plt.colorbar(im)
    cbar.set_label(r"Temperature ($\circ C$)", fontsize=28)
    plt.tight_layout(pad=0)
    plt.savefig(f"{img_path}/heatmap_udiff.svg")
    plt.close()

    if True:
        meanHST = np.full_like(full_mean.T, -666)
        meanFAA = np.full_like(meanHST, -333)
        meanFAA_ACC = np.full_like(meanHST, -1)

        pinnHST = np.full_like(full_mean.T, -666)
        pinnFAA = np.full_like(meanHST, -333)
        pinnFAA_ACC = np.full_like(meanHST, -1)

        trueHST = np.full_like(full_mean.T, -666)
        trueFAA = np.full_like(meanHST, -333)
        trueFAA_ACC = np.full_like(meanHST, -1)

        meanHSTM = np.full_like(full_mean.T, -666)
        meanFAAM = np.full_like(meanHST, -333)
        meanFAA_ACCM = np.full_like(meanHST, -1)

        meanHSTm = np.full_like(full_mean.T, -666)
        meanFAAm = np.full_like(meanHST, -333)
        meanFAA_ACCm = np.full_like(meanHST, -1)
        id = 0
        for col in full_mean.T:
            true = full_true.T[id, :]
            pinn = full_vanilla.T[id, :]
            tmp = full_unc.T[id, :]
            meanHST[id, :] = np.array(HST_from_TOT(load, col)).flatten()
            meanHSTM[id, :] = np.array(HST_from_TOT(load, col + tmp * 2)).flatten()
            meanHSTm[id, :] = np.array(HST_from_TOT(load, col - tmp * 2)).flatten()
            pinnHST[id, :] = np.array(HST_from_TOT(load, pinn)).flatten()
            trueHST[id, :] = np.array(HST_from_TOT(load, true)).flatten()

            meanFAA[id, :] = np.array(list(map(FAA_from_HST, meanHST[id, :])))
            meanFAAM[id, :] = np.array(list(map(FAA_from_HST, meanHSTM[id, :])))
            meanFAAm[id, :] = np.array(list(map(FAA_from_HST, meanHSTm[id, :])))
            pinnFAA[id, :] = np.array(list(map(FAA_from_HST, pinnHST[id, :])))
            trueFAA[id, :] = np.array(list(map(FAA_from_HST, trueHST[id, :])))

            meanFAA_ACC[id, :] = np.cumsum(meanFAA[id, :])
            meanFAA_ACCM[id, :] = np.cumsum(meanFAAM[id, :])
            meanFAA_ACCm[id, :] = np.cumsum(meanFAAm[id, :])
            pinnFAA_ACC[id, :] = np.cumsum(pinnFAA[id, :])
            trueFAA_ACC[id, :] = np.cumsum(trueFAA[id, :])

            id = id + 1

        plt.figure(figsize=(12, 8))
        # plt.title(f'1D HST heatmap', fontsize=22, pad=20)
        plt.ylabel('Position (x)', fontsize=28, labelpad=5)
        plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
        # plt.legend(fontsize=10, loc='upper right', framealpha=1)
        im = plt.imshow(meanHST, interpolation='nearest', cmap='rainbow',
                        extent=[0, 96, 0, 1.0],
                        origin='lower', aspect='auto')
        cbar = plt.colorbar(im)
        cbar.set_label(r"Temperature ($\circ C$)", fontsize=28)
        plt.tight_layout(pad=0)
        plt.savefig(f"{img_path}/heatmap_hst.svg")
        plt.close()

        plt.figure(figsize=(12, 8))
        # plt.title(f'1D HST heatmap', fontsize=22, pad=20)
        plt.ylabel('Position (x)', fontsize=28, labelpad=5)
        plt.xlabel('Time (hours) (hours)', fontsize=28, labelpad=5)
        im = plt.imshow(meanHSTm, interpolation='nearest', cmap='rainbow',
                        extent=[0, 96, 0, 1.0],
                        origin='lower', aspect='auto')
        cbar = plt.colorbar(im)
        cbar.set_label(r"Temperature ($\circ C$)", fontsize=28)
        plt.tight_layout(pad=0)
        plt.savefig(f"{img_path}/heatmap_hstm.svg")
        plt.close()

        plt.figure(figsize=(12, 8))
        # plt.title(f'1D HST heatmap', fontsize=22, pad=20)
        plt.ylabel('Position (x)', fontsize=28, labelpad=5)
        plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
        # plt.legend(fontsize=10, loc='upper right', framealpha=1)
        im = plt.imshow(meanHSTM, interpolation='nearest', cmap='rainbow',
                        extent=[0, 96, 0, 1.0],
                        origin='lower', aspect='auto')
        cbar = plt.colorbar(im)
        cbar.set_label(r"Temperature ($\circ C$)", fontsize=28)
        plt.tight_layout(pad=0)
        plt.savefig(f"{img_path}/heatmap_hstM.svg")
        plt.close()

        plt.figure(figsize=(12, 8))
        # plt.title(f'1D FAA heatmap', fontsize=22, pad=20)
        plt.ylabel('Position (x)', fontsize=28, labelpad=5)
        plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
        # plt.legend(fontsize=10, loc='upper right', framealpha=1)
        im = plt.imshow(meanFAA, interpolation='nearest', cmap='rainbow',
                        extent=[0, 96, 0, 1.0],
                        origin='lower', aspect='auto')
        cbar = plt.colorbar(im)
        cbar.set_label(r"Loss of life (minutes)", fontsize=28)
        plt.tight_layout(pad=0)
        plt.savefig(f"{img_path}/heatmap_faa.svg")
        plt.close()

        plt.figure(figsize=(12, 8))
        # plt.title(f'1D FAA ACC heatmap' + str(np.max(meanFAA_ACC)), fontsize=22, pad=20)
        plt.ylabel('Position (x)', fontsize=28, labelpad=5)
        plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
        # plt.legend(fontsize=10, loc='upper right', framealpha=1)
        im = plt.imshow(meanFAA_ACC, interpolation='nearest', cmap='copper_r',
                        extent=[0, 96, 0, 1.0],
                        origin='lower', aspect='auto')
        cbar = plt.colorbar(im)
        cbar.set_label(r"Loss of life (minutes)", fontsize=28)
        plt.tight_layout(pad=0)
        plt.savefig(f"{img_path}/heatmap_faa_acc.svg")
        plt.close()

        plt.figure(figsize=(12, 8))
        plt.title(f'1D FAA ACC heatmap worst diff', fontsize=14, pad=20)
        plt.ylabel('Position (x)', fontsize=24, labelpad=5)
        plt.xlabel('Time', fontsize=24, labelpad=5)
        # plt.legend(fontsize=10, loc='upper right', framealpha=1)
        im = plt.imshow(abs(meanFAA_ACC - meanFAA_ACCM), interpolation='nearest', cmap='copper_r',
                       extent=[0, 96, 0, 1.0],
                       origin='lower', aspect='auto')
        # cbar = plt.colorbar(im)
        # plt.savefig(f"{img_path}/heatmap_faa_accM.svg")
        # plt.tight_layout(pad=0)
        # plt.close()

        plt.figure(figsize=(12, 8))
        # plt.title(f'1D FAA ACC uncertainty' + str(np.max(abs( meanFAA_ACCM - meanFAA_ACCm) ) ), fontsize=22, pad=20)
        plt.ylabel('Position (x)', fontsize=28, labelpad=5)
        plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
        # plt.legend(fontsize=10, loc='upper right', framealpha=1)
        im = plt.imshow(abs(meanFAA_ACCM - meanFAA_ACCm), interpolation='nearest', cmap='copper_r',
                        extent=[0, 96, 0, 1.0],
                        origin='lower', aspect='auto')
        cbar = plt.colorbar(im)
        cbar.set_label(r"Loss of life (minutes)", fontsize=28)
        plt.tight_layout(pad=0)
        plt.savefig(f"{img_path}/heatmap_faa_accu.svg")
        plt.close()

        plt.figure(figsize=(12, 8))
        # plt.title(f'1D vanilla PINN heatmap', fontsize=22, pad=20)
        plt.ylabel('Position (x)', fontsize=28, labelpad=5)
        plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
        # plt.legend(fontsize=10, loc='upper right', framealpha=1)
        im = plt.imshow(full_vanilla.T, interpolation='nearest', cmap='rainbow',
                        extent=[0, 96, 0, 1.0],
                        origin='lower', aspect='auto')
        cbar = plt.colorbar(im)
        cbar.set_label(r"Temperature ($\circ C$)", fontsize=28)
        plt.tight_layout(pad=0)
        plt.savefig(f"{img_path}/heatmap_vanilla.svg")
        plt.close()

        plt.figure(figsize=(12, 8))
        # plt.title(f'1D FAA ACC FEM heatmap ' + str( np.max(trueFAA_ACC)), fontsize=22, pad=20)
        plt.ylabel('Position (x)', fontsize=28, labelpad=5)
        plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
        # plt.legend(fontsize=10, loc='upper right', framealpha=1)
        im = plt.imshow(trueFAA_ACC, interpolation='nearest', cmap='copper_r',
                        extent=[0, 96, 0, 1.0],
                        origin='lower', aspect='auto')
        cbar = plt.colorbar(im)
        cbar.set_label(r"Loss of life (minutes)", fontsize=28)
        plt.tight_layout(pad=0)
        plt.savefig(f"{img_path}/heatmap_faa_acc_true.svg")
        plt.close()

        plt.figure(figsize=(12, 8))
        # plt.title(f'1D FAA ACC PINN heatmap', fontsize=22, pad=20)
        plt.ylabel('Position (x)', fontsize=28, labelpad=5)
        plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
        # plt.legend(fontsize=10, loc='upper right', framealpha=1)
        im = plt.imshow(pinnFAA_ACC, interpolation='nearest', cmap='copper_r',
                        extent=[0, 96, 0, 1.0],
                        origin='lower', aspect='auto')
        cbar = plt.colorbar(im)
        cbar.set_label(r"Loss of life (minutes)", fontsize=28)
        plt.tight_layout(pad=0)
        plt.savefig(f"{img_path}/heatmap_faa_acc_pinn.svg")
        plt.close()

        plt.figure(figsize=(12, 8))
        # plt.title(f'1D FAA ACC PINN heatmap diff' + str( np.max(abs(trueFAA_ACC - pinnFAA_ACC)) ), fontsize=22, pad=20)
        plt.ylabel('Position (x)', fontsize=28, labelpad=5)
        plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
        # plt.legend(fontsize=10, loc='upper right', framealpha=1)
        im = plt.imshow(trueFAA_ACC - pinnFAA_ACC, interpolation='nearest', cmap='copper_r',
                        extent=[0, 96, 0, 1.0],
                        origin='lower', aspect='auto')
        cbar = plt.colorbar(im)
        cbar.set_label(r"Loss of life (minutes)", fontsize=28)
        plt.tight_layout(pad=0)
        plt.savefig(f"{img_path}/heatmap_faa_acc_pinn_d.svg")
        plt.close()

        plt.figure(figsize=(12, 8))
        # plt.title(f'1D FAA ACC BPINN heatmap diff' + str( np.max(abs(trueFAA_ACC - meanFAA_ACC)) ), fontsize=22, pad=20)
        plt.ylabel('Position (x)', fontsize=28, labelpad=5)
        plt.xlabel('Time (hours)', fontsize=28, labelpad=5)
        # plt.legend(fontsize=10, loc='upper right', framealpha=1)
        im = plt.imshow(trueFAA_ACC - meanFAA_ACC, interpolation='nearest', cmap='copper_r',
                        extent=[0, 96, 0, 1.0],
                        origin='lower', aspect='auto')
        cbar = plt.colorbar(im)
        cbar.set_label(r"Loss of life (minutes)", fontsize=28)
        plt.tight_layout(pad=0)
        plt.savefig(f"{img_path}/heatmap_faa_acc_true_d.svg")
        plt.close()

    return np.max(abs(full_true - full_mean)), np.mean(abs(full_true - full_mean)), picp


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
    plt.tight_layout(pad=0)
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
    plt.tight_layout(pad=0)
    fig.savefig(f"{results_path}")
    plt.close(fig)
