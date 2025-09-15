#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 8/28/25 at 10:55:48

@author: jalcibar
"""

# !/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 5/29/25 at 15:59:12

@author: jalcibar
"""

import torch.optim as optim
import math
import os
import pickle

import configs.config as cfg
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.utils.file_processing import delete_all_files

# Use GPU if available
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class DropoutLinear(nn.Module):
    """
    Linear layer with dropout for Monte Carlo Dropout
    """

    def __init__(self, in_features, out_features, dropout_rate=0.1):
        """
        Constructor

        :param in_features: size of each input sample
        :param out_features: size of each output sample
        :param dropout_rate: dropout probability
        """
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.dropout_rate = dropout_rate

        # Linear layer
        self.linear = nn.Linear(in_features, out_features)
        # Dropout layer
        self.dropout = nn.Dropout(p=dropout_rate)

    def forward(self, x):
        """
        Apply the linear layer with dropout

        :param x: input tensor with shape [*, in_features]
        :return: the output tensor with shape [*, out_features]
        """
        # Apply dropout only during training
        if self.training:
            x = self.dropout(x)
        return self.linear(x)


class MLP_Dropout(nn.Module):
    """
    MLP model with dropout layers for Monte Carlo Dropout
    """

    def __init__(self, layer_dims_list, dropout_rate=0.1, activation_function='relu'):
        """
        Constructor

        :param layer_dims_list: A list of the dimensions of each layer including
            the input and output layers
        :param dropout_rate: dropout probability
        :param activation_function: Activation function to use: 'relu' (default)
            or 'tanh'
        """
        super(MLP_Dropout, self).__init__()
        self.layer_dims_list = layer_dims_list
        self.n_layers = len(layer_dims_list) - 1
        self.activation_function = activation_function
        self.dropout_rate = dropout_rate

        assert len(layer_dims_list) > 1, "Dimensions of at least two layers (input and output) need to be specified"

        # Layers
        self.layers = nn.ModuleList()
        for i in range(1, len(layer_dims_list)):
            self.layers.append(DropoutLinear(layer_dims_list[i - 1], layer_dims_list[i], dropout_rate))

    def forward(self, x):
        """
        Forward propagation of the MLP model with dropout

        :param x: Input data in the form [batch_size, input_dim]
        :return: the output tensor with shape [batch_size, output_dim]
        """
        output = self.layers[0](x)
        for i in range(1, self.n_layers):
            if self.activation_function == 'relu':
                output = torch.relu(output)
            elif self.activation_function == 'tanh':
                output = torch.tanh(output)
            elif self.activation_function == 'silu':
                output = F.silu(output)
            output = self.layers[i](output)
        return output


class PINN_Dropout(nn.Module):
    def __init__(self, layer_dims_list, dropout_rate=0.1, activation_function='relu'):
        """
        Constructor

        :param layer_dims_list: list containing the number of units in each
            layer (including the input and output layers) of the MLP for u_model
        :param dropout_rate: dropout probability
        :param activation_function: activation function in the MLP. Options:
            relu, tanh, and silu. Defaults to 'relu'
        """
        super(PINN_Dropout, self).__init__()
        self.layer_dims_list = layer_dims_list
        self.dropout_rate = dropout_rate
        # Number of Monte Carlo samples for dropout
        self.n_mc_samples = 1

        # Model
        self.u_model = MLP_Dropout(layer_dims_list, dropout_rate, activation_function=activation_function)
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.u_model.to(self.device)

    def forward(self, t, x, mcd=True, training=True):
        """
        Predict residual function given a set of inputs

        :param mcd: Monte Carlo Dropout (dropout in testing)
        :param t: time tensor with shape [batch_size, 1]
        :param x: tensor over x-spatial dimension with shape [batch_size, 1]
        :param training: Boolean to define if the model is training
        :return: the level set function prediction and the partial derivatives
            of the level set function with respect to time and space
        """
        t = t.to(self.device)
        x = x.to(self.device)

        # Set model mode based on training parameter
        if mcd:
            self.u_model.train()
        else:
            self.u_model.eval()  # This disables dropout during evaluation

        # Compute u_t using the neural network
        xt = torch.cat((x, t), dim=1).to(self.device).requires_grad_(True)
        output = self.u_model(xt)

        u = output
        if training:
            grads = torch.autograd.grad(u, xt, create_graph=True, retain_graph=True, grad_outputs=torch.ones_like(u))
            u_t = grads[0][:, 1:2]
            u_x = grads[0][:, 0:1]
            u_xx = torch.autograd.grad(u_x, xt, create_graph=True, retain_graph=True, grad_outputs=torch.ones_like(u_x))[0][:, 0:1]
            return u, u_t, u_x, u_xx
        else:
            return u

    def fit(self, T_, A_, O_, K_, weight_ic, weight_bcu, weight_bcd, weight_res, n_epochs=1000, n_epochs_LBFGS=1000,
            lr=1e-3, check_path=None, history_path=None, verbose=True, optimizer_2=None, n_respoints=10000,
            n0_points=100, nbc_points=5760,
            sigmaI=1.0, sigmaF=1.0, sigmaB=1.0):

        delete_all_files(cfg.ckpt_path)
        delete_all_files(cfg.his_path)

        Nc = n_respoints
        N0 = n0_points
        Nbc = nbc_points
        PDE_X_NUM = 160
        RES_X_NUM = 80
        MAX_TIME_RANGE_IDX = 5760
        num_batches = 1

        sigma_i = sigmaI
        sigma_f = sigmaF
        sigma_bcu = sigmaB
        sigma_bcd = sigmaB

        best_loss = float('inf')
        # Model optimiser
        optimizer = torch.optim.Adam(self.parameters(), lr=lr, weight_decay=0.0)

        history = {
            'epoch': [],
            'loss': [],
            'mse_i': [],
            'mse_f': [],
            'mse_bc': []
        }

        # Phase 1: Adam optimization
        self.train()
        for epoch in range(n_epochs):
            optimizer.zero_grad()
            x0 = torch.rand(N0, 1)
            u0 = abs(O_[0] - A_[0]) * torch.tensor(x0) + min(O_[0], A_[0])

            # ! Initial conditions loss
            u0_hat, _, _, _ = self(torch.zeros_like(x0), x0)
            mse_i = F.mse_loss(u0_hat, u0.to(self.device))

            # ! Boundary condition losses
            t_bc = torch.randint(MAX_TIME_RANGE_IDX, (Nbc, 1), device=self.device)
            tau_rand_bc = T_

            u_up, _, _, _ = self(tau_rand_bc, torch.ones_like(tau_rand_bc))
            u_down, _, _, _ = self(tau_rand_bc, torch.zeros_like(tau_rand_bc))
            mse_bc_d = F.mse_loss(u_down, A_)
            mse_bc_u = F.mse_loss(u_up, O_)

            # ! Collocation Points
            x_rand = torch.rand(Nc, 1)
            t_rand_idx = torch.randint(Nbc, (Nc, 1), device=self.device)
            tau_rand = torch.index_select(tau_rand_bc, 0, t_rand_idx[:, 0])

            u_hat, u_t, u_x, u_xx = self(tau_rand, x_rand)

            A_u = torch.index_select(A_, 0, t_rand_idx[:, 0])
            K_u = torch.index_select(K_, 0, t_rand_idx[:, 0])
            O_u = torch.index_select(O_, 0, t_rand_idx[:, 0])

            # ! Physics loss
            param_k = 50 / 1000
            param_h = 1000 / 1000
            k = K_u
            a = A_u
            pde = ((0.910 * 1.960) / param_k) * u_t - u_xx - (0.846 + k ** 2 * 9.8 - (param_h / 1000) * (u_hat - a)) / param_k
            mse_f = F.mse_loss(pde, torch.zeros_like(pde, device=self.device))

            # ! Total loss
            total_loss = (weight_ic * mse_i + weight_res * mse_f +
                          weight_bcu * mse_bc_u + weight_bcd * mse_bc_d)

            total_loss.backward()
            optimizer.step()

            # ? ===Store history ===
            history['epoch'].append(epoch)
            history['loss'].append(total_loss.item())
            history['mse_i'].append(mse_i.item())
            history['mse_f'].append(mse_f.item())
            history['mse_bc'].append((mse_bc_u + mse_bc_d).item())

            # ? ===ModelCheckpoint ===
            if check_path is not None and total_loss.item() < best_loss:
                best_loss = total_loss.item()
                torch.save(self.state_dict(), check_path)
                if verbose:
                    print(f"Adam Epoch {epoch + 1}: loss improved to {best_loss:.6f}")

            # ? === Progress Print ===
            if verbose and (epoch + 1) % 100 == 0:
                print(f"Adam Epoch {epoch + 1}/{n_epochs}, Loss: {total_loss.item():.4f}")

        # ! Phase 2: L-BFGS optimization (if enabled)
        if optimizer_2 == 'LBFGS':
            optimizer2 = optim.LBFGS(self.parameters(), lr=lr / 10,
                                     max_iter=20,  # L-BFGS iterations per step
                                     history_size=50,
                                     line_search_fn='strong_wolfe')

            # Use lists to store the individual losses from closure
            closure_losses = {'mse_i': [], 'mse_f': [], 'mse_bc_u': [], 'mse_bc_d': []}

            # Closure function for L-BFGS
            def closure():
                optimizer2.zero_grad()
                # Recalculate loss (same as above)
                x0 = torch.rand(N0, 1)
                u0 = abs(O_[0] - A_[0]) * torch.tensor(x0) + min(O_[0], A_[0])

                # ! Initial conditions loss
                u0_hat, _, _, _ = self(torch.zeros_like(x0), x0)
                mse_i = F.mse_loss(u0_hat, u0.to(self.device))

                # ! Boundary condition losses
                t_bc = torch.randint(MAX_TIME_RANGE_IDX, (Nbc, 1), device=self.device)
                tau_rand_bc = T_
                u_up, _, _, _ = self(tau_rand_bc, torch.ones_like(tau_rand_bc))
                u_down, _, _, _ = self(tau_rand_bc, torch.zeros_like(tau_rand_bc))
                mse_bc_d = F.mse_loss(u_down, A_)
                mse_bc_u = F.mse_loss(u_up, O_)

                # ! Collocation Points
                x_rand = torch.rand(Nc, 1)
                t_rand_idx = torch.randint(Nbc, (Nc, 1), device=self.device)
                tau_rand = torch.index_select(t_bc, 0, t_rand_idx[:, 0])
                u_hat, u_t, u_x, u_xx = self(tau_rand, x_rand)

                A_u = torch.index_select(A_, 0, t_rand_idx[:, 0])
                K_u = torch.index_select(K_, 0, t_rand_idx[:, 0])
                O_u = torch.index_select(O_, 0, t_rand_idx[:, 0])

                # ! Physics loss
                param_k = 50 / 1000
                param_h = 1000 / 1000
                k = K_u
                a = A_u
                pde = ((0.910 * 1.960) / param_k) * u_t - u_xx - (0.846 + k ** 2 * 9.8 - (param_h / 1000) * (u_hat - a)) / param_k
                mse_f = F.mse_loss(pde, torch.zeros_like(pde, device=self.device))

                # ! Total loss
                total_loss = (weight_ic * mse_i + weight_res * mse_f +
                              weight_bcu * mse_bc_u + weight_bcd * mse_bc_d)

                total_loss.backward()

                # Store individual losses for later retrieval
                closure_losses['mse_i'].append(mse_i.item())
                closure_losses['mse_f'].append(mse_f.item())
                closure_losses['mse_bc_u'].append(mse_bc_u.item())
                closure_losses['mse_bc_d'].append(mse_bc_d.item())

                return total_loss

            self.train()
            for epoch in range(n_epochs_LBFGS):
                # Clear previous closure losses
                closure_losses = {'mse_i': [], 'mse_f': [], 'mse_bc_u': [], 'mse_bc_d': []}

                # L-BFGS step with closure
                current_loss = optimizer2.step(closure)

                # Get the individual losses from the last closure call
                if closure_losses['mse_i']:  # Check if there are stored values
                    mse_i_val = closure_losses['mse_i'][-1]
                    mse_f_val = closure_losses['mse_f'][-1]
                    mse_bc_u_val = closure_losses['mse_bc_u'][-1]
                    mse_bc_d_val = closure_losses['mse_bc_d'][-1]
                else:
                    # Fallback values if closure wasn't called
                    mse_i_val = 0.0
                    mse_f_val = 0.0
                    mse_bc_u_val = 0.0
                    mse_bc_d_val = 0.0

                history_epoch = n_epochs + epoch
                history['epoch'].append(history_epoch)
                history['loss'].append(current_loss.item())
                history['mse_i'].append(mse_i_val)
                history['mse_f'].append(mse_f_val)
                history['mse_bc'].append(mse_bc_u_val + mse_bc_d_val)

                # # ? ===Store history with offset epoch numbers ===
                # history_epoch = n_epochs + epoch
                # history['epoch'].append(history_epoch)
                # history['loss'].append(current_loss.item())
                # For L-BFGS, we don't track individual components easily

                # ? ===ModelCheckpoint ===
                if check_path is not None and current_loss.item() < best_loss:
                    best_loss = current_loss.item()
                    torch.save(self.state_dict(), check_path)
                    if verbose:
                        print(f"L-BFGS Epoch {epoch + 1}: loss improved to {best_loss:.6f}")

                # ? === Progress Print ===
                if verbose and (epoch + 1) % 10 == 0:  # Print more frequently for L-BFGS
                    print(f"L-BFGS Epoch {epoch + 1}/{n_epochs_LBFGS}, Loss: {current_loss.item():.4f}")

        print('** Final loss models: {} **'.format(np.min(history['loss'])))

        # ? === Load the best model found during training ===
        if check_path is not None and os.path.exists(check_path):
            self.load_state_dict(torch.load(check_path, weights_only=True))
            if verbose:
                print(f"Loaded best model from {check_path}")

        # ? === Save training history ===
        if history_path is not None:
            print("Saving History")
            os.makedirs(os.path.dirname(history_path), exist_ok=True)
            with open(history_path, 'wb') as file_pi:
                pickle.dump(history, file_pi)

        return history


    def evaluate(self, tau_test, x_test, mc_iterations=100, res_x_num=80, use_dropout=False):
        RES_X_NUM = res_x_num

        if use_dropout:
            with torch.no_grad():
                u = np.zeros((mc_iterations, RES_X_NUM))
                tau = torch.tensor([[tau_test]])
                tau = tau.repeat(RES_X_NUM, 1)
                for i in range(mc_iterations):
                    u_ = self(tau, x_test, mcd=use_dropout, training=False)
                    u[i, :] = u_.reshape((RES_X_NUM)).detach().cpu().numpy()

                Pred_mean = np.mean(u, axis=0)
                Epistemic = np.var(u, axis=0)
                Epistemic_std = np.std(u, axis=0)
        else:
            tau = torch.tensor([[tau_test]])
            tau = tau.repeat(RES_X_NUM, 1)
            u_ = self(tau, x_test, mcd=use_dropout, training=False)
            Pred_mean = u_.detach().cpu().numpy().squeeze()
            Epistemic = np.full_like(Pred_mean, 1e-8)
            Epistemic_std = np.full_like(Pred_mean, 1e-8)

        return {
            'Pred_mean': Pred_mean,
            'Epistemic': Epistemic_std,
        }

