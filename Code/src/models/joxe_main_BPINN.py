# -*- coding: utf-8 -*-
"""
Created on Mon Feb  3 11:16:36 2025

@author: Joxe Aizpurua
"""

#https://github.com/hasifnumerics/PINN-Report/blob/main/1D%20Heat%20PINNs.ipynb
#https://github.com/314arhaam/heat-pinn/blob/main/codes/heatman-doughnotts.ipynb

import numpy as np
import torch
#from torch.optim import lr_scheduler
import matplotlib.pyplot as plt
import time
import random
from joxe_pinn import PINN_Bayesian

#global functions

if torch.cuda.is_available():
    """ Cuda support """
    print('cuda available')
    device = torch.device('cuda')
else:
    print('cuda not avail')
    device = torch.device('cpu')

def seed_torch(seed):
    """ Seed initialization """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    
seed_torch(2341)
torch.cuda.empty_cache()

def tonp(tensor):
    """ Torch to Numpy """
    if isinstance(tensor, torch.Tensor):
        return tensor.detach().cpu().numpy()
    elif isinstance(tensor, np.ndarray):
        return tensor
    else:
        raise TypeError('Unknown type of input, expected torch.Tensor or '\
            'np.ndarray, but got {}'.format(type(input)))

def grad(u, x):
    """ Get grad """
    gradient = torch.autograd.grad(
        u, x,
        grad_outputs=torch.ones_like(u),
        retain_graph=True,
        create_graph=True)
    return gradient


#working functions

def initial_solution(x):
    return torch.sin(np.pi * x)

def analytical_solution(x,tau,alpha,lambda_factor):
    return np.exp(-np.pi**2 * alpha*(tau/lambda_factor)) * np.sin(np.pi * x.numpy())
    
train_model = True
n_epochs = 40000
learning_rate = 1e-3

# ---------------------------------------------------------------------------- #
# Create the PINN
alpha=1 #thermal diffusivity
lambda_factor=0.05 #0.1, 0.05 - NOK: 0.001, 0.03
# MLP parameters
layer_dims_list = [2, 64, 64, 64, 64, 1]
#layer_dims_list = [2, 20, 1]
Nc=10000 #number of collocation points to be evaluated the model; 100
N0=1000 #number of initial condition samples; 10
Nbc=1000 # number of BC samples; 10

num_batches = 1
step_size = 5000


# Bayesian MLP prior paramters
#prior_sigmas = [0.01, 0.5]
sigma_i = 1 / (2 * np.pi * 1000) #initial condition uncertainty
sigma_f = 1 / (2 * np.pi * 1.0) #residual uncertainty - initially 1.0
sigma_bc = 1 / (2 * np.pi * 1000) # BC uncertainty

model = PINN_Bayesian(layer_dims_list=layer_dims_list, activation_function='tanh')

# ---------------------------------------------------------------------------- #
# Train the model

if train_model:
    # Model optimiser
    optimizer = torch.optim.Adam(model.parameters(),lr=learning_rate, weight_decay=0.0)
    #optimizer = torch.optim.Adam(model.parameters(), lr=0.001, betas=(0.9, 0.999))
    #scheduler = lr_scheduler.ExponentialLR(optimizer, gamma=0.9, verbose=True)
    #optimizer = torch.optim.LBFGS(model.parameters(), lr=0.1, max_iter=1, max_eval=50000, tolerance_change=1.0 * np.finfo(float).eps) #REQUIRES CLOSURE
    loss_list = []
    loglik_i_list = []
    loglik_f_list = []
    loglik_bc_list = []
    logprior_list = []
    kl_list = []
    logvarpost_list = []
    model.train()
    for epoch in range(n_epochs):
        tic = time.time()
        optimizer.zero_grad()
        x0 = torch.rand(N0, 1)
        u0=initial_solution(x0)

        # ! Initial conditions loss
        u0_hat, _, _, _ = model(torch.zeros_like(x0), x0) #? Forward pass
        # Initial conditions log likelihood
        loglik_i = model.gaussian_log_likelihood(u0_hat, u0.to(model.device), sigma_i)

        # ! Collocation Points
        x_rand = torch.rand(Nc, 1)
        t_rand = torch.rand(Nc, 1)
        tau_rand = lambda_factor * t_rand
        u, u_t, u_x, u_xx = model(tau_rand, x_rand) #? Forward pass
        # Physics log likelihood
        pde=(u_t - (alpha/lambda_factor)*u_xx)
        loglik_f = model.gaussian_log_likelihood(pde, torch.zeros_like(pde, device=model.device), sigma_f)

        # ! Boundary condition losses
        t_bc = torch.rand(Nbc, 1)
        tau_rand_bc = lambda_factor * t_bc
        u_left, _, _, _ = model(tau_rand_bc, torch.zeros_like(tau_rand_bc)) #? Forward pass
        u_right, _, _, _ = model(tau_rand_bc, torch.ones_like(tau_rand_bc))   #? Forward pass
        u_bc=u_left+u_right
        loglik_bc = model.gaussian_log_likelihood(u_bc, torch.zeros_like(u_bc, device=model.device), sigma_bc)
        #loglik_bc_r = model.gaussian_log_likelihood(u_right, torch.zeros_like(u_t, device=model.device), sigma_bc)

        # ! Total log likelihood
        log_likelihood = loglik_i + loglik_f + loglik_bc
        # Prior over weights
        log_prior = model.log_prior()
        # log of the variational posterior
        log_var_post = model.log_variational_posterior()
        kl_loss = (log_var_post - log_prior) /num_batches
        # Negative evidence lower bound
        elbo = kl_loss - log_likelihood
        #kontuz balio negatiboak dauzkate log_prior eta log_likhd
        elbo.backward()
        optimizer.step()
        loss_list.append(elbo.item())
        kl_list.append(kl_loss)
        loglik_i_list.append(loglik_i)
        loglik_f_list.append(loglik_f)
        loglik_bc_list.append(loglik_bc)
        logprior_list.append(log_prior)
        logvarpost_list.append(log_var_post)
        # Print progress
        #if (epoch+1) % step_size == 0:
        #    scheduler.step()
        if epoch % 500 == 0:
            toc = time.time() - tic
            print_string1 = 'Epoch {},\tloglik_i = {:.3e}, loglik_f = {:.3e}, loglik_bc = {:.3e}'.format(epoch, loglik_i, loglik_f, loglik_bc)
            print_string2 = ', log_prior = {:.3e}, log_var_post = {:.3e}, elbo = {:.3e}, time-left = {:.1f}min ({:.1f}sec)'.format(log_prior, log_var_post, elbo, (n_epochs-epoch)*toc/60, (n_epochs-epoch)*toc)
            print_string = print_string1+print_string2
            print(print_string)


########### Save model ################  
### Save the model state dictionary to a file
model_state_dict = model.state_dict()
torch.save(model_state_dict, 'BPINN_HeatDiffussion50k.pth')
######## ######## ######## ######## ######## ######## 


def plot_data(vec, title):
    plt.figure()
    plt.plot(torch.tensor(vec,device='cpu'))
    plt.title(title)
    plt.tight_layout()
    plt.show()
    
################################################# 
########### Plot the loss over the epochs ###########
plt.figure()
plt.plot(loss_list)
plt.title('loss')
plt.tight_layout()
plt.show()
################################################# 

# Plot the loss over the epochs
plot_data(loglik_f_list, 'log lik f')
plot_data(logprior_list, 'log prior')
plot_data(logvarpost_list, 'log var post')
plot_data(loglik_i_list, 'log lik i')
plot_data(loglik_bc_list, 'log lik BC')
plot_data(kl_list, 'KL')
######## ######## ######## ######## ######## ######## 
######## ######## ######## ######## ######## ######## 

# ---------------------------------------------------------------------------------------------------------------------
### Load the saved model state dictionary
#model_state_dict = torch.load('BPINN.pth',  map_location=torch.device('cpu'))
### Load the model weights
#model.load_state_dict(model_state_dict)


def MC_solutions(mc_samples,t_,lambda_factor,model):
    u = np.zeros((mc_samples,1000))
    x = torch.linspace(0, 1, 1000).reshape(-1, 1)
    tau_=lambda_factor * t_
    tau = torch.tensor([[tau_]])
    tau=tau.repeat(1000, 1)
    for i in range(mc_samples):
        u_, u_t_, u_x_, u_xx_  = model(tau, x)
        u[i,:] = u_.reshape((1000)).detach().cpu().numpy()
    u_mean = np.mean(u, axis=0)
    u_std = np.std(u, axis=0)
    return u_mean, u_std, x, tau_

def plot_sol_conf(x, u_true, u_mean, u_std, t_):
    plt.figure()
    plt.plot(x.numpy(),u_true, 'r', label='Ground Truth')
    plt.plot(x.numpy(),u_mean, 'b', label='Predictive mean')
    plt.fill_between(x.numpy().ravel(), u_mean+2*u_std, u_mean-2*u_std, alpha=0.5, label='Epistemic uncertainty')
    plt.title('1D Heat for instant t= {:.1e}'.format(t_))
    plt.tight_layout()
    plt.xlabel('x')
    plt.ylabel('Temperature')
    plt.legend()
    plt.show()   


# Plot results
# Evaluate the model over the set of Monte Carlo samples

instants=[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]
n_mc_samples = 1000
#t_=0.3
for i in range(len(instants)):
    t_=instants[i]
    u_mean, u_std, x, tau_= MC_solutions(n_mc_samples,t_,lambda_factor,model)
    #analytical solution
    u_true = analytical_solution(x, tau_, alpha, lambda_factor)
    plot_sol_conf(x, u_true, u_mean, u_std, t_)

for ins in instants:
    u_mean, u_std, x, tau_= MC_solutions(n_mc_samples,ins,lambda_factor,model)
    u_true = analytical_solution(x, tau_, alpha, lambda_factor)
    plot_sol_conf(x, u_true, u_mean, u_std, t_)