"""
@author: Maziar Raissi
"""

import sys
import os
#os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import tensorflow as tf
import numpy as np
from datetime import datetime
#tf.enable_eager_execution() #NOT COMPATIBLE WITH PLACEHOLDER

import math
import matplotlib.pyplot as plt
import scipy.io
from scipy.interpolate import griddata
from pyDOE import lhs
from plotting import newfig, savefig
from mpl_toolkits.mplot3d import Axes3D
import time
import matplotlib.gridspec as gridspec
from mpl_toolkits.axes_grid1 import make_axes_locatable
import pandas as pd
#import plotly.graph_objects as go
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import scipy.io
mat = scipy.io.loadmat('81x5760.mat')
PDEsol = mat['uu']
#sys.path.insert(0, '../../Utilities/')

np.random.seed(1)
tf.set_random_seed(1)


def plotLossFrame(df, saveFile=None, title=None):
    fig, ax = plt.subplots(figsize=(4.8,3.2))
    ran = list(range(len(df['u'])))
    ax.set_yscale('log')
    ln1 = ax.plot(ran[:20000], df['u'][:20000], label=r'$\mathcal{L}_{\theta_t}$ [' + str(df.iloc[-1]['u']) + ']', alpha=0.5, color='C0')
    ln2 = ax.plot(ran[:20000], df['a'][:20000], label=r'$\mathcal{L}_{\theta_a}$ [' + str(df.iloc[-1]['a']) + ']', alpha=0.5,
                  color='C1')
    ln3 = ax.plot(ran[:20000], df['k'][:20000] * 10, label=r'$\mathcal{L}_k \times W_k$ [' + str(df.iloc[-1]['k'] * 10) + ']',
                  alpha=0.5, color='C2')

    ax.plot(ran[20010:], df['u'][20010:], label=r'$MSE_{\theta_t}$' + str(df.iloc[-1]['u']) + ']', alpha=0.5, color='C0')
    ax.plot(ran[20010:], df['a'][20010:], label=r'$MSE_{\theta_a}$' + str(df.iloc[-1]['a']) + ']', alpha=0.5,
                  color='C1')
    ax.plot(ran[20010:], df['k'][20010:] * 10, label=r'$MSE_k \times W_k$ [' + str(df.iloc[-1]['k'] * 10) + ']',
                  alpha=0.5, color='C2')
    if 'r' in df.keys():
        ln4 = ax.plot(ran[:20000], df['r'][:20000], label=r'$\mathcal{L}_r$ [' + str(df.iloc[-1]['r']) + ']', alpha=0.5, color='C3')
        ax.plot(ran[20010:], df['r'][20010:], label=r'$MSE_r$ [' + str(df.iloc[-1]['r']) + ']', alpha=0.5,
                      color='C3')
    else:
        ln4 = ax.plot(ran[:20000], df['f'][:20000], label=r'$\mathcal{L}_r$ [' + str(df.iloc[-1]['f']) + ']', alpha=0.5, color='C3')
        ax.plot(ran[20010:], df['f'][20010:], label=r'$MSE_r$ [' + str(df.iloc[-1]['f']) + ']', alpha=0.5, color='C3')

    lns = ln1 + ln2 + ln3 + ln4
    labs = [l.get_label() for l in lns]
    ax.legend(lns, labs)  # ,loc='upp left'
    if title is not None:
        plt.title(title)

    ax.set_xlabel('Iteration',fontsize=10)
    ax.set_ylabel(r'Loss ($\Gamma_2$)',fontsize=10)
    fig.tight_layout()
    if saveFile is None:
        plt.show()
    else:
        plt.savefig(saveFile, format='svg',bbox_inches='tight',pad_inches=0)

def plotCmpLoss(df1,df2,df3,saveFile = None, title = None):
    totalA = df1['u'] + df1['a'] + df1['k']*10 + df1['f']
    totalB = df2['u'] + df2['a'] + df2['k']*10 + df2['f']
    totalC = df3['u'] + df3['a'] + df3['k']*10 + df3['r']

    fig,ax = plt.subplots(figsize=(6,4))
    ax.set_yscale('log')

    ran1 = list(range(len(df1['u'])))
    ran2 = list(range(len(df2['u'])))
    ran3 = list(range(len(df3['u'])))


    ln1 = ax.plot(ran1[:20000],totalA[:20000],label='Vanilla-PINN',alpha=0.5,color='C1')
    ln2 = ax.plot(ran2[:20000],totalB[:20000],label='SA-PINN',alpha=0.5,color='C3')
    ln3 = ax.plot(ran3[:20000], totalC[:20000], label='RBA-PINN', alpha=0.5, color='C2')

    ln1 = ax.plot(ran1[20010:],totalA[20010:],label='Vanilla-PINN',alpha=0.5,color='C1')
    ln2 = ax.plot(ran2[20010:],totalB[20010:],label='SA-PINN',alpha=0.5,color='C3')
    ln3 = ax.plot(ran3[20010:], totalC[20010:], label='RBA-PINN', alpha=0.5, color='C2')

    lns = ln1+ln2+ln3
    labs = [l.get_label() for l in lns]
    ax.legend(lns,labs) #,loc='upp left'

    ax.set_xlabel('Iteration')
    ax.set_ylabel(r'Loss ($\Gamma_2$)')

    if title is not None:
        plt.title(title)
    if saveFile is None:
        plt.show()
    else:
        plt.savefig(saveFile, format='svg')#,bbox_inches='tight',pad_inches=0)

def saveLoss(pinn_model,filename):
    m_dict = {}
    if isinstance(pinn_model,PhysicsInformedNN):
        m_dict['f'] = pinn_model.loss_f_list
    m_dict['a'] = pinn_model.loss_a_list
    m_dict['k'] = pinn_model.loss_k_list
    m_dict['u'] = pinn_model.loss_u_list
    df_tmp = pd.DataFrame(m_dict)
    df_tmp.to_csv( filename )
    
def plotLoss(pinn_model, saveFile = None):
    fig,ax = plt.subplots()
    ran = list(range(len(pinn_model.loss_u_list)))
    ax.set_yscale('log')
    #u = pinn_model.loss_u_list
    #f = pinn_model.loss_f_list
    # = pinn_model.lambda_list
    ln1 = ax.plot(ran,pinn_model.loss_u_list[:20000],label=r'$\mathcal(L)_{\theta_t}$',alpha=0.5,color='C0')
    ln2 = ax.plot(ran,pinn_model.loss_a_list[:20000],label=r'$\mathcal(L)_{\theta_t}$',alpha=0.5,color='C1')
    ln3 = ax.plot(ran,pinn_model.loss_k_list[:20000],label=r'$\mathcal(L)_{k} \times W_k$',alpha=0.5,color='C2')
    ln4 = ax.plot(ran,pinn_model.loss_f_list[:20000],label=r'$\mathcal(L)_{r}',alpha=0.5,color='C3')
    ax.plot(ran[20010:], pinn_model.loss_u_list[20010:], label=r'$\mathcal(L)_{\theta_t}$', alpha=0.5, color='C0')
    ax.plot(ran[20010:], pinn_model.loss_a_list[20010:], label=r'$\mathcal(L)_{\theta_t}$', alpha=0.5, color='C1')
    ax.plot(ran[20010:], pinn_model.loss_k_list[20010:], label=r'$\mathcal(L)_{k} \times W_k$', alpha=0.5, color='C2')
    ax.plot(ran[20010:], pinn_model.loss_f_list[20010:], label=r'$\mathcal(L)_{r}', alpha=0.5, color='C3')

    #axt = ax.twinx()
    #ln3 = axt.plot(ran,pinn_model.lambda_list,label='$\lambda$',alpha=0.5,color='C4')
    # if rsum_list is not None:
    #     ln4 = axt.plot(ran,rsum_list,label='$\rsum$',alpha=0.5,color='C3')
    #     lns = ln1+ln2+ln3+ln4 #+lns5#+lns6+lns7
    # else:
    lns = ln1+ln2+ln3+ln4
    labs = [l.get_label() for l in lns]
    ax.legend(lns,labs) #,loc='upp left'
    ax.set_xlabel('Iteration')
    ax.set_ylabel(r'$L_2 error$')
    fig.tight_layout()
    if saveFile is None:
        plt.show()
    else:
        plt.savefig(saveFile, format='svg') #,bbox_inches='tight',pad_inches=0)
        
def Init_TOT(theta_A, D_Theta_TO_R, K, R, x):
    b=(1+K**2*R)/(1+R)
    TOT=theta_A + D_Theta_TO_R*pow(b, x)
    return TOT

def Init_HST_1(K, k21, D_Theta_HST_R, y):
    HST_1 = k21*D_Theta_HST_R*pow(K, y)
    return HST_1

def Init_HST_2(K, k21, D_Theta_HST_R, y):
    HST_2 = (k21-1)*D_Theta_HST_R*pow(K, y)
    return HST_2

def Delta_TOT(theta_A, prev_TOT, K, R, delta_T, D_Theta_TO_R, x, tau_TO, k11):
    kte=delta_T/(k11*tau_TO)
    b=pow((1+K**2*R)/(1+R), x)
    delta_tot=kte*(b*D_Theta_TO_R-(prev_TOT-theta_A))
    return delta_tot

def Delta_HST1(prev_HST1, K, delta_T, D_Theta_HST_R, y, tau_W, k22, k21):
    kte=delta_T/(k22*tau_W)
    delta_HST1=kte*(k21*D_Theta_HST_R*pow(K,y)-prev_HST1)
    return delta_HST1

def Delta_HST2(prev_HST2, K, delta_T, D_Theta_HST_R, y, tau_TO, k22, k21):
    kte=(k22*delta_T)/tau_TO
    delta_HST2=kte*((k21-1)*D_Theta_HST_R*pow(K,y)-prev_HST2)
    return delta_HST2

def TOT_trans(K, theta_a, D_Theta_TO_R, D_Theta_HST_R, tau_TO, tau_W, R, y, x, k11, k21, k22, delta_T):
    v_theta_TOT=[0]*len(theta_a)
    v_HST1=[0]*len(theta_a)
    v_HST2=[0]*len(theta_a)
    v_HST=[0]*len(theta_a)
    v_D_HST=[0]*len(theta_a)
    v_theta_TOT[0]=Init_TOT(theta_a[0], D_Theta_TO_R, K[0], R, x)
    
    for i in range(len(theta_a)-1):
        v_theta_TOT[i+1]=v_theta_TOT[i] + Delta_TOT(theta_a[i], v_theta_TOT[i], K[i], R, delta_T, D_Theta_TO_R, x, tau_TO, k11)
    return v_theta_TOT

def HST_from_TOT(K, v_theta_TOT_meas, D_Theta_TO_R, D_Theta_HST_R, tau_TO, tau_W, R, y, x, k11, k21, k22, delta_T):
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

# #params calculation of transient HST trafo & TOT
D_Theta_TO_R=54.26 #69-15.74 #kelvin
D_Theta_HST_R=15.1 #14.9 #kelvin
tau_TO=266.8 #min
tau_W=9.75 #min
R=9800/842 # ratio load loss/no load loss
y=1.6 #cooling specific, standard
x=0.8 #cooling specific, standard
k11=0.75 #cooling specific, no standard
k21=2.32 #cooling specific, no standard
k22=2.05 #cooling specific, no standard
delta_T = 1 #minutes
#sensor_placements = [ 0.7,0.85,0.75, 0.7* 0.7 + 0.1, 0.85* 0.7 + 0.1, 0.75* 0.7 + 0.1 ] #with correction - -0.7,0.85,0.75 
sensor_placements = [ 0.7,0.85,0.75 ]
sensor_names = [ 'TW1', 'TW2 ', 'TW4' ]

class PhysicsInformedNN:
    # Initialize the class
    def __init__(self, X_u, u, a, k, X_f, layers, lb, ub, rba = 0):
        
        assert not np.any(np.isnan(u))
        assert not np.any(np.isnan(a))
        assert not np.any(np.isnan(k))
        
        self.lb = lb
        self.ub = ub
    
        self.x_u = X_u[:,0:1]
        self.t_u = X_u[:,1:2]
        
        self.x_f = X_f[:,0:1]
        self.t_f = X_f[:,1:2]
        
        self.u = u
        self.a = a
        self.k = k
        
        self.layers = layers
        
        # Initialize NNs
        self.weights, self.biases = self.initialize_NN(layers)
        
        # tf placeholders and graph
        self.sess = tf.Session(config=tf.ConfigProto(allow_soft_placement=True,
                                                     log_device_placement=True))
        
        self.x_u_tf = tf.placeholder(tf.float32, shape=[None, self.x_u.shape[1]])
        self.t_u_tf = tf.placeholder(tf.float32, shape=[None, self.t_u.shape[1]])        
        self.x_f_tf = tf.placeholder(tf.float32, shape=[None, self.x_f.shape[1]])
        self.t_f_tf = tf.placeholder(tf.float32, shape=[None, self.t_f.shape[1]])        

        self.u_tf = tf.placeholder(tf.float32, shape=[None, self.u.shape[1]])
        self.k_tf = tf.placeholder(tf.float32, shape=[None, self.k.shape[1]])
        self.a_tf = tf.placeholder(tf.float32, shape=[None, self.a.shape[1]])
        
        self.loss_f_list = []
        self.loss_a_list = []
        self.loss_k_list = []
        self.loss_u_list = []
        
        self.rba = rba 
        
        if self.rba == 1:
            self.rsum = 0
            self.eta = 0.001
            self.gamma = 0.999
            self.rsum_list = []
                
        self.u_pred, self.a_pred, self.k_pred = self.net_u(self.x_u_tf, self.t_u_tf) 
        self.f_pred = self.net_f(self.x_f_tf, self.t_f_tf)
        
        self.loss_u = tf.reduce_mean(tf.square(self.u_tf - self.u_pred))
        self.loss_a = tf.reduce_mean(tf.square(self.a_tf - self.a_pred))
        self.loss_k = tf.reduce_mean(tf.square(self.k_tf - self.k_pred))
        self.loss_f = tf.reduce_mean(tf.square(self.f_pred))
        
        self.loss = self.loss_func() #self.loss_u + self.loss_a + self.loss_k + self.loss_f
        
        self.loss_print= [self.loss_u,self.loss_a,self.loss_k,self.loss_f, self.loss]
        
        
        self.optimizer = tf.contrib.opt.ScipyOptimizerInterface(self.loss, 
                                                                method = 'L-BFGS-B', 
                                                                options = {'maxiter': 50000,
                                                                           'maxfun': 50000,
                                                                           'maxcor': 50,
                                                                           'maxls': 50,
                                                                           'ftol' : 1.0 * np.finfo(float).eps})  
        self.optimizer_Adam = tf.train.AdamOptimizer() #learning_rate=0.001)
        self.train_op_Adam = self.optimizer_Adam.minimize(self.loss)
        init = tf.global_variables_initializer()
        self.sess.run(init)
        
    def loss_func(self):
        if self.rba == True:
            r_norm = self.eta*tf.math.abs(self.f_pred)/tf.math.reduce_max(tf.math.abs(self.f_pred))
            self.rsum = (self.rsum*self.gamma + r_norm)
            self.rsum_list.append(self.rsum)
            loss_f = tf.reduce_mean(tf.square(self.rsum*self.f_pred))
            loss_u = self.loss_u #tf.reduce_mean(tf.square(self.u_pred - self.u))
            loss_a = self.loss_a
            loss_k = self.loss_k
        else:
            loss_k = self.loss_k
            loss_a = self.loss_a
            loss_u = self.loss_u
            loss_f = self.loss_f
        return loss_f + loss_u + loss_a + loss_k
                
    def initialize_NN(self, layers):        
        weights = []
        biases = []
        num_layers = len(layers) 
        for l in range(0,num_layers-1):
            W = self.xavier_init(size=[layers[l], layers[l+1]])
            b = tf.Variable(tf.zeros([1,layers[l+1]], dtype=tf.float32), dtype=tf.float32)
            weights.append(W)
            biases.append(b)        
        return weights, biases
        
    def xavier_init(self, size):
        in_dim = size[0]
        out_dim = size[1]        
        xavier_stddev = np.sqrt(2/(in_dim + out_dim))
        return tf.Variable(tf.truncated_normal([in_dim, out_dim], stddev=xavier_stddev), dtype=tf.float32)
    
    def neural_net(self, X, weights, biases):
        num_layers = len(weights) + 1
        
        H = 2.0*(X - self.lb)/(self.ub - self.lb) - 1.0
        for l in range(0,num_layers-2):
            W = weights[l]
            b = biases[l]
            H = tf.tanh(tf.add(tf.matmul(H, W), b))
        W = weights[-1]
        b = biases[-1]
        Y = tf.add(tf.matmul(H, W), b)
        return Y
            
    def net_u(self, x, t):
        v = self.neural_net(tf.concat([x,t],1), self.weights, self.biases)
        u = v[:,0:1]
        a = v[:,1:2]
        k = v[:,2:3]
        return u , a , k
    
    def net_f(self, x,t):
        #f = ((900*2000)/50)*u_t - u_xx - (15000 + pk**2 * 83000 - 1000*(u-a))/50 # KTH
        u, a, k = self.net_u(x,t)
        #pk_no_rated = pk * 1587.7
        #k = pk
        u_t = tf.gradients(u, t)[0]
        u_x = tf.gradients(u, x)[0]
        u_xx = tf.gradients(u_x, x)[0]

#   working parameters
#        param_k = 16 #0.1691
#        param_h = 1000 #1000/1000
#        f = ((0.910*1.960)/param_k)*u_t - u_xx - (0.846 + k**2 * 9.8 - (param_h/1000)*(u-a)) /param_k
        param_k = 50 #1.691 #0.1691 #0.17 #0.1691
        param_h = 1000 #000 #1000/1000
        f = ((0.910*1.960)/param_k)*u_t - u_xx - (0.846 + k**2 * 9.8 - (param_h/1000)*(u-a)) /param_k
        #if u[0] > 36.0:
        #    f = ((1.1*0.910*1.960)/param_k)*u_t - u_xx - (0.846 + k**2 * 9.8 - (param_h/1000)*(u-a)) /param_k
        #f = ((910*1960)/param_k)*u_t - u_xx - (846 + k**2 * 9800 - param_h*(u-a))/param_k #SierraBrava
        return f
    
    def callback(self, loss_f, loss_u, loss_k, loss_a):
        #print('Loss:', loss_print)
        self.loss_f_list.append(loss_f)
        self.loss_a_list.append(loss_a)
        self.loss_k_list.append(loss_k)
        self.loss_u_list.append(loss_u)
        #self.loss_f_list.append(loss_f)
         
    def train(self, adamIter = 0, bfgs= True):
        
        tf_dict = {self.x_u_tf: self.x_u, self.t_u_tf: self.t_u, 
                   self.u_tf: self.u, self.a_tf: self.a, self.k_tf: self.k,
                   self.x_f_tf: self.x_f, self.t_f_tf: self.t_f
                   }
        for it in range(adamIter):
            self.sess.run(self.train_op_Adam, tf_dict)
            loss_f = self.sess.run(self.loss_f,tf_dict)
            loss_a = self.sess.run(self.loss_a,tf_dict)
            loss_k = self.sess.run(self.loss_k,tf_dict)
            loss_u = self.sess.run(self.loss_u,tf_dict)            
            self.loss_f_list.append(loss_f)
            self.loss_a_list.append(loss_a)
            self.loss_k_list.append(loss_k)
            self.loss_u_list.append(loss_u)

        self.optimizer.minimize(self.sess, 
                                feed_dict = tf_dict,         
                                fetches = [self.loss_f,self.loss_u,self.loss_k,self.loss_a], 
                                loss_callback = self.callback)        
    
    def predict(self, X_star):  
        u_star = self.sess.run(self.u_pred, {self.x_u_tf: X_star[:,0:1], self.t_u_tf: X_star[:,1:2]})  
        a_star = self.sess.run(self.a_pred, {self.x_u_tf: X_star[:,0:1], self.t_u_tf: X_star[:,1:2]})  
        k_star = self.sess.run(self.k_pred, {self.x_u_tf: X_star[:,0:1], self.t_u_tf: X_star[:,1:2]})
        f_star = self.sess.run(self.f_pred, {self.x_f_tf: X_star[:,0:1], self.t_f_tf: X_star[:,1:2]})
        #f_star = self.sess.run(self.f_pred, {self.x_u_tf: X_star[:,0:1], self.t_u_tf: X_star[:,1:2]})
               
        return u_star, a_star, k_star, f_star


class NN:
    # Initialize the class
    def __init__(self, X_u, u, a, k, X_f, layers, lb, ub, rba = 0):
        
        assert not np.any(np.isnan(u))
        assert not np.any(np.isnan(a))
        assert not np.any(np.isnan(k))
        
        self.lb = lb
        self.ub = ub
    
        self.x_u = X_u[:,0:1]
        self.t_u = X_u[:,1:2]
        
        self.x_f = X_f[:,0:1]
        self.t_f = X_f[:,1:2]
        
        self.u = u
        self.a = a
        self.k = k
        
        self.layers = layers
        
        # Initialize NNs
        self.weights, self.biases = self.initialize_NN(layers)
        
        # tf placeholders and graph
        self.sess = tf.Session(config=tf.ConfigProto(allow_soft_placement=True,
                                                     log_device_placement=True))
        
        self.x_u_tf = tf.placeholder(tf.float32, shape=[None, self.x_u.shape[1]])
        self.t_u_tf = tf.placeholder(tf.float32, shape=[None, self.t_u.shape[1]])        
        self.x_f_tf = tf.placeholder(tf.float32, shape=[None, self.x_f.shape[1]])
        self.t_f_tf = tf.placeholder(tf.float32, shape=[None, self.t_f.shape[1]])        

        self.u_tf = tf.placeholder(tf.float32, shape=[None, self.u.shape[1]])
        self.k_tf = tf.placeholder(tf.float32, shape=[None, self.k.shape[1]])
        self.a_tf = tf.placeholder(tf.float32, shape=[None, self.a.shape[1]])
                
        self.u_pred, self.a_pred, self.k_pred = self.net_u(self.x_u_tf, self.t_u_tf) 
        #self.f_pred = self.net_f(self.x_f_tf, self.t_f_tf)         
        
        self.loss_a_list = []
        self.loss_k_list = []
        self.loss_u_list = []
        
        self.loss_u = tf.reduce_mean(tf.square(self.u_tf - self.u_pred))
        self.loss_a = tf.reduce_mean(tf.square(self.a_tf - self.a_pred))
        self.loss_k = tf.reduce_mean(tf.square(self.k_tf - self.k_pred))
        #self.loss_f = tf.reduce_mean(tf.square(self.f_pred))
        
        self.loss = self.loss_u + self.loss_a + self.loss_k #+ self.loss_f
        
        self.loss_print= [self.loss_u,self.loss_a,self.loss_k, self.loss]
                
        self.optimizer = tf.contrib.opt.ScipyOptimizerInterface(self.loss, 
                                                                method = 'L-BFGS-B', 
                                                                options = {'maxiter': 50000,
                                                                           'maxfun': 50000,
                                                                           'maxcor': 50,
                                                                           'maxls': 50,
                                                                           'ftol' : 1.0 * np.finfo(float).eps})        
        init = tf.global_variables_initializer()
        self.sess.run(init)
                
    def initialize_NN(self, layers):        
        weights = []
        biases = []
        num_layers = len(layers) 
        for l in range(0,num_layers-1):
            W = self.xavier_init(size=[layers[l], layers[l+1]])
            b = tf.Variable(tf.zeros([1,layers[l+1]], dtype=tf.float32), dtype=tf.float32)
            weights.append(W)
            biases.append(b)        
        return weights, biases
        
    def xavier_init(self, size):
        in_dim = size[0]
        out_dim = size[1]        
        xavier_stddev = np.sqrt(2/(in_dim + out_dim))
        return tf.Variable(tf.truncated_normal([in_dim, out_dim], stddev=xavier_stddev), dtype=tf.float32)
    
    def neural_net(self, X, weights, biases):
        num_layers = len(weights) + 1
        
        H = 2.0*(X - self.lb)/(self.ub - self.lb) - 1.0
        for l in range(0,num_layers-2):
            W = weights[l]
            b = biases[l]
            H = tf.tanh(tf.add(tf.matmul(H, W), b))
        W = weights[-1]
        b = biases[-1]
        Y = tf.add(tf.matmul(H, W), b)
        return Y
            
    def net_u(self, x, t):
        v = self.neural_net(tf.concat([x,t],1), self.weights, self.biases)
        u = v[:,0:1]
        a = v[:,1:2]
        k = v[:,2:3]
        return u , a , k
    
#     def net_f(self, x,t):
#         #f = ((900*2000)/50)*u_t - u_xx - (15000 + pk**2 * 83000 - 1000*(u-a))/50 # KTH
#         u, a, k = self.net_u(x,t)
#         #pk_no_rated = pk * 1587.7
#         #k = pk
#         u_t = tf.gradients(u, t)[0]
#         u_x = tf.gradients(u, x)[0]
#         u_xx = tf.gradients(u_x, x)[0]

# #   working parameters
# #        param_k = 16 #0.1691
# #        param_h = 1000 #1000/1000
# #        f = ((0.910*1.960)/param_k)*u_t - u_xx - (0.846 + k**2 * 9.8 - (param_h/1000)*(u-a)) /param_k
#         param_k = 1.691 #0.1691 #0.17 #0.1691
#         param_h = 1000 #000 #1000/1000
#         f = ((0.910*1.960)/param_k)*u_t - u_xx - (0.846 + k**2 * 9.8 - (param_h/1000)*(u-a)) /param_k
#         #if u[0] > 36.0:
#         #    f = ((1.1*0.910*1.960)/param_k)*u_t - u_xx - (0.846 + k**2 * 9.8 - (param_h/1000)*(u-a)) /param_k
#         #f = ((910*1960)/param_k)*u_t - u_xx - (846 + k**2 * 9800 - param_h*(u-a))/param_k #SierraBrava
#         return f
    
    def callback(self, loss_u,loss_k,loss_a):
        self.loss_a_list.append(loss_a)
        self.loss_k_list.append(loss_k)
        self.loss_u_list.append(loss_u)
        #print('Loss:', loss_print)
        #saveLoss(pinn_model, filename)
         
    def train(self):
        
        tf_dict = {self.x_u_tf: self.x_u, self.t_u_tf: self.t_u, 
                   self.u_tf: self.u, self.a_tf: self.a, self.k_tf: self.k,
                   self.x_f_tf: self.x_f, self.t_f_tf: self.t_f
                   }
                                                                                                                          
        self.optimizer.minimize(self.sess, 
                                feed_dict = tf_dict,         
                                fetches = [self.loss_u,self.loss_k,self.loss_a], 
                                loss_callback = self.callback)        
    
    def predict(self, X_star):
        #a_star, k_star         
        u_star = self.sess.run(self.u_pred, {self.x_u_tf: X_star[:,0:1], self.t_u_tf: X_star[:,1:2]})  
        a_star = self.sess.run(self.a_pred, {self.x_u_tf: X_star[:,0:1], self.t_u_tf: X_star[:,1:2]})  
        k_star = self.sess.run(self.k_pred, {self.x_u_tf: X_star[:,0:1], self.t_u_tf: X_star[:,1:2]})  
        #f_star = self.sess.run(self.f_pred, {self.x_f_tf: X_star[:,0:1], self.t_f_tf: X_star[:,1:2]})
        #f_star = self.sess.run(self.f_pred, {self.x_u_tf: X_star[:,0:1], self.t_u_tf: X_star[:,1:2]})
               
        return u_star, a_star, k_star #, f_star

def forwardScale(a):
    return np.e**(a/5)
def inverseScale(a):
    return 5*np.log(a)

if __name__ == "__main__":
    plt.rcParams.update({'font.size': 24})
    #autocolor bgrcmyk
    data_csv = pd.read_csv('RFE1T.csv',parse_dates=['Datetime'])
    days_ahead = 32 #36 #13 0.3 K en grafica
    days_total = 4 #s5
    hours_ahead = 0 * 60
    hours_after = 0 * 60
    # tempOK = True
    # for idx in range(len(data_csv['Datetime'])):
    #     if (tempOK == False):
    #         if (data_csv['TW1'][idx] < data_csv['TW2'][idx]):
    #             tempOk = True
    #             print('TEMP OK at ' + str(data_csv['Datetime'][idx]))
    #     if (data_csv['TW1'][idx] > data_csv['TW2'][idx]) and tempOK:
    #         print('TEMP NOK at ' + str(data_csv['Datetime'][idx]))
    #         tempOK = False
    # fig, ax = plt.subplots()
    # FROM=30240
    # TO=36000  # [FROM:TO]
    # ax.plot(data_csv['Datetime'][FROM:TO],data_csv['TW1'][FROM:TO])
    # ax.plot(data_csv['Datetime'][FROM:TO],data_csv['TW2'][FROM:TO])
    # fig.savefig('TempFile.png')
    # fig, ax = plt.subplots()
    # FROM=30240
    # TO=36000  # [FROM:TO]
    # ax.plot(data_csv['Datetime'][FROM:TO],data_csv['TW1'][FROM:TO] - data_csv['TW2'][FROM:TO])
    # fig.savefig('TempFile.png')    
    
    data_csv = data_csv[(days_ahead*24*60)+hours_ahead:((days_total*24*60) + (days_ahead*24*60))+hours_ahead+hours_after] #take 120 hours, test #TODO: (Ibai) probar dias distindos.
    K = data_csv['Load'] #* 1.5
    TOT = data_csv['TOT']
    TWC1 = data_csv['TW1']
    TWC2 = data_csv['TW2']    
    TWC4 = data_csv['TW4']
    date_range = np.array( list( range(len(data_csv['Datetime'])) ) )/ 60
    iecHST = HST_from_TOT(K.to_numpy(), TOT.to_numpy(), D_Theta_TO_R, D_Theta_HST_R, tau_TO, tau_W, R, y, x, k11, k21, k22, delta_T)
    iecFAA = np.array( list(map(FAA_from_HST,iecHST)) ) #FAA_from_HST(HST_tmp)
    iecFAA_ACC = np.cumsum(iecFAA)
    data_dir = '202310210222/CSV'
    data_dir_sa = '/home/iramirezg/MGEP Dropbox/Ibai Ramirez Garcia/Datasets/EAAI2/SA_8run/CSV/'
    #for file in os.listdir(datadir):
    tot_list = list()
    totsa_list = list()
    for idx in range(0,3):
        file = data_dir_sa + '/TOTpred_runsa_' + str(idx) + '.csv'
        datacsv = pd.read_csv(file,index_col=[0])
        totsa_list.append(datacsv)
    for idx in range(0,100):
        if idx == 10 or idx == 40:
            continue
        file = data_dir + '/TOTpred_run' + str(idx) + '.csv'
        datacsv = pd.read_csv(file,index_col=[0])
        tot_list.append(datacsv)
    meanTOT = pd.concat(tot_list).mean(level=0)
    stdTOT = pd.concat(tot_list).std(level=0) * 5 #10
    maxTOT=meanTOT.add(stdTOT)
    minTOT=meanTOT.sub(stdTOT)
    meanTOTsa = pd.concat(totsa_list).mean(level=0)
    stdTOTsa = pd.concat(totsa_list).std(level=0)
    maxTOTsa = meanTOT.add(stdTOTsa)
    minTOTsa = meanTOT.sub(stdTOTsa)

    hstsa_list = list()
    for tot in totsa_list:
        tmpHSTsa = np.full_like(meanTOTsa,np.nan)
        for idx, col in tot.items():
            if idx == 'Unnamed: 0':
                continue
            tmpHSTsa[:,int(idx)] = HST_from_TOT(K.to_numpy(), col.to_numpy(), D_Theta_TO_R, D_Theta_HST_R, tau_TO, tau_W, R, y, x, k11, k21, k22, delta_T)
        hstsa_list.append( pd.DataFrame(tmpHSTsa) )

    hst_list = list()
    for tot in tot_list:
        tmpHST = np.full_like(meanTOT,np.nan)
        for idx, col in tot.items():
            if idx == 'Unnamed: 0':
                continue
            tmpHST[:,int(idx)] = HST_from_TOT(K.to_numpy(), col.to_numpy(), D_Theta_TO_R, D_Theta_HST_R, tau_TO, tau_W, R, y, x, k11, k21, k22, delta_T)
        hst_list.append( pd.DataFrame(tmpHST) )
    meanHST = np.full_like(meanTOT,-666)
    meanFAA = np.full_like(meanTOT,-333)
    meanFAA_ACC = np.full_like(meanTOT,-1)
    for idx, col in meanTOT.items():
        if idx == 'Unnamed: 0':
            continue
        meanHST[:,int(idx)] = HST_from_TOT(K.to_numpy(), col.to_numpy(), D_Theta_TO_R, D_Theta_HST_R, tau_TO, tau_W, R, y, x, k11, k21, k22, delta_T)
        meanFAA[:,int(idx)] = np.array(list(map(FAA_from_HST,meanHST[:,int(idx)])))
        meanFAA_ACC[:,int(idx)] = np.cumsum(meanFAA[:,int(idx)])
        
    mean_HST = pd.concat(hst_list).mean(level=0)
    std_HST = pd.concat(hst_list).std(level=0)
    max_HST = mean_HST + (std_HST)
    min_HST = mean_HST - (std_HST)

    minHST = np.full_like(meanTOT,-666)
    minFAA = np.full_like(meanTOT,-666)
    minFAA_ACC = np.full_like(meanTOT,-1)
    for idx, col in minTOT.items():
        if idx == 'Unnamed: 0':
            continue
        minHST[:,int(idx)] = HST_from_TOT(K.to_numpy(), col.to_numpy(), D_Theta_TO_R, D_Theta_HST_R, tau_TO, tau_W, R, y, x, k11, k21, k22, delta_T)
        minFAA[:,int(idx)] = np.array(list(map(FAA_from_HST,minHST[:,int(idx)])))
        minFAA_ACC[:,int(idx)] = np.cumsum(minFAA[:,int(idx)])
    maxHST = np.full_like(meanTOT,-666)
    maxFAA = np.full_like(meanTOT,-666)
    maxFAA_ACC = np.full_like(meanTOT,-1)
    for idx, col in maxTOT.items():
        if idx == 'Unnamed: 0':
            continue
        maxHST[:,int(idx)] = HST_from_TOT(K.to_numpy(), col.to_numpy(), D_Theta_TO_R, D_Theta_HST_R, tau_TO, tau_W, R, y, x, k11, k21, k22, delta_T)
        maxFAA[:,int(idx)] = np.array(list(map(FAA_from_HST,maxHST[:,int(idx)])))
        maxFAA_ACC[:,int(idx)] = np.cumsum(maxFAA[:,int(idx)])

    ###VALUES FOR IMAGES###
    t = np.array(list(range(0,len(data_csv['Datetime'])))) / 60

    # fig, ax = plt.subplots()
    # im = ax.imshow(meanHST.T, interpolation='nearest', cmap='rainbow', 
    #               extent=[t.min(),t.max(), 0, 1.0], 
    #               origin='lower', aspect='auto')
    # ax.figure.colorbar(im,ax=ax)
    # ax.set_ylabel('$x$')
    # ax.set_xlabel('$time (hours)$')
    # fig.savefig('figures/paperHSTa.svg', format='svg')
    
    # fig, ax = plt.subplots()
    # im = ax.imshow(mean_HST.T, interpolation='nearest', cmap='rainbow', 
    #               extent=[t.min(),t.max(), 0, 1.0], 
    #               origin='lower', aspect='auto')
    # ax.figure.colorbar(im,ax=ax)
    # ax.set_ylabel('$x$')
    # ax.set_xlabel('$time (hours)$')
    # fig.savefig('figures/paperHSTb.svg', format='svg')    
    
    # fig, ax = plt.subplots()
    # im = ax.imshow(std_HST.T, interpolation='nearest', cmap='rainbow', 
    #                extent=[t.min(),t.max(), 0, 1.0], 
    #                origin='lower', aspect='auto')
    # ax.figure.colorbar(im,ax=ax)
    # ax.set_ylabel('$x$')
    # ax.set_xlabel('$time (hours)$')
    # fig.savefig('figures/paperHSTstd.svg', format='svg')
        
    fig, ax = plt.subplots(figsize=(6.4,2.5))
    im = ax.imshow(meanFAA[:,int(0.70*80):int(0.85*80)].T, 
                  interpolation='nearest', cmap='copper_r', 
                  extent=[t.min(),t.max(), 0.7, 0.85], 
                  origin='lower', aspect='auto')
    ax.figure.colorbar(im,ax=ax,label='V(x,t)')
    ax.set_ylabel('Position (x)')
    ax.set_xlabel('Time (hours)')
    fig.savefig('figures/paperFAAs.svg', format='svg')



    fig, ax = plt.subplots(figsize=(6.4,3))
    im = ax.imshow(meanFAA_ACC[:,int(0.70*80):int(0.85*80)].T, 
                  interpolation='nearest', cmap='copper_r', #copper
                  extent=[t.min(),t.max(), 0.7, 0.85], 
                  origin='lower', aspect='auto')
    ax.figure.colorbar(im,ax=ax,label='LOL (minutes)')
    ax.set_ylabel('Position (x)')
    ax.set_xlabel('Time (hours)')
    fig.savefig('figures/paperFAAACCs.svg', format='svg')
    
    fig14 = {}
    fig,ax = plt.subplots(3,1,sharex=True,figsize=(6.4,6.4))    
    ln1 = ax[0].plot(t,(meanHST[:,int(0.70*80)]), label='$\hat\Theta_{W} (x_1)$',color='C2')
    ln11 = ax[0].fill(t,
                    maxHST[:,int(0.70*80)],
                    minHST[:,int(0.70*80)],
                    color='C2', alpha=0.3, edgecolor='black')
    fig14['theta_x1'] = meanHST[:,int(0.70*80)]
    fig14['x1_max'] = maxHST[:,int(0.70*80)]
    fig14['x1_min'] = minHST[:, int(0.70 * 80)]
    ln2 = ax[0].plot(t,TWC1, label='FOS1',color='C3')
    fig14['FOS1'] = TWC1
    ln3 = ax[0].plot(t,iecHST, label='$\Theta_{H}$(IEC)',color='C0')
    fig14['IEC'] = iecHST
    lns = ln1+ln11+ln2+ln3 #+l4#+lns5#+lns6+lns7
    labs = [l.get_label() for l in lns]
    ax[0].legend(lns,labs,loc='lower right',ncol=1)
    #ax[0].set_ylabel('0.70')
    ln1 = ax[1].plot(t,(meanHST[:,int(0.85*80)]), label='$\hat\Theta_{W}(x_2)$',color='C2')
    ax[1].fill_between(t,
                    maxHST[:,int(0.85*80)],
                    minHST[:,int(0.85*80)],
                    color='C2', alpha=0.3, edgecolor='black')
    fig14['theta_x2'] = meanHST[:, int(0.85 * 80)]
    fig14['x2_max'] = maxHST[:, int(0.85 * 80)]
    fig14['x2_min'] = minHST[:, int(0.85 * 80)]
    ln4 = ax[1].plot(t,TWC2, label='FOS2',color='C3')
    fig14['FOS2'] = TWC2
    ln3 = ax[1].plot(t,iecHST, label='$\Theta_{H}$(IEC)',color='C0')
    #ax[2].set_ylabel('0.85')
    ln1 = ax[2].plot(t,(meanHST[:,int(0.75*80)]), label='$\hat\Theta_{W} (x_3)$',color='C2')
    ax[2].fill_between(t,
                    maxHST[:,int(0.75*80)],
                    minHST[:,int(0.75*80)],
                    color='C2', alpha=0.3, edgecolor='black')
    fig14['theta_x3'] = meanHST[:, int(0.75 * 80)]
    fig14['x3_max'] = maxHST[:, int(0.75 * 80)]
    fig14['x3_min'] = minHST[:, int(0.75 * 80)]
    #ln1 = ax[2].errorbar(t, meanHST[:,int(0.75*80)], yerr=std_HST[:,int(0.75*80)], fmt='-o',color='C2',alpha=0.5)
    ln2 = ax[2].plot(t,TWC4, label='FOS3',color='C3')
    fig14['FOS3'] = TWC4
    ln3 = ax[2].plot(t,iecHST, label='$\Theta_{H}$(IEC)',color='C0')
    #ax[1].set_ylabel('0.75')
    ax[2].set_xlabel('Time (hours)')
    ax[1].legend(loc='lower right',ncol=1)
    ax[2].legend(loc='lower right',ncol=1)
    #fig.set_ylabel('Position (x)')
    fig.text(-0.01, 0.5, 'Temperature ($\circ$C)', ha='center', va='center', rotation='vertical')
    fig.tight_layout()
    lns = ln1+ln2 #+ln3 #+l4#+lns5#+lns6+lns7
    labs = [l.get_label() for l in lns]
    fig.savefig('figures/PaperFig14.svg', format='svg')
    frame = pd.DataFrame(fig14)
    frame.to_csv('fig14.csv')
    maxFOS = np.max([TWC1,TWC2,TWC4],axis=0)
    maxPINN = np.max([meanHST[:,int(0.70*80)],
                      meanHST[:,int(0.85*80)],
                      meanHST[:,int(0.75*80)]],axis=0)
    maxPINN_HST = np.max([maxHST[:,int(0.70*80)],
                      maxHST[:,int(0.85*80)],
                      maxHST[:,int(0.75*80)]],axis=0)
    minPINN_HST = np.min([minHST[:,int(0.70*80)],
                      minHST[:,int(0.85*80)],
                      minHST[:,int(0.75*80)]],axis=0)
    fig, ax = plt.subplots(figsize=(6.4,3.2)) #figsize=(12,9))
    ln1 = ax.plot(t, iecHST, color='C0', label='$\Theta_{H}$(IEC)')
    ln2 = ax.plot(t,maxPINN, color='C2', label='$\hat\Theta_{Wmax}$')
    ax.fill_between(t,
                    maxPINN_HST,
                    minPINN_HST,
                    color='C2', alpha=0.3, edgecolor='black')
    ln3 = ax.plot(t,maxFOS, color='C3', label='$FOS_{max}$')
    axt = ax.twinx()
    ln4 = axt.plot(t,K,color='C4',label='K(t)')
    lns = ln1+ln2+ln3+ln4 #+l4#+lns5#+lns6+lns7
    labs = [l.get_label() for l in lns]
    ax.legend(lns,labs,loc='best',ncol=4)
    axt.set_ylabel('Load Factor (p.u.)')
    ax.set_ylabel('Temperature ($\circ$C)')
    ax.set_xlabel('Time (hours)')
    fig.tight_layout()
    fig.savefig('figures/paper12_Err.svg', format='svg')
    

    maxFOS = np.max([TWC1,TWC2,TWC4],axis=0)
    maxPINN = np.max([meanHST[:,int(0.70*80)],
                      meanHST[:,int(0.85*80)],
                      meanHST[:,int(0.75*80)]],axis=0)
    maxPINN = np.max([maxHST[:,int(0.70*80)],
                      maxHST[:,int(0.85*80)],
                      maxHST[:,int(0.75*80)]],axis=0)
    maxPINN = np.max([minHST[:,int(0.70*80)],
                      minHST[:,int(0.85*80)],
                      minHST[:,int(0.75*80)]],axis=0)
    fig, ax = plt.subplots(2,1,sharex=True,figsize=(6.4,5)) #figsize=(12,9))
    ln1 = ax[0].plot(t, iecHST, color='C0', label='$\Theta_{H}$(IEC)')
    ln2 = ax[0].plot(t,maxPINN, color='C2', label='$\hat{\Theta}_{Wmax}$')
    ax[0].fill_between(t,
                    maxPINN_HST,
                    minPINN_HST,
                    color='C2', alpha=0.3, edgecolor='black')
    ln3 = ax[0].plot(t,maxFOS, color='C3', label='$FOS_{max}$')
    axt1 = ax[1].twinx()
    ln4 = axt1.plot(t,K,color='C4',label='K(t)')
    axt1.set_ylabel('Load Factor (K(t)) (p.u.)')

    #axt2 = ax[2].twinx()
    #ln7 = axt2.plot(t, K, color='C4', label='K(t)')

    #ln4 = axt.plot(t,K,color='C3',label='Load')
    lns = ln2+ln1+ln3#+ln4 #+l4#+lns5#+lns6+lns7
    labs = [l.get_label() for l in lns]
    ax[0].legend(lns,labs,loc='upper left')#,ncol=4,bbox_to_anchor=(0.5,1))
    #axt.set_ylabel('Load Factor (K(t)) (p.u.)')
    ax[0].set_ylabel('Temperature ($\circ$C)')
    #ln5 = ax[1].plot(t, (maxPINN - maxFOS)/maxFOS, color='C2', label='$e_{\hat{\Theta}_{W}}$')
    #ln6 = ax[1].plot(t, (iecHST - maxFOS)/maxFOS, color='C0', label='$e_{\Theta_{H}}$')
    #ax[1].set_ylabel('Relative Error %')
    #lns = ln4 + ln5 + ln6  # +ln4 #+l4#+lns5#+lns6+lns7
    #labs = [l.get_label() for l in lns]
    #ax[1].legend(lns, labs, ncol=3, loc='upper center')
    #ax[1].set_xlabel('Time (hours)')
    #ax[0].set_yscale('function',functions=(forwardScale,inverseScale))
    #ax[0].text(0.2,1.0,'a)')
    #ax[0].set_title('a)',loc='left')
    ln8 = ax[1].plot(t,(maxPINN - maxFOS)/maxFOS,color='C2', label='$e_{\hat{\Theta}_{W}}$')
    ln9 = ax[1].plot(t,(iecHST - maxFOS)/maxFOS,color='C0', label='$e_{\Theta_{H}}$')
    ax[1].set_ylabel('Relative Error ($\Gamma_2$)')
    lns = ln4+ln8+ln9#+ln4 #+l4#+lns5#+lns6+lns7
    labs = [l.get_label() for l in lns]
    ax[1].legend(lns,labs,ncol=3,loc='upper center')
    ax[1].set_xlabel('Time (hours)')
    ax[1].set_ylim(None,0.12)
    axt1.set_ylim(None,0.4)
    #ax[1].text(-0.8,3.0,'b)')
    #ax[0].text(0.0,0.0,'a)')
    #ax[1].set_title('b)',loc='left')
    #ax[0].set_ylim(None,49)
    #ax[1].set_ylim(None, 0.5)
    #ax[2].set_ylim(None, 4)

    fig.tight_layout()
    fig.savefig('figures/PaperFig15.svg', format='svg')

    fig, ax = plt.subplots(2,1,sharex=True,figsize=(6.4,5)) #figsize=(12,9))
    scaled1 = np.e**(np.array(iecHST)/5)
    ln1 = ax[0].plot(t, scaled1, color='C0', label='$\Theta_{H}$(IEC)')
    scaled2 = np.e ** (np.array(maxPINN) / 5)
    ln2 = ax[0].plot(t,scaled2, color='C2', label='$\hat{\Theta}_{Wmax}$')
    scaledmax = np.e ** (np.array(maxPINN_HST) / 5)
    scaledmin = np.e ** (np.array(minPINN_HST) / 5)
    ax[0].fill_between(t,
                    scaledmax,
                    scaledmin,
                    color='C2', alpha=0.3, edgecolor='black')
    scaled3 = np.e ** (np.array(maxFOS) / 5)
    ln3 = ax[0].plot(t,scaled3, color='C3', label='$FOS_{max}$')
    axt1 = ax[1].twinx()
    ln4 = axt1.plot(t,K,color='C4',label='K(t)')
    axt1.set_ylabel('Load Factor (K(t)) (p.u.)')
    lns = ln2+ln1+ln3#+ln4 #+l4#+lns5#+lns6+lns7
    labs = [l.get_label() for l in lns]
    ax[0].legend(lns,labs,loc='upper left')#,ncol=4,bbox_to_anchor=(0.5,1))
    #axt.set_ylabel('Load Factor (K(t)) (p.u.)')
    ax[0].set_ylabel('Temperature ($\circ$C)')
    ln8 = ax[1].plot(t,(maxPINN - maxFOS)/maxFOS,color='C2', label='$e_{\hat{\Theta}_{W}}$')
    ln9 = ax[1].plot(t,(iecHST - maxFOS)/maxFOS,color='C0', label='$e_{\Theta_{H}}$')
    ax[1].set_ylabel('Relative Error ($\Gamma_2$)')
    lns = ln4+ln8+ln9#+ln4 #+l4#+lns5#+lns6+lns7
    labs = [l.get_label() for l in lns]
    ax[1].legend(lns,labs,ncol=3,loc='upper center')
    ax[1].set_xlabel('Time (hours)')
    ax[1].set_ylim(None,0.12)
    axt1.set_ylim(None,0.4)

    fig.tight_layout()
    fig.savefig('figures/PaperFig15s.svg', format='svg')
    #LOSS COMP
    fileA = '/home/iramirezg/MGEP Dropbox/Ibai Ramirez Garcia/Datasets/Ibai/CSV/202404200014/CSV/'
    fileA = fileA + 'SEL/' + 'LOSS_rune0.1g0.9i4T0.016666666666666666.csv'

    fileB = '/home/iramirezg/MGEP Dropbox/Ibai Ramirez Garcia/Datasets/Ibai/CSV/202404200014/CSV/'
    fileB = fileB + 'SEL/' + 'LOSS_runno_rba_0i4T0.016666666666666666.csv'

    fileC = '/home/iramirezg/MGEP Dropbox/Ibai Ramirez Garcia/Datasets/EAAI2/SA_8run/CSV/' + 'LOSS_runsa_1.csv'

    # now = datetime.now()
    # date_time = now.strftime("%Y%m%d%H%M") #datetime as save directory
    # os.makedirs(date_time)
    # os.chdir(date_time)
    # os.makedirs('figures')
    # os.makedirs('CSV')

    df_rba = pd.read_csv(fileA)

    plotLossFrame(df_rba,saveFile='figures/RBALOSS.svg')


    df_sa = pd.read_csv(fileC)

    plotLossFrame(df_sa,saveFile='figures/SALOSS.svg')


    df_no = pd.read_csv(fileB)

    plotLossFrame(df_no,saveFile='figures/VANILLALOSS.svg')
    # print(df_tmp[0] - K)
    # print(df_tmp[-1] - K)
    plotCmpLoss(df_no, df_sa, df_rba,saveFile='figures/ALLLOSS.svg')
    # fig, ax = plt.subplots() #figsize=(12,9))
    # ln1 = ax.plot(t,(meanHST[:,int(0.70*80)] - TWC1), label='FOS1 Error',color='b',linewidth=0.5)
    # ax.fill_between(t,
    #                 maxHST[:,int(0.70*80)] - TWC1,
    #                 minHST[:,int(0.70*80)] - TWC1,
    #                 color='b', alpha=0.2, edgecolor='black')
    # ln2 = ax.plot(t,(meanHST[:,int(0.85*80)] - TWC2), label='FOS2 Error',color='g',linewidth=0.5)
    # ax.fill_between(t,
    #                 maxHST[:,int(0.85*80)] - TWC2,
    #                 minHST[:,int(0.85*80)] - TWC2,
    #                 color='g', alpha=0.2, edgecolor='black')
    # ln4 = ax.plot(t,(meanHST[:,int(0.75*80)] - TWC4), label='FOS3 Error',color='r',linewidth=0.5)
    # ax.fill_between(t,
    #                 maxHST[:,int(0.75*80)] - TWC4,
    #                 minHST[:,int(0.75*80)] - TWC4,
    #                 color='r', alpha=0.2, edgecolor='black')
    # axt = ax.twinx()
    # ln3 = axt.plot(t,K,label='Load',color='black',linewidth=0.5)
    # lns = ln1+ln2+ln4+ln3 #+l4#+lns5#+lns6+lns7
    # labs = [l.get_label() for l in lns]
    # ax.legend(lns, labs, ncol=4, bbox_to_anchor=(1.0, 1.1))
    # axt.set_ylabel('Load')
    # ax.set_ylabel('Difference [$\circ$C]')
    # ax.set_xlabel('Time (hours)')
    # fig.tight_layout()
    # fig.savefig('figures/paperError.svg', format='svg')
    
    #sys.exit(0)

    fig = plt.figure( figsize=(4,4)) #[6.4, 4.8] subplot_kw={"projection": "3d"})
    ax = plt.axes(projection='3d')
    #ax.set_frame_on(False)
    plt.margins(x=0,y=0, tight=True)
    #ax.margins(x=0,y=0)
    ax.tick_params(pad=-3.5)
    #ax.view_init(60,45)
    ax.view_init(30,37.5)
    ax.w_xaxis.pane.set_color('w');
    ax.w_yaxis.pane.set_color('w');
    ax.w_zaxis.pane.set_color('w');
    x_pos = [1] * len(date_range)
    l1 = ax.plot3D(date_range,x_pos,(meanHST[:,int(0.70*80)]), label='$\hat\Theta_{W} (0.70,t)$',color='C0')
    x_pos = [3] * len(date_range)
    l2 = ax.plot3D(date_range,x_pos,(meanHST[:,int(0.85*80)]), label='$\hat\Theta_{W} (0.85,t)$',color='C1')
    x_pos = [2] * len(date_range)
    l3 = ax.plot3D(date_range,x_pos,(meanHST[:,int(0.75*80)]), label='$\hat\Theta_{W} (0.75,t)$',color='C2')
    x_pos = [1] * len(date_range)
    l11 = ax.plot3D(date_range,x_pos,TWC1, label='FOS1',alpha=0.8,color='C3')    
    x_pos = [3] * len(date_range)
    l21 = ax.plot3D(date_range,x_pos,TWC2, label='FOS2',alpha=0.8,color='C4')
    # fill_between_3d(ax, date_range, x_pos, #data_csv['Datetime'],
    #                 #mean_HST[:,int(0.85*80)] + std_HST[:,int(0.85*80)],
    #                 np.array(max_HST)[:,int(0.85*80)],
    #                 date_range, x_pos,
    #                 #mean_HST[:,int(0.85*80)] + std_HST[:,int(0.85*80)],
    #                 np.array(min_HST)[:,int(0.85*80)],
    #                 color='black', alpha=1)
    x_pos = [2] * len(date_range)
    l31 = ax.plot3D(date_range,x_pos,TWC4, label='FOS3',alpha=0.8,color='C5')
    x_pos = [1] * len(date_range)
    #l4 = ax.plot3D(x_pos,date_range,iecHST, label='IEC',alpha=0.8)
    lns = l1+l11+l2+l21+l3+l31#+l4 #+l4#+lns5#+lns6+lns7
    labs = [l.get_label() for l in lns]
    ax.invert_xaxis()
    ax.legend(lns,labs, ncol=3,loc='upper center', 
              bbox_to_anchor=(0.44, 1.05),columnspacing=0) #lns, labs
    ax.zaxis.set_rotate_label(False)
    ax.set_zlabel('Temperature $\circ$C',rotation=90,labelpad=-8)
    ax.yaxis.set_rotate_label(False)
    ax.set_ylabel('Position (x)',labelpad=-2.5)
    ax.xaxis.set_rotate_label(False)
    ax.set_xlabel('Time (hours)',labelpad=0.5)#,rotation=30)
    #ax.set(yticklabels=['A','B','C'])
    ax.set_yticks([1,2,3])
    ax.set(yticklabels=['0.70','0.75','0.85'])
    #axt.set_ylabel('Temperature as $\circ$C difference (Error)')
    #fig.tight_layout() #pad=0.01)
    fig.savefig('figures/paper17.svg',bbox_inches='tight', format='svg',pad_inches=0)
    #fig.show()

    #fig, ax = plt.subplots()
    fig, ax = plt.subplots(2, 1, sharex=True, figsize=(6.4, 5))  # figsize=(12,9))
    l1 = ax[0].plot(data_csv['Datetime'],10000*(meanFAA[:,int(0.85*80)]), label=r'$V_{PINN}$',color='C2')
    ax[0].fill_between(data_csv['Datetime'],
                    10000*maxFAA[:,int(0.85*80)],
                    10000*minFAA[:,int(0.85*80)],
                    color='C2', alpha=0.5)
    FAAmeas = np.array(list(map(FAA_from_HST,TWC2)))
    #FAAmeas =
    l2 = ax[0].plot(data_csv['Datetime'],10000*iecFAA, label=r'$V_{IEC}$',alpha=0.8,color='C0')
    l3 = ax[0].plot(data_csv['Datetime'],10000*FAAmeas, label=r'$V_{FOS}$',alpha=0.8, color='C3')
    lns = l1+l2+l3 #+l4#+lns5#+lns6+lns7
    labs = [l.get_label() for l in lns]
    ax[0].legend(lns, labs)
    #ax[0].set_ylabel('V(x,t) (10\superscript{-5} hours)')
    ax[0].set_ylabel(r'$V(x,t) (10^{-5} hours)$')
    ax[1].set_ylabel('Relative error')
    l4 = ax[1].plot(data_csv['Datetime'],np.abs(meanFAA[:,int(0.85*80)] - FAAmeas)/FAAmeas,
                     label= r'$e_{vPINN}$',alpha=0.8, color='C2')
    l5 = ax[1].plot(data_csv['Datetime'], np.abs(iecFAA - FAAmeas) / FAAmeas,
                        label = r'$e_{vIEC}$', alpha = 0.8, color='C0')
    lns = l4 + l5  # +l4#+lns5#+lns6+lns7
    labs = [l.get_label() for l in lns]
    ax[1].legend(lns,labs)
    #axt.set_ylabel('Temperature as $\circ$C difference (Error)')
    fig.savefig('figures/PaperFig17.svg', format='svg')
    
    fig, ax = plt.subplots()
    l1 = ax.plot(date_range,(meanFAA_ACC[:,int(0.85*80)]), label='PINN TW2',color='C0')
    ax.fill_between(date_range,
                    maxFAA_ACC[:,int(0.85*80)],
                    minFAA_ACC[:,int(0.85*80)],
                    color='C0', alpha=0.5)
    # l3 = ax.plot(data_csv['Datetime'],(meanFAA_ACC[:,int(0.75*80)]), label='PINN TW4',color='C1')
    # ax.fill_between(data_csv['Datetime'],
    #                 maxFAA_ACC[:,int(0.75*80)],
    #                 minFAA_ACC[:,int(0.75*80)],
    #                 color='C1', alpha=0.5)
    # l2 = ax.plot(data_csv['Datetime'],(meanFAA_ACC[:,int(0.7*80)]), label='PINN TW1',color='C2')
    # ax.fill_between(data_csv['Datetime'],
    #                 maxFAA_ACC[:,int(0.7*80)],
    #                 minFAA_ACC[:,int(0.7*80)],
    #                 color='C2', alpha=0.5)
    l4 = ax.plot(date_range,iecFAA_ACC, label='IEC',alpha=0.8, color='C3')
    l5 = ax.plot(date_range,np.cumsum(list(map(FAA_from_HST,TWC2))), label='TW2',alpha=0.8, color='C1')
    #l6 = ax.plot(data_csv['Datetime'],np.cumsum(list(map(FAA_from_HST,TWC1))), label='TW1',alpha=0.8, color='C4')
    #l7 = ax.plot(data_csv['Datetime'],np.cumsum(list(map(FAA_from_HST,TWC4))), label='TW4',alpha=0.8, color='C6')
    lns = l1+l4+l5 #l2+l3+l4+l5+l6+l7
    labs = [l.get_label() for l in lns]
    ax.legend() #lns, labs
    ax.set_ylabel('LOL (minutes)')
    axt.set_ylabel('Time (hours)')
    fig.savefig('figures/paper13.svg', format='svg')
    
    ####TABLE FOR FAA ACC for FOS1/2/3 PINNh1/h2/h3 IEC daily 60*24 = 1440-1
    
    dictFAA = {}
    for idx in range(1439,5760,1440):
        print(idx)
        idxH = int( (idx + 1)/60 )
        dictFAA[idxH] = {}
        dictFAA[idxH]['FOS1'] = np.cumsum(list(map(FAA_from_HST,TWC1)))[idx]
        dictFAA[idxH]['FOS2'] = np.cumsum(list(map(FAA_from_HST,TWC2)))[idx]
        dictFAA[idxH]['FOS3'] = np.cumsum(list(map(FAA_from_HST,TWC4)))[idx]
        dictFAA[idxH]['IEC'] = iecFAA_ACC[idx]
        dictFAA[idxH]['PINN1'] = meanFAA_ACC[:,int(0.70*80)][idx]
        dictFAA[idxH]['PINN2'] = meanFAA_ACC[:,int(0.85*80)][idx]
        dictFAA[idxH]['PINN3'] = meanFAA_ACC[:,int(0.75*80)][idx]
    df_tmp = pd.DataFrame(dictFAA)
    print(df_tmp.to_latex())
            
    print(meanTOT)
    print(meanHST)
    print(meanFAA)
    print(len(tot_list))
    #sys.exit(0)
    
    
    N_f = 2000
    layers = [2, 20,20,20,3]
    
    N_u = days_total * 24 * 84 #%70 #half-points

    datacsv = data_csv
    #TOT = datacsv['Oil temperture 2'] 
    #Tamb = datacsv['Canal 2']
    Tamb = datacsv['Ambient temperature']
    #Tamb = datacsv['2 metre temperature'] - 273
    
    actual_winding_temp = [ TWC1, TWC2, TWC4 ]

    #time_range = np.array([ np.arange(0,1,1/len(TOT)) ])
    #time_range = np.array([ np.arange(0,len(TOT)) ])
    #time_range = np.array([ range(len(TOT))])
    time_range = np.array([ range(len(TOT)) ]) / 60 #TEST
    time_range = time_range.reshape((-1,1))
    #time_range_dates = np.array( datacsv['Datetime'][:] )
    time_range_dates = list( datacsv['Datetime'][:] )

    data_value_tot = np.array( [ Tamb , TOT  ] )
    data_value_tot = data_value_tot.reshape((-1,1))
    data_range_tot = np.asarray( [0.0, 1.0] ) #Top oil
    data_range_tot = data_range_tot.reshape((-1,1))
    data_value_a = np.array( [ Tamb , Tamb ] )
    data_value_a = data_value_a.reshape((-1,1))
    data_value_k = np.array( [ K , K ] )
    data_value_k = data_value_k.reshape((-1,1))
    
    data_k = np.array(K)
    data_tot = np.array(TOT)
    data_tamb = np.array(Tamb)
    
    Exact = data_value_tot
    x = data_range_tot
    t = time_range

    X, T = np.meshgrid(x,t)
    
    X_star = np.hstack((X.flatten()[:,None], T.flatten()[:,None]))
    u_star = Exact.flatten()[:,None]              

    data_range_new_step = 0.0125
    data_range_new = np.arange( 0.0, 1.0001, data_range_new_step ) #Top oil vertical domain definition.
    data_range_new = data_range_new.reshape((-1,1))
        
    newX, newT = np.meshgrid(data_range_new,t)
        
    new_star = np.hstack((newX.flatten()[:,None], newT.flatten()[:,None]))

    # Doman bounds
    lb = X_star.min(0)
    ub = X_star.max(0)    
        
    xx1 = np.hstack((X[0:1,:].T, T[0:1,:].T))
    uu1 = Exact[0:1,:].T
    xx2 = np.hstack((X[:,0:1], T[:,0:1]))
    uu2 = Exact[:,0:1]
    xx3 = np.hstack((X[:,-1:], T[:,-1:]))
    uu3 = Exact[:,-1:]
    
    # X_u_train = np.vstack([xx1, xx2, xx3])
    # X_f_train = lb + (ub-lb)*lhs(2, N_f)
    # X_f_train = np.vstack((X_f_train, X_u_train))
    # u_train = np.vstack([uu1, uu2, uu3])
    
    #idx = [ 0,1,2,3,4,5,6,7,8,9 ]
    # idx = np.random.choice(X_u_train.shape[0], N_u, replace=False)
    # X_u_train = X_u_train[idx, :]
    # u_train = u_train[idx,:]

    aa1 = data_value_a[0:1,:].T
    aa2 = data_value_a[:,0:1]
    aa3 = data_value_a[:,-1:]
    # a_train = np.vstack([aa1, aa2, aa3])
    # a_train = a_train[idx,:]
    kk1 = data_value_k[0:1,:].T
    kk2 = data_value_k[:,0:1]
    kk3 = data_value_k[:,-1:]
    # k_train = np.vstack([kk1, kk2, kk3])
    # k_train = k_train[idx,:]
    #Containers to store everything
    VU_pred = []
    VK_pred = []
    VA_pred = []
    VMaxOil = []
    VHST = []
    VFAA = []
    VFAA_ACC = []
    VLoss = []
    MSE = {}
    MSE[11] = []
    MSE[12] = []
    MSE[14] = []
    MSE[21] = []
    MSE[22] = []
    MSE[24] = []
    MSE[41] = []
    MSE[42] = []
    MSE[44] = []
    
    now = datetime.now() 
    date_time = now.strftime("%Y%m%d%H%M") #datetime as save directory
    os.makedirs(date_time)
    os.chdir(date_time)
    os.makedirs('figures')
    os.makedirs('CSV')
    
    iecHST = HST_from_TOT(data_k, data_tot, D_Theta_TO_R, D_Theta_HST_R, tau_TO, tau_W, R, y, x, k11, k21, k22, delta_T)
    FAA_IEC = list(map(FAA_from_HST,iecHST))

    
    for run_iterator in range(0):
        
        X_u_train = np.vstack([xx1, xx2, xx3])
        X_f_train = lb + (ub-lb)*lhs(2, N_f)
        X_f_train = np.vstack((X_f_train, X_u_train))
        u_train = np.vstack([uu1, uu2, uu3])
        
        idx = np.random.choice(X_u_train.shape[0], N_u, replace=False)
        X_u_train = X_u_train[idx, :]
        u_train = u_train[idx,:]

        #aa1 = data_value_a[0:1,:].T
        #aa2 = data_value_a[:,0:1]
        #aa3 = data_value_a[:,-1:]
        a_train = np.vstack([aa1, aa2, aa3])
        a_train = a_train[idx,:]
        #kk1 = data_value_k[0:1,:].T
        #kk2 = data_value_k[:,0:1]
        #kk3 = data_value_k[:,-1:]
        k_train = np.vstack([kk1, kk2, kk3])
        k_train = k_train[idx,:]
           
        model = PhysicsInformedNN(X_u_train, u_train, a_train, k_train, X_f_train, layers, lb, ub, rba=0)
        NNmodel = NN(X_u_train, u_train, a_train, k_train, X_f_train, layers, lb, ub)
            
        start_time = time.time()                
        model.train(10000)
        elapsed = time.time() - start_time                
        print('Training time: %.4f' % (elapsed))
        NNmodel.train()
        
        u_star = Exact.flatten()[:,None]              
        u_pred, a_pred, k_pred, f_pred = model.predict(new_star)
        NNu_pred, NNa_pred, NNk_pred = NNmodel.predict(new_star)
        
        #error_u = np.linalg.norm(u_star-u_pred,2)/np.linalg.norm(u_star,2)
        #print('Error u: %e' % (error_u))
        U_pred = griddata(new_star, u_pred.flatten(), (newX, newT), method='cubic')
        K_pred = griddata(new_star, k_pred.flatten(), (newX, newT), method='cubic')
        A_pred = griddata(new_star, a_pred.flatten(), (newX, newT), method='cubic')
        F_pred = griddata(new_star, f_pred.flatten(), (newX, newT), method='cubic')

        NNU_pred = griddata(new_star, NNu_pred.flatten(), (newX, newT), method='cubic')
        NNA_pred = griddata(new_star, NNa_pred.flatten(), (newX, newT), method='cubic')
        NNK_pred = griddata(new_star, NNk_pred.flatten(), (newX, newT), method='cubic')
        
        #U__pred = U_pred.reshape(-1,1) 
        E_up = Exact[:N_u,0:1]
        E_down = Exact[-N_u:,0:1]
        E_up2 = u_pred[:N_u,0:1]
        E_down2 = u_pred[-N_u:,0:1]
        #u_p = [ np.vstack((u_pred[:N_u],u_pred[-N_u:])) ]
        #Error_up = ( np.square( np.abs(E_up - E_up2) ) ).mean()
        #Error_down = ( np.square( np.abs(E_down - E_down2) ) ).mean()
        #Error_u = (np.square(Error)).mean()
        #print('Error pred: %e' % ((Error_up + Error_down)/2))
        
        VLoss.append(F_pred)
        VU_pred.append(U_pred)
        VK_pred.append(K_pred)
        VA_pred.append(A_pred)
        df_tmp = pd.DataFrame(U_pred)
        df_tmp.to_csv('CSV/TOTpred_run' + str(run_iterator) + '.csv' )
        df_tmp = pd.DataFrame(K_pred)
        df_tmp.to_csv('CSV/Kpred_run' + str(run_iterator) + '.csv' )
        df_tmp = pd.DataFrame(A_pred)
        df_tmp.to_csv('CSV/Apred_run' + str(run_iterator) + '.csv' )
        
        df_tmp = pd.DataFrame(NNU_pred)
        df_tmp.to_csv('CSV/NNTOTpred_run' + str(run_iterator) + '.csv' )
        df_tmp = pd.DataFrame(NNK_pred)
        df_tmp.to_csv('CSV/NNKpred_run' + str(run_iterator) + '.csv' )
        df_tmp = pd.DataFrame(NNA_pred)
        df_tmp.to_csv('CSV/NNApred_run' + str(run_iterator) + '.csv' )
        
        saveLoss(model, 'CSV/LOSS_run' + str(run_iterator) + '.csv' )
        saveLoss(NNmodel, 'CSV/NNLOSS_run' + str(run_iterator) + '.csv' )
        
        iecTOT_Tamb = TOT_trans(data_k, data_tamb ,D_Theta_TO_R, D_Theta_HST_R, tau_TO, tau_W, R, y, x, k11, k21, k22, delta_T)
        
        # print('@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@')
        # print('@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@')
        # print('@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@')
        # print('@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@')
        # print(vTOT_Tamb)
        # print('@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@')
        # print('@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@')
        # print('@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@')
        # print('@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@')
        
        #iecHSTtamb = HST_from_TOT(data_k, iecTOT_Tamb, D_Theta_TO_R, D_Theta_HST_R, tau_TO, tau_W, R, y, x, k11, k21, k22, delta_T)
        df = pd.DataFrame(U_pred)
        idxm = df.idxmax(axis=1)
        max_list = []
        for sidx in idxm:
            max_list.append(data_range_new[sidx][0])
        VMaxOil.append(max_list)    
        ######################################################################
        ############################# Plotting ###############################
        ######################################################################    
        # fig, ax = plt.subplots(2,1,sharex=True,figsize=(12,8),
        #                        gridspec_kw={'height_ratios': [2,3]}, 
        #                        constrained_layout=True
        #                        )
        # im = ax[0].imshow(U_pred.T, interpolation='nearest', cmap='rainbow', 
        #               extent=[t.min(), t.max(), x.min(), x.max()], 
        #               origin='lower', aspect='auto')
        # divider = make_axes_locatable(ax[0])
        # cax = divider.append_axes("right", size="3%", pad=0.15)
        # ax[0].figure.colorbar(im,ax=ax[0],cax=cax)
    
        # ax[0].plot(X_u_train[:,1], X_u_train[:,0], 'kx', label = 'Data (%d points)' % (u_train.shape[0]), markersize = 1, clip_on = False)
        
        # #line = np.linspace(x.min(), x.max(), 2)[:,None]
        # line = np.linspace(x.min(), x.max(), 2)[:,None]
        # for day in range(24*60,days_total*24*60,24*60):
        #     ax[0].plot(t[day]*np.ones((2,1)), line, 'w-', linewidth = 1)


        # ax[0].plot(t, max_list,'kx',marker="s", markersize=3, color='white',label = 'Max Oil Temp.' )
        # #df.to_csv('figures/u_pred.csv')
        # #idxm.to_csv('figures/idxm.csv')
        # #pd.DataFrame(max_list).to_csv('figures/maxList.csv')
    
        # #ax[1].set_xlabel('$t$')
        # ax[0].set_ylabel('$x$')
        # ax[0].legend(frameon=False, loc = 'best')
        # ax[0].set_title('$u(t,x)$', fontsize = 10)
        
        # lns1 = ax[1].plot(t,Tamb, label='Tamb')
        # lns21 = ax[1].plot(t,U_pred.T[0,:], label='PINN Tamb')
        # lns2 = ax[1].plot(t,TOT,label='TOT')
        # lns22 = ax[1].plot(t,U_pred.T[-1,:], label='PINN TOT')
        # axt = ax[1].twinx()
        # lns3 = axt.plot(t,K, label='Load',color='grey')
        # lns23 = axt.plot(t,K_pred.T.mean(axis=0), label='PINN Load',color='yellow')
        # axt.errorbar(t,K_pred.T.mean(axis=0),K_pred.T.std(axis=0),label='PINN Load',color='yellow',alpha=0.05)
        # lns = lns1+lns21+lns2+lns22+lns3+lns23
        # labs = [l.get_label() for l in lns]
        # ax[1].legend(lns, labs)
        
        # #divider2 = make_axes_locatable(ax[1])
        # #cax2 = divider2.append_axes("right", size="3%", pad=0.15)
        # #cax2.remove()
        
        # my_dates_xticklabels = [time_range_dates[0]]
        # my_dates_xtickpos = [0]
        # for day in range(24*60,days_total*24*60,24*60):
        #     ax[0].plot(t[day]*np.ones((2,1)), line, 'w-', linewidth = 1)
        #     my_dates_xticklabels.append( time_range_dates[day] )
        #     my_dates_xtickpos.append( day )
        # my_dates_xticklabels.append( time_range_dates[(days_total*24*60) - 1] )
        # my_dates_xtickpos.append( (days_total*24*60) - 1 )
    
        # #ax[0].set_xticks( np.array ( xtickpos ) / 60)
        # #ax[0].set_xticklabels(xticklabels)
        # #ax[1].set_xticks( np.array( xtickpos ) / 60)
        # #ax[1].set_xticklabels(xticklabels)
    
        # fig.show()    
        # savefig('./figures/PinTOT.svg')
        HST_pred = np.full_like(U_pred,-666)
        FAA_pred = np.full_like(U_pred,-1)
        FAA_ACC_pred = np.full_like(U_pred,-1)
        print(len(HST_pred[:,0]))
        for i in range(0,len(U_pred[0,:])):
            #print(U_pred[:,i])
            HST_tmp = HST_from_TOT(data_k, U_pred.T[i,:], D_Theta_TO_R, D_Theta_HST_R, tau_TO, tau_W, R, y, x, k11, k21, k22, delta_T)
            #print(np.mean(HST_tmp - U_pred.T[i:]))
            HST_pred[:,i] = HST_tmp
            FAA_pred[:,i] = list(map(FAA_from_HST,HST_tmp)) #FAA_from_HST(HST_tmp)
            FAA_ACC_pred[:,i] = np.cumsum(FAA_pred[:,i])
        VHST.append(HST_pred)
        VFAA.append(FAA_pred)
        VFAA_ACC.append(FAA_ACC_pred)
        
        tw1 = HST_pred[:,int(0.70/data_range_new_step)]
        tw2 = HST_pred[:,int(0.85/data_range_new_step)]
        tw4 = HST_pred[:,int(0.75/data_range_new_step)]

        MSE[11].append( (np.square(TWC1 - tw1)).mean(axis=0) )
        MSE[12].append( (np.square(TWC1 - tw2)).mean(axis=0) )
        MSE[14].append( (np.square(TWC1 - tw4)).mean(axis=0) )
        MSE[21].append( (np.square(TWC2 - tw1)).mean(axis=0) )
        MSE[22].append( (np.square(TWC2 - tw2)).mean(axis=0) )
        MSE[24].append( (np.square(TWC2 - tw4)).mean(axis=0) )
        MSE[41].append( (np.square(TWC4 - tw1)).mean(axis=0) )
        MSE[42].append( (np.square(TWC4 - tw2)).mean(axis=0) )
        MSE[44].append( (np.square(TWC4 - tw4)).mean(axis=0) )
        ########HST figure############
        # fig, ax = plt.subplots(2,1,sharex=True,figsize=(16,10),constrained_layout=True)
        
        # im = ax[0].imshow(HST_pred.T, interpolation='nearest', cmap='rainbow', 
        #              extent=[t.min(), t.max(), x.min(), x.max()], 
        #              origin='lower', aspect='auto')
        # divider = make_axes_locatable(ax[0])
        # #cax = divider.append_axes("right", size="5%", pad=0.05)
        # fig.colorbar(im,ax=ax[0])
        
        # line = np.linspace(x.min(), x.max(), 2)[:,None]
        # for day in range(24*60,days_total*24*60,24*60):
        #     ax[0].plot(t[day]*np.ones((2,1)), line, 'w-', linewidth = 1)
        
        # df_tmp = pd.DataFrame(HST_pred)
        # idxm = df_tmp.idxmax(axis=1)
        # #idxr = df_tmp.iloc[::-1].idxmax(axis=1)
        # max_list = []
        # for sidx in idxm:
        #     max_list.append(data_range_new[sidx][0])
        # ax[0].plot(t, max_list,'kx',marker="s", markersize=2, color='white',label = 'Max Winding Temp.' )
        
        # ax[1].set_xlabel('$t$')
        # ax[0].set_ylabel('$x$')
        # ax[0].legend(frameon=False, loc = 'best')
        # ax[0].set_title('$widing temperature(t,x)$', fontsize = 10) 
        
        # lns0 = ax[1].plot(t,TWC1, label='TW1',alpha=0.8)
        # lns1 = ax[1].plot(t,TWC2, label='TW2',alpha=0.8)
        # lns2 = ax[1].plot(t,TWC4,label='TW4',alpha=0.8)
        
        # lns3 = ax[1].plot(t,HST_pred[:,int(0.70/data_range_new_step)],label='0.70',alpha=0.8)
        # lns4 = ax[1].plot(t,HST_pred[:,int(0.85/data_range_new_step)],label='0.85',alpha=0.8)
        # lns5 = ax[1].plot(t,HST_pred[:,int(0.75/data_range_new_step)],label='0.75',alpha=0.8)

        # #lns3 = ax[1].plot(t,HST_pred.T[0,:], label='PINN TW-')
        # #lns4 = ax[1].plot(t,HST_pred.T[-1,:], label='PINN TW+')
        
        # #axt = ax[1].twinx()
        # #lns5 = axt.plot(t,K, label='Load')
        # #lns6 = axt.plot(t,K_pred.T.max(axis=0), label='PINN Load+')
        # #lns7 = axt.plot(t,K_pred.T.min(axis=0), label='PINN Load-')
        # lns = lns0+lns1+lns2+lns3+lns4+lns5#+lns6+lns7
        # labs = [l.get_label() for l in lns]
        # ax[1].legend(lns, labs)    
        #for axe in ax:
        #    axe.set_anchor('E')
        #savefig('./figures/PihHST.svg')
        #exit(0)
        # #Find nearest value in array
        # #array = np.asarray(array)
        # #idx = (np.abs(array - value)).argmin()
        # for sensor_placement in sensor_placements:
        #     idx = (np.abs(data_range_new - sensor_placement)).argmin()
        #     myTempWinding = HST_pred[:,idx]
        #     for winding in actual_winding_temp:
        #         mse = (np.square(winding - myTempWinding)).mean(axis=0)
        #         #print('Sensor place idx : ', idx, ' at ',data_range_new[idx] ,' mse: ', mse)
        # vFAA_pred = list()
        # vFAA_pred_names = list()
        # for winding in actual_winding_temp:        
        #     min_value = np.square(HST_pred.T[0,:] - winding).mean(axis=0)
        #     idx = 0
        #     for i in range(1,len(HST_pred[0,:])):
        #         mse = np.square(HST_pred.T[i,:] - winding).mean(axis=0)
        #         if mse < min_value:
        #             min_value = mse
        #             idx = i
        #     faa_pred = list(map(FAA_from_HST,HST_pred.T[idx,:]))
        #     vFAA_pred.append(faa_pred)
        #     vFAA_pred_names.append( 'x:' +  str(data_range_new[idx]) )
        #     print('Sensor at place idx : ', idx, ' at ',data_range_new[idx] ,' mse: ', min_value, ' FAA: ', np.sum(faa_pred))
        # #vFAA_TOT = list(map(FAA_from_HST,vHST_pred[-1,:]))
        #FAA_Tamb = list(map(FAA_from_HST,iecHSTtamb))
        #print('FAA Tamb : ', np.sum(FAA_Tamb), ' TOT : ' , np.sum(FAA_IEC))
        ##########FAA##########figure
        # fig, ax = plt.subplots(3,1,sharex=True,figsize=(12,14),constrained_layout=True) 
        # im = ax[0].imshow(FAA_pred.T, interpolation='nearest', cmap='rainbow', 
        #              extent=[t.min(), t.max(), x.min(), x.max()], 
        #              origin='lower', aspect='auto')
        # im2 = ax[2].imshow(FAA_ACC_pred.T, interpolation='nearest', cmap='rainbow', 
        #              extent=[t.min(), t.max(), x.min(), x.max()], 
        #              origin='lower', aspect='auto')
        # plt.xlim( t.min(), t.max() )
        # #divider = make_axes_locatable(ax[0])
        # #cax = divider.append_axes("right", size="5%", pad=0.05)
        # ax[0].set_title('$FAA (t,x)$', fontsize = 10) 
        # #divider = make_axes_locatable(ax[0])
        # #cax = divider.append_axes("right", size="5%", pad=0.05)
        # cbar = ax[0].figure.colorbar(im,ax=ax[0])
        # cbar = ax[2].figure.colorbar(im2,ax=ax[2])
        # lns0 = ax[1].plot(t,FAA_IEC,label='IEC TOT')
        # lns1 = ax[1].plot(t,FAA_pred[:,int(0.70/data_range_new_step)],label='0.70')
        # lns2 = ax[1].plot(t,FAA_pred[:,int(0.85/data_range_new_step)],label='0.85')
        # lns3 = ax[1].plot(t,FAA_pred[:,int(0.75/data_range_new_step)],label='0.75')
        
        # lns4 = ax[1].plot(t,list(map(FAA_from_HST,TWC1)),label='TW1 0.70')
        # lns5 = ax[1].plot(t,list(map(FAA_from_HST,TWC2)),label='TW2 0.85')
        # lns6 = ax[1].plot(t,list(map(FAA_from_HST,TWC4)),label='TW4 0.75')
        
        # lns = lns0+lns1+lns2+lns3+lns4+lns5+lns6#+lns7
        # labs = [l.get_label() for l in lns]
        # ax[1].legend(lns, labs)
        # #ax[1].set_xlim(t.min(), t.max())

        # savefig('./figures/PinnFAA.svg')

#    model.save_weights()
    meanUpred = np.mean(VU_pred,axis=0)
    #meanKpred = np.mean(VK_pred,axis=0)
    #maxUpred = np.max(VU_pred,axis=0)
    #minUpred = np.min(VK_pred,axis=0)
    #stdUpred = np.std(VU_pred,axis=0)
    #stdKpred = np.std(VK_pred,axis=0)
    meanHST = np.mean(VHST,axis=0)
    stdHST = np.std(VHST,axis=0)
    varHST = np.var(VHST,axis=0)
    meanLOSS = np.mean(VLoss,axis=0)
    #stdevHST = np.std(VHST,axis=0)
    meanFAA = np.mean(VFAA,axis=0)
    meanFAA_ACC = np.mean(VFAA_ACC,axis=0)
    
    #tw1 = meanHST[:,int(0.70/data_range_new_step)] #Canal
    #tw2 = meanHST[:,int(0.85/data_range_new_step)] #Canal
    #tw4 = meanHST[:,int(0.75/data_range_new_step)] #AT (Alta Tension?)

    # mse11.append( (np.square(TWC1 - tw1)).mean(axis=0) )
    # mse12.append( (np.square(TWC1 - tw2)).mean(axis=0) )
    # mse14.append( (np.square(TWC1 - tw4)).mean(axis=0) )
    # mse21.append( (np.square(TWC2 - tw1)).mean(axis=0) )
    # mse22.append( (np.square(TWC2 - tw2)).mean(axis=0) )
    # mse24.append( (np.square(TWC2 - tw4)).mean(axis=0) )
    # mse41.append( (np.square(TWC4 - tw1)).mean(axis=0) )
    # mse42.append( (np.square(TWC4 - tw2)).mean(axis=0) )
    # mse44.append( (np.square(TWC4 - tw4)).mean(axis=0) )
    df_tmp = pd.DataFrame(MSE)
    df_tmp.to_csv('CSV/MSE.csv' )
    #df_tmp = pd.DataFrame(meanLOSS)
    #df_tmp.to_csv('CSV/LOSS.csv')
    #df_tmp = pd.DataFrame(stdHST)
    #df_tmp.to_csv('CSV/HSTstd.csv')
    #df_tmp = pd.DataFrame(meanHST)
    #df_tmp.to_csv('CSV/HSTmean.csv')
    #df_tmp = pd.DataFrame(meanFAA)
    #df_tmp.to_csv('CSV/FAA.csv')
        
    fig, ax = plt.subplots(2,1,sharex=True,figsize=(12,8),
                           gridspec_kw={'height_ratios': [2,3]}, 
                           constrained_layout=True
                           )
    exit(0)
    #meanVUpred = np.mean([a.matrix for a in VU_pred[:]], axis=0)
    im = ax[0].imshow(meanUpred.T, interpolation='nearest', cmap='rainbow', 
                  extent=[t.min(), t.max(), x.min(), x.max()], 
                  origin='lower', aspect='auto')
    #divider = make_axes_locatable(ax[0])
    #cax = divider.append_axes("right", size="3%", pad=0.15)
    ax[0].figure.colorbar(im,ax=ax[0])
    
    lns1 = ax[0].plot(X_u_train[:,1], X_u_train[:,0], 'kx', label = 'Data (%d points)' % (u_train.shape[0]), markersize = 1, clip_on = False)
    for maxOil in VMaxOil:
        lns2 = ax[0].plot(t, maxOil,'kx',marker="s", markersize=2, color='white',label = 'Max Oil Temp.' )
        #line = np.linspace(x.min(), x.max(), 2)[:,None]
    line = np.linspace(x.min(), x.max(), 2)[:,None]
    for day in range(24*60,days_total*24*60,24*60):
        ax[0].plot(t[day]*np.ones((2,1)), line, 'w-', linewidth = 1)

        #df.to_csv('figures/u_pred.csv')
        #idxm.to_csv('figures/idxm.csv')
        #pd.DataFrame(max_list).to_csv('figures/maxList.csv')
    
    lns = lns1+lns2 #+lns3+lns23
    labs = [l.get_label() for l in lns]
    #ax[1].legend(lns, labs)
        #ax[1].set_xlabel('$t$')
    ax[0].set_ylabel('$x$')
    ax[0].legend(lns,labs,frameon=False, loc = 'best')
    ax[0].set_title('$u(t,x)$ days ahead : ' + str(days_ahead), fontsize = 10)
        
    lns1 = ax[1].plot(t,Tamb, label='Tamb')
    lns21 = ax[1].plot(t,meanUpred.T[0,:], label='PINN Tamb')
    #errorbar(t,meanUpred.T.mean(axis=0),Kpred.T.std(axis=0),label='PINN Load',color='yellow',alpha=0.05)
    lns2 = ax[1].plot(t,TOT,label='TOT')
    lns22 = ax[1].plot(t,meanUpred.T[-1,:], label='PINN TOT')
    #lns4,err,oth = ax[1].errorbar(t,meanUpred.T[-1,:],stdUpred.T[-1,:],label='PINN TOT',alpha=0.5)
    #errorbar(t,K_pred.T.mean(axis=0),K_pred.T.std(axis=0),label='PINN Load',color='yellow',alpha=0.05)
    axt = ax[1].twinx()
    #lns3 = axt.plot(t,K, label='Load',color='grey')
        # lns23 = axt.plot(t,K_pred.T.mean(axis=0), label='PINN Load',color='yellow')
        # axt.errorbar(t,K_pred.T.mean(axis=0),K_pred.T.std(axis=0),label='PINN Load',color='yellow',alpha=0.05)
    lns = lns1+lns2+lns21+lns22 #+lns3+lns23
    labs = [l.get_label() for l in lns]
    ax[1].legend(lns, labs)
    #ax[1].legend()    
    #divider2 = make_axes_locatable(ax[1])
    #cax2 = divider2.append_axes("right", size="3%", pad=0.15)
    #cax2.remove()
        
    # my_dates_xticklabels = [time_range_dates[0]]
    # my_dates_xtickpos = [0]
    # for day in range(24*60,days_total*24*60,24*60):
    #     my_dates_xticklabels.append( time_range_dates[day] )
    #     my_dates_xtickpos.append( day )
    # my_dates_xticklabels.append( time_range_dates[(days_total*24*60) - 1] )
    # my_dates_xtickpos.append( (days_total*24*60) - 1 )
    
        #ax[0].set_xticks( np.array ( xtickpos ) / 60)
        #ax[0].set_xticklabels(xticklabels)
        #ax[1].set_xticks( np.array( xtickpos ) / 60)
        #ax[1].set_xticklabels(xticklabels)
    
    #fig.show()
    fig.savefig('./figures/PinTOT.svg', format='svg')

    #####HST images#####
    fig, ax = plt.subplots(2,1,sharex=True,figsize=(16,10),constrained_layout=True)
        
    im = ax[0].imshow(meanHST.T, interpolation='nearest', cmap='rainbow', 
                  extent=[t.min(), t.max(), x.min(), x.max()], 
                  origin='lower', aspect='auto')
    divider = make_axes_locatable(ax[0])
    #cax = divider.append_axes("right", size="5%", pad=0.05)
    fig.colorbar(im,ax=ax[0])
    
    line = np.linspace(x.min(), x.max(), 2)[:,None]
    for day in range(24*60,days_total*24*60,24*60):
        ax[0].plot(t[day]*np.ones((2,1)), line, 'w-', linewidth = 1)
    
    df_tmp = pd.DataFrame(meanHST)
    idxm = df_tmp.idxmax(axis=1)
    #idxr = df_tmp.iloc[::-1].idxmax(axis=1)
    max_list = []
    for sidx in idxm:
        max_list.append(data_range_new[sidx][0])
    ax[0].plot(t, max_list,'kx',marker="s", markersize=2, color='white',label = 'Max Winding Temp.' )
        
    #ax[1].set_xlabel('$t$')
    ax[0].set_ylabel('$x$')
    ax[0].legend(frameon=False, loc = 'best')
    ax[0].set_title('$widing temperature(t,x)$', fontsize = 10) 
        
    lns0 = ax[1].plot(t,TWC1, label='TW1',alpha=0.8)
    lns1 = ax[1].plot(t,TWC2, label='TW2',alpha=0.8)
    lns2 = ax[1].plot(t,TWC4,label='TW4',alpha=0.8)
        
    lns3 = ax[1].plot(t,meanHST[:,int(0.70/data_range_new_step)],label='0.70',alpha=0.8)
    lns4 = ax[1].plot(t,meanHST[:,int(0.85/data_range_new_step)],label='0.85',alpha=0.8)
    lns5 = ax[1].plot(t,meanHST[:,int(0.75/data_range_new_step)],label='0.75',alpha=0.8)

    #lns3 = ax[1].plot(t,HST_pred.T[0,:], label='PINN TW-')
    #lns4 = ax[1].plot(t,HST_pred.T[-1,:], label='PINN TW+')
    
    #axt = ax[1].twinx()
    #lns5 = axt.plot(t,K, label='Load')
    #lns6 = axt.plot(t,K_pred.T.max(axis=0), label='PINN Load+')
    #lns7 = axt.plot(t,K_pred.T.min(axis=0), label='PINN Load-')
    lns = lns0+lns1+lns2+lns3+lns4+lns5#+lns6+lns7
    labs = [l.get_label() for l in lns]
    ax[1].legend(lns, labs)    
    for axe in ax:
        axe.set_anchor('E')
    fig.savefig('./figures/PinHST.svg', format='svg')

    fig, ax = plt.subplots()
    ax.errorbar(t,meanHST[:,int(0.70/data_range_new_step)],stdHST[:,int(0.70/data_range_new_step)],label='PINN',alpha=0.5)
    ax.plot(t,iecHST, label='IEC',alpha=0.8)
    ax.plot(t,TWC2, label='TW1',alpha=0.8)
    axt = ax.twinx()
    axt.plot(t,(meanHST[:,int(0.70/data_range_new_step)] - TWC1), label='Error',color='black')
    #lns = lns0+lns1+lns2+lns3+lns4+lns5#+lns6+lns7
    #labs = [l.get_label() for l in lns]
    ax.legend() #lns, labs
    fig.savefig('figures/TW1.svg', format='svg')
    fig, ax = plt.subplots()
    #ax.plot(t,meanHST[:,int(0.85/data_range_new_step)],label='0.85',alpha=0.8)
    #ax.fill_between(t,meanHST[:,int(0.85/data_range_new_step)]-stdevHST[:,int(0.85/data_range_new_step)],
    #                meanHST[:,int(0.85/data_range_new_step)]+stdevHST[:,int(0.85/data_range_new_step)],label='PINN')
    ax.plot(t,meanHST[:,int(0.85/data_range_new_step)],color='b')
    ax.errorbar(t,meanHST[:,int(0.85/data_range_new_step)],stdHST[:,int(0.85/data_range_new_step)],
                label='PINN',alpha=0.5,color='b')
    ax.plot(t,iecHST, label='IEC',alpha=0.8,markersize=2)
    ax.plot(t,TWC2, label='TW2',alpha=0.8,markersize=1)
    axt = ax.twinx()
    axt.plot(t,(meanHST[:,int(0.85/data_range_new_step)] - TWC2), label='Error',color='black')
    #lns = lns0+lns1+lns2+lns3+lns4+lns5#+lns6+lns7
    #labs = [l.get_label() for l in lns]
    ax.legend() #lns, labs
    fig.savefig('figures/TW2.svg', format='svg')
    fig, ax = plt.subplots()
    ax.errorbar(t,meanHST[:,int(0.75/data_range_new_step)],
                         stdHST[:,int(0.75/data_range_new_step)], #+ meanLOSS[:,int(0.75/data_range_new_step)],
                         label='PINN',alpha=0.5)
    ax.plot(t,iecHST, label='IEC',alpha=0.8)
    ax.plot(t,TWC4, label='TW4',alpha=0.8)
    axt = ax.twinx()
    axt.plot(t,(meanHST[:,int(0.75/data_range_new_step)] - TWC4), label='Error',color='black')
    #lns = l1+l2+l3+l4#+lns5#+lns6+lns7
    #labs = [l.get_label() for l in lns]
    ax.legend() #lns, labs
    ax.set_ylabel('Temperature $\circ$C (IEC/TW/PINN)')
    axt.set_ylabel('Temperature as $\circ$C difference (Error)')
    fig.savefig('figures/TW4.svg', format='svg')

    FAA_IEC = list(map(FAA_from_HST,iecHST))
    #FAA_Tamb = list(map(FAA_from_HST,iecHSTtamb))
    #print('FAA Tamb : ', np.sum(FAA_Tamb), ' TOT : ' , np.sum(FAA_IEC))
        
    fig, ax = plt.subplots(3,1,sharex=True,figsize=(12,14),constrained_layout=True) 
    im = ax[0].imshow(meanFAA.T, interpolation='nearest', cmap='rainbow', 
                 extent=[t.min(), t.max(), x.min(), x.max()], 
                 origin='lower', aspect='auto')
    im2 = ax[2].imshow(meanFAA_ACC.T, interpolation='nearest', cmap='rainbow', 
                 extent=[t.min(), t.max(), x.min(), x.max()], 
                 origin='lower', aspect='auto')
    plt.xlim( t.min(), t.max() )
    #divider = make_axes_locatable(ax[0])
    #cax = divider.append_axes("right", size="5%", pad=0.05)
    ax[0].set_title('$FAA (t,x)$', fontsize = 10)
    ax[1].set_ylabel('time (minutes)')
    ax[2].set_xlabel('time (hours)')
    #divider = make_axes_locatable(ax[0])
    #cax = divider.append_axes("right", size="5%", pad=0.05)
    cbar = ax[0].figure.colorbar(im,ax=ax[0])
    cbar = ax[2].figure.colorbar(im2,ax=ax[2])
    lns0 = ax[1].plot(t,FAA_IEC,label='IEC TOT')
    lns1 = ax[1].plot(t,meanFAA[:,int(0.70/data_range_new_step)],label='0.70')
    lns2 = ax[1].plot(t,meanFAA[:,int(0.85/data_range_new_step)],label='0.85')
    lns3 = ax[1].plot(t,meanFAA[:,int(0.75/data_range_new_step)],label='0.75')
    
    lns4 = ax[1].plot(t,list(map(FAA_from_HST,TWC1)),label='TW1')
    lns5 = ax[1].plot(t,list(map(FAA_from_HST,TWC2)),label='TW2')
    lns6 = ax[1].plot(t,list(map(FAA_from_HST,TWC4)),label='TW4')
    
    lns = lns0+lns1+lns2+lns3+lns4+lns5+lns6#+lns7
    labs = [l.get_label() for l in lns]
    ax[1].legend(lns, labs)
    #ax[1].set_xlim(t.min(), t.max())
    fig.savefig('./figures/PinnFAA.svg', format='svg')
  
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

fg = plt.figure(1); fg.clf()
axx = [fg.add_subplot(4,1,1+i, projection='3d') for i in range(4)]
for ax,azel in zip(axx, [(115,10), (115,-10), (-115,10), (-115,-10)]):
    ax.set_title(u"Azim, elev = {}°, {}°".format(*azel))
    ax.set_zlabel('label text')
    ax.azim, ax.elev = azel
fg.canvas.draw()  # the angles of the text are calculated here

# Read drawn z-label rotations and switch them if needed
for ax in axx:
   ax.zaxis.set_rotate_label(False)
   a = ax.zaxis.label.get_rotation()
   if a<180:
       a += 180
   ax.zaxis.label.set_rotation(a)
   a = ax.zaxis.label.get_rotation() # put the actual angle in the z-label
   ax.set_zlabel(u'z-rot = {:.1f}°'.format(a))
fg.canvas.draw()

plt.show()

# nn_model = PhysicsInformedNN(X_u_train, u_train, a_train, k_train, layers, lb, ub)

# start_time = time.time()                
# nn_model.train()
# elapsed = time.time() - start_time                
# print('Training time: %.4f' % (elapsed))
# nnu_pred, nna_pred, nnk_pred = nn_model.predict(new_star)
