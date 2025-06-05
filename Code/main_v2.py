#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 5/2/25 at 12:32:37

@author: jalcibar
"""

# mlflow ui --backend-store-uri "./Code/results/mlruns"
# mlflow gc --backend-store-uri "./Code/results/mlruns"

CUDA_VISIBLE_DEVICES="-1"

import os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
#DEVICE = "cpu"
import logging
import time
import torch

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from torch.distributions import Normal, Laplace



from src.data.preprocessing import load_data_op
from src.evaluation.metrics import *
from src.evaluation.plots import *
from src.Prior.priors import *
# from Code.src.models.BPINN import BayesianNeuralNetwork
from src.models.BPINN_2 import *
import configs.config as cfg
from src.utils.file_processing import delete_all_files

HOUR = False


class Pipeline:
    def __init__(self, parameters):
        self.logger = logging.getLogger(__name__)
        self.xt = None
        self.u0 = None
        self.xt_rand = None
        self.t_rand_a = None
        self.t_rand_k = None

        self.xt_rand_bc_tamb = None
        self.xt_rand_bc_tot = None
        self.rand_bc_tamb = None
        self.rand_bc_tot = None
        self.time = None
        self.y_fem = None
        self.T_ = None
        self.A_ = None
        self.O_ = None
        self.K_ = None
        self.history = None
        self.model = None
        self.results = None
        self.training_time = None
        self.testing_time = None
        self.acc = None
        self.cal = None
        self.sharp = None
        self.score = None
        self.params = parameters

    def load_data(self, lambda_factor=0.05):
        self.logger.info("Loading data...")

        FEM_FILE = './data/raw/FEM81X5760.csv'
        self.y_fem = pd.read_csv(cfg.fem_path).to_numpy(dtype=np.float32)
        #
        # N0 = 5  # number of initial condition samples; 10
        # Nc = 5000  # number of collocation points to be evaluated the model; 100
        # Nbc = 72  # number of BC samples; 10
        # if HOUR:
        #     CSV_FILE = '/home/jalcibar/Documents/MGEP Dropbox/Jokin Alcibar Ibarzabal/PhD/PhD Documents/50 - Projects/61 - PHM_2025/Code/data/raw/input_fem1h.csv'
        # else:
        #     CSV_FILE = '/home/jalcibar/Documents/MGEP Dropbox/Jokin Alcibar Ibarzabal/PhD/PhD Documents/50 - Projects/61 - PHM_2025/Code/data/raw/input_fem.csv'
        # dfbig = pd.read_csv(CSV_FILE)
        # self.TOT = dfbig['TOT'].to_numpy(dtype=np.float32) #Top oil, x=1
        # self.AMB = dfbig['Tamb'].to_numpy(dtype=np.float32) #Ambient temperature, x=0
        # self.K = dfbig['LOAD'].to_numpy(dtype=np.float32) #Load, p.u.
        # time = np.array(list(range(len(self.TOT))), dtype=np.float32) #/ 60 #hourly
        # if HOUR:
        #     time = time # * 60
        # #return time,AMB,K,TOT
        # self.time = time
        # #self.load = K
        #
        # # ! Initial condition samples
        # x0 = torch.rand(N0, 1)
        # t0 = torch.zeros_like(x0)
        # x = x0.requires_grad_(True)
        # t = t0.requires_grad_(True)
        # self.xt = torch.cat((x, t), dim=1).requires_grad_(True)
        # #self.u0 = torch.sin(np.pi * x0) #TODO
        # self.u0 = abs(self.TOT[0] - self.AMB[0]) * x0 + min(self.TOT[0], self.AMB[0])
        #
        #
        # # ! Collocation Points
        # x_rand = torch.rand(Nc, 1)
        # t_rand = torch.randint(low=0, high=len(self.TOT), size=(Nc, 1))
        # self.t_rand_idx, indices = torch.sort( t_rand[:,0] )
        # #self.t_rand_idx = t_rand[:,0]
        # #tau_rand = torch.index_select(torch.tensor(time, dtype=torch.float32), 0, t_rand[:, 0]).unsqueeze(0).T  # lambda_factor * t_bc
        # tau_rand = torch.index_select(torch.tensor(time, dtype=torch.float32), 0, self.t_rand_idx).unsqueeze(0).T
        # #t_rand = torch.rand(Nc, 1) * len(TOT)
        # #tau_rand = lambda_factor * t_rand
        # self.xt_rand = torch.cat((x_rand, tau_rand), dim=1).requires_grad_(True)
        # self.t_rand_a = torch.index_select(torch.tensor(self.AMB), 0, self.t_rand_idx)
        # self.t_rand_k = torch.index_select(torch.tensor(self.K), 0, self.t_rand_idx)
        #
        # # ! Boundary condition samples
        # t_bc = torch.randint(low=0,high=len(self.TOT),size=(Nbc,1))
        # self.t_bc_idx, indices = torch.sort(t_bc[:, 0])
        #
        # tau_rand_bc = torch.index_select(torch.tensor(time,dtype=torch.float32),0,self.t_bc_idx).unsqueeze(0).T#lambda_factor * t_bc
        #
        # self.xt_rand_bc_tamb = torch.cat((torch.zeros_like(tau_rand_bc), tau_rand_bc), dim=1).requires_grad_(True)
        # self.xt_rand_bc_tot = torch.cat((torch.ones_like(tau_rand_bc), tau_rand_bc), dim=1).requires_grad_(True)
        # self.rand_bc_tamb = torch.index_select(torch.tensor(self.AMB,dtype=torch.float32),0, self.t_bc_idx)
        # self.rand_bc_tot = torch.index_select(torch.tensor(self.TOT, dtype=torch.float32), 0, self.t_bc_idx)
        # #self.rand_bc_tot = torch.cat((torch.ones_like(tau_rand_bc), tau_rand_bc), dim=1).requires_grad_(True)
        # #self.u_tamb = AMB
        # #self.u_tot = TOT

        T_, O_, A_, K_ = load_data_op(file_path=cfg.op_data_path)

        self.T_ = torch.tensor(T_, dtype=torch.float32) / 60
        self.A_ = torch.tensor(A_, dtype=torch.float32)
        self.O_ = torch.tensor(O_, dtype=torch.float32)
        self.K_ = torch.tensor(K_, dtype=torch.float32)

    def preprocessing(self):
        self.logger.info("preprocessing data...")

    def split_data(self):
        self.logger.info("Splitting data...")

    def model_training(self):
        self.logger.info("Training BCNN with Variational Inference")

        # ! Prior definition
        # ? Isotropic Gaussian Prior
        if self.params["prior"] == "Gaussian":
            prior_dist = Normal(0, 1)
        # ? Laplace Prior
        elif self.params["prior"] == "Laplace":
            prior_dist = Laplace(0, 1)
        # ? Horseshoe Prior
        elif self.params["prior"] == "Horseshoe":
            prior_dist = Horseshoe(scale=torch.tensor(1.0))
        # ? Mixture Gaussian Prior
        elif self.params["prior"] == "Mixture_Gaussian":
            SIGMA_1 = torch.FloatTensor([math.exp(-0)]).to(DEVICE)
            SIGMA_2 = torch.FloatTensor([math.exp(-6)]).to(DEVICE)
            prior_dist = ScaleMixtureGaussian(0.5, SIGMA_1, SIGMA_2)


        self.model = PINN_Bayesian(layer_dims_list=self.params["nn_architecture"],
                                   weight_prior=prior_dist, bias_prior=prior_dist,
                                   activation_function=self.params['activation'])

        start_time = time.time()
        self.history = self.model.fit(T_=self.T_, A_=self.A_, O_=self.O_, K_=self.K_,
                                      weight_ic=self.params["weight_ic"], weight_bcu=self.params["weight_bcu"],
                                      weight_bcd=self.params["weight_bcd"], weight_res=self.params["weight_res"],
                                      n_epochs=self.params["epochs"], lr=self.params["learning_rate"],
                                      check_path=cfg.checkpoint_path, history_path=cfg.history_path,
                                      optimizer_2=self.params["optimizer_2"], n2_epochs=self.params["n2_epochs"])

        end_time = time.time()
        self.training_time = end_time - start_time  # Training time in seconds
        self.logger.info(f"Training completed in {self.training_time:.2f} seconds.")

    def model_evaluation(self):
        self.logger.info("Evaluating model...")

        delete_all_files(cfg.results_path)
        # MAX_TIME_RANGE_IDX = 5759
        MAX_TIME_RANGE_IDX = 600
        RES_X_NUM = 80

        all_results = []
        # if HOUR:
        #     instants = list(range(0, len(self.time), 1))
        # else:
        #     instants = list(range(0, len(self.time), 60))
        # instants = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

        instants = list(range(0, int(MAX_TIME_RANGE_IDX) + 1, 60))

        x = torch.linspace(0, 1, RES_X_NUM).reshape(-1, 1)
        start_time = time.time()
        for instant in instants:
            # tau_ = self.time[instant] #self.params["lambda_factor"] * instant
            # tau = torch.tensor([[tau_]]).repeat(80, 1)
            # inputs = torch.cat((x, tau), dim=1).requires_grad_(True)
            t_ = torch.Tensor.to(self.T_[instant], dtype=torch.float32)
            # u_mean, u_std = self.model.evaluate(t_, x, mc_iterations=self.params["mc_inference"], res_x_num=RES_X_NUM)
            results = self.model.evaluate(t_, x, mc_iterations=self.params["mc_inference"], res_x_num=RES_X_NUM)
            # results = self.model.evaluate(inputs, mc_iterations=self.params["mc_inference"])
            u_true = self.y_fem[:, instant]  # analytical_solution(x, tau_, self.params["alpha"], self.params["lambda_factor"]) #TODO true value is self.y_fem
            # u_true = analytical_solution(x, tau_, self.params["alpha"], self.params["lambda_factor"]) #TODO true value is self.y_fem
            if self.params["nn_architecture"][-1] == 2:
                instant_data = {
                    'Instant': instant,
                    'X': x.squeeze().numpy(),
                    'Pred_mean': results['Pred_mean'],
                    'Total_Unc': results['Total_Unc'],
                    'Aleatoric': results['Aleatoric'],
                    'Epistemic': results['Epistemic'],
                    'Ground_truth': u_true
                }
            else:
                instant_data = {
                    'Instant': instant,
                    'X': x.squeeze().numpy(),
                    'Pred_mean': results['Pred_mean'],
                    'Total_Unc': results['Epistemic'],
                    'Ground_truth': u_true  # np.squeeze(u_true)
                }

            all_results.append(pd.DataFrame(instant_data))
            print("instant", instant)

        end_time = time.time()
        self.testing_time = end_time - start_time

        self.results = pd.concat(all_results, ignore_index=True)

        self.logger.info(f"Evaluation completed in {self.testing_time:.2f} seconds.")

    def get_metrics(self):
        self.logger.info("Getting metrics...")

        # Generate and save metrics
        self.acc, self.cal, self.sharp, self.score = get_prob_metrics(self.results)
        metrics_image(self.acc, cfg.results_path + "/accuracy_metrics.png")
        metrics_image(self.cal, cfg.results_path + "/calibration_metrics.png")
        metrics_image(self.sharp, cfg.results_path + "/sharpness_metrics.png")
        metrics_image(self.score, cfg.results_path + "/score_metrics.png")

        # Generate and save plots
        plot_training_history(self.history, cfg.img_path)
        model_cal_sharp(self.results, cfg.img_path)
        if self.params["nn_architecture"][-1] == 2:
            plot_sol_conf(self.results, cfg.img_path)
        else:
            plot_sol_conf_epistemic(self.results, cfg.img_path)


    def mlflow_save_params_metrics(self):
        self.logger.info("Saving params...")

        # Log parameters
        mlflow.log_params(self.params)

        # Log metric
        mlflow.log_metric(f"training_loss", self.history["elbo"][-1])
        mlflow.log_metric(f"test_mae", self.acc['mae'].values[0])
        mlflow.log_metric(f"test_mse", self.acc['mse'].values[0])
        mlflow.log_metric(f"test_crps", self.score['crps'].values[0])
        mlflow.log_metric(f"test_nll", self.score['nll'].values[0])

        # Log training and testing times
        mlflow.log_metric("training_time", self.training_time)
        mlflow.log_metric("testing_time", self.testing_time)

    def mlflow_save_artifacts(self):
        self.logger.info("Saving additional artifacts...")
        # Log Results
        mlflow.log_artifact(f"{cfg.results_path}")
        # Log Models
        mlflow.log_artifact(f"{cfg.model_artifacts_path}")


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)

    # set the tracking uri to log runs on a tracking server
    mlflow.set_tracking_uri(cfg.remote_server_uri)
    # Initi Mlflow client
    client = MlflowClient()

    # If the project does not exists, it creates a new one
    try:
        # Creates a new experiment
        experiment_id = client.create_experiment(cfg.registered_model_name)
    # If the project already exists, it is taken the project id
    except MlflowException:
        # Retrieves the experiment id from the already created project
        experiment_id = client.get_experiment_by_name(cfg.registered_model_name).experiment_id

    with mlflow.start_run(experiment_id=experiment_id, run_name=f"{cfg.mlflow_run_name}"):

        params = {"prior": "Horseshoe", "epochs": 1000, "batch_size": 8, "nn_architecture": [2, 32, 2],
                  "optimizer": "Adam", "activation": "tanh", "learning_rate": 0.01, "loss": "gaussian_nll",
                  "mc_inference": 10, "lambda_factor": 0.05, "alpha": 1.0, "optimizer_2": "LBFGS",
                  "n2_epochs": 5000, "weight_ic": 1.0, "weight_bcu": 1.0, "weight_bcd": 1.0, "weight_res": 0.0005
                  }
        pipeline = Pipeline(params)
        pipeline.load_data()
        pipeline.preprocessing()
        pipeline.split_data()
        pipeline.model_training()
        pipeline.model_evaluation()
        pipeline.get_metrics()
        pipeline.mlflow_save_params_metrics()
        pipeline.mlflow_save_artifacts()

