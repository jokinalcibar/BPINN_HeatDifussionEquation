#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 5/2/25 at 12:32:37

@author: jalcibar
"""

# mlflow ui --backend-store-uri "./Code/results/mlruns"
# mlflow gc --backend-store-uri "./Code/results/mlruns"

import logging
import time

import mlflow
import torch
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from torch.distributions import Normal, Laplace

import configs.config as cfg
from src.utils.file_processing import delete_all_files
from src.evaluation.metrics import *
from src.evaluation.plots import *
from src.models.BPINN import BayesianNeuralNetwork
from src.models.analytical_solution import analytical_solution


class Pipeline:
    def __init__(self, parameters):
        self.logger = logging.getLogger(__name__)
        self.xt = None
        self.u0 = None
        self.xt_rand = None
        self.xt_rand_bc_tamb = None
        self.xt_rand_bc_tot = None
        self.u_tamb = None
        self.u_tot = None
        self.time = None
        self.load = None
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

        FEM_FILE = '/home/iramirezg/phd/code/BPINN_HeatDifussionEquation/Code/data/raw/FEM81X5760.csv'
        self.y_fem = pd.read_csv(FEM_FILE).to_numpy()

        N0 = 1000  # number of initial condition samples; 10
        Nc = 10000  # number of collocation points to be evaluated the model; 100
        Nbc = 1000  # number of BC samples; 10

        CSV_FILE = '/home/iramirezg/phd/code/BPINN_HeatDifussionEquation/Code/data/raw/input_fem.csv'
        dfbig = pd.read_csv(CSV_FILE)
        TOT = dfbig['TOT'].to_numpy(dtype=np.float32) #Top oil, x=1
        AMB = dfbig['Tamb'].to_numpy() #Ambient temperature, x=0
        K = dfbig['LOAD'].to_numpy() #Load, p.u.
        time = np.array(list(range(len(TOT))),dtype=np.float32) / 60 #hourly
        #return time,AMB,K,TOT
        self.time = time
        self.load = K
        # ! Initial condition samples
        x0 = torch.rand(N0, 1)
        t0 = torch.zeros_like(x0)
        x = x0.requires_grad_(True)
        t = t0.requires_grad_(True)
        self.xt = torch.cat((x, t), dim=1).requires_grad_(True)
        #self.u0 = torch.sin(np.pi * x0) #TODO
        self.u0 = abs(TOT[0] - AMB[0]) * x0 + min(TOT[0], AMB[0])

        # ! Collocation Points
        x_rand = torch.rand(Nc, 1)
        t_rand = torch.rand(Nc, 1)
        tau_rand = lambda_factor * t_rand
        self.xt_rand = torch.cat((x_rand, tau_rand), dim=1).requires_grad_(True)

        # ! Boundary condition samples
        t_bc = torch.rand(Nbc, 1)
        tau_rand_bc = lambda_factor * t_bc
        self.xt_rand_bc_tamb = torch.cat((torch.zeros_like(tau_rand_bc), tau_rand_bc), dim=1).requires_grad_(True)
        self.xt_rand_bc_tot = torch.cat((torch.ones_like(tau_rand_bc), tau_rand_bc), dim=1).requires_grad_(True)
        self.u_tamb = AMB
        self.u_tot = TOT

    def preprocessing(self):
        self.logger.info("preprocessing data...")

    def split_data(self):
        self.logger.info("Splitting data...")

    def model_training(self):
        self.logger.info("Training BCNN with Variational Inference")

        # Prior definition
        Lpl_prior = Laplace(0, 1)
        Gauss_prior = Normal(0, 1)

        self.model = BayesianNeuralNetwork(input_dim=2, hidden_dims=[20, 20], output_dim=2, prior_dist=Gauss_prior)

        start_time = time.time()
        self.history = self.model.fit(xt=self.xt, u0=self.u0, xt_rand=self.xt_rand, xt_rand_bc_tamb=self.xt_rand_bc_tamb,u_tamb=self.u_tamb,
                                      xt_rand_bc_tot=self.xt_rand_bc_tot,u_tot=self.u_tot,load=self.load, n_epochs=self.params["epochs"], lr=self.params["learning_rate"],
                                      lambda_factor=self.params["lambda_factor"], alpha=self.params["alpha"],
                                      check_path=cfg.checkpoint_path, history_path=cfg.history_path)

        end_time = time.time()
        self.training_time = end_time - start_time  # Training time in seconds
        self.logger.info(f"Training completed in {self.training_time:.2f} seconds.")

    def model_evaluation(self):
        self.logger.info("Evaluating model...")

        delete_all_files(cfg.results_path)

        all_results = []
        instants = list(range(0,len(self.time),60))
        #instants = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

        x = torch.linspace(0, 1, 80).reshape(-1, 1)
        start_time = time.time()
        for instant in instants:
            tau_ = self.time[instant] #self.params["lambda_factor"] * instant
            tau = torch.tensor([[tau_]]).repeat(80, 1)
            inputs = torch.cat((x, tau), dim=1).requires_grad_(True)
            results = self.model.evaluate(inputs, mc_iterations=self.params["mc_inference"])
            u_true = self.y_fem[:,instant] # analytical_solution(x, tau_, self.params["alpha"], self.params["lambda_factor"]) #TODO true value is self.y_fem
            #u_true = analytical_solution(x, tau_, self.params["alpha"], self.params["lambda_factor"]) #TODO true value is self.y_fem
            instant_data = {
                'Instant': instant,
                'X': x.squeeze().numpy(),
                'Pred_mean': results['Pred_mean'],
                'Total_Unc': results['Total_Unc'],
                'Aleatoric': results['Aleatoric'],
                'Epistemic': results['Epistemic'],
                'Ground_truth': u_true #np.squeeze(u_true)
            }
            all_results.append(pd.DataFrame(instant_data))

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
        plot_sol_conf(self.results, cfg.img_path)
        model_cal_sharp(self.results, cfg.img_path)

    def mlflow_save_params_metrics(self):
        self.logger.info("Saving params...")

        # Log parameters
        mlflow.log_params(self.params)

        # Log metric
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

        params = {"prior": "physics", "epochs": 1000, "batch_size": 8, "optimizer": "Adam",
                  "activation": "relu", "learning_rate": 0.01, "loss": "gaussian_nll",
                  "mc_inference": 10, "lambda_factor": 0.05, "alpha": 1.0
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
