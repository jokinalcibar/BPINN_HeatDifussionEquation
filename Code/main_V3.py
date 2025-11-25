#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 5/2/25 at 12:32:37

@author: jalcibar
"""

# mlflow ui --backend-store-uri "./Code/results/mlruns"
# mlflow gc --backend-store-uri "./Code/results/mlruns"

CUDA_VISIBLE_DEVICES = "-1"

import os

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
# DEVICE = "cpu"
import logging
import time

import argparse
from src.utils.automatic_execution import *

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from torch.distributions import Laplace

from src.data.preprocessing import load_data_op, load_data_fact
from src.evaluation.metrics import *
from src.evaluation.plots2 import *
from src.Prior.priors import *
# from Code.src.models.BPINN import BayesianNeuralNetwork
from src.models.BPINN_2 import *
from src.models.BNN import *
import configs.config as cfg
from src.utils.file_processing import delete_all_files

UNCERTAINTY_METRICS = True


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
        self.fT_ = None
        self.fA_ = None
        self.fO_ = None
        self.fK_ = None
        self.T_ = None
        self.A_ = None
        self.O_ = None
        self.K_ = None
        self.diff_max = None
        self.diff_mean = None
        self.history = None
        self.model = None
        self.priormodel = None
        self.results = None
        self.training_time = None
        self.testing_time = None
        self.metric_time = None
        self.results_p = None
        self.acc = None
        self.cal = None
        self.sharp = None
        self.score = None
        self.picp = None
        self.params = parameters
        if self.params["seed"] is not None:
            torch.manual_seed(self.params["seed"])

    def load_data(self, lambda_factor=0.05):
        self.logger.info("Loading data...")

        self.y_fem = pd.read_csv(cfg.fem_path, header=None).to_numpy(dtype=np.float32)
        df = pd.read_csv(cfg.vanilla_path)  # .to_numpy(dtype=np.float32)
        df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
        self.y_vanilla = df.to_numpy(dtype=np.float32)
        # print("y_vanilla", self.y_vanilla.shape)

        fT_, fO_, fA_, fK_ = load_data_fact(file_path=cfg.factory_path)

        self.fT_ = torch.tensor(fT_, dtype=torch.float32) / 60  # /6 already done in load_data_fact
        self.fA_ = torch.tensor(fA_, dtype=torch.float32)
        self.fO_ = torch.tensor(fO_, dtype=torch.float32)
        self.fK_ = torch.tensor(fK_, dtype=torch.float32)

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
        # ? Factory-based Prior
        elif self.params["prior"] == "Factory":
            pprior_dist = Normal(0, 1)
            self.priormodel = NN_Bayesian(layer_dims_list=self.params["nn_architecture"],
                                          weight_prior=pprior_dist, bias_prior=pprior_dist,
                                          activation_function=self.params['activation'])
            self.priormodel.fit(T_=self.fT_, A_=self.fA_, O_=self.fO_, K_=self.fK_,
                                weight_ic=self.params["weight_ic"], weight_bcu=self.params["weight_bcu"],
                                weight_bcd=self.params["weight_bcd"],
                                n_epochs=self.params["epochs"], lr=self.params["learning_rate"],
                                check_path=cfg.checkpoint_path, history_path=cfg.history_path,
                                # optimizer_2=self.params["optimizer_2"], n_respoints=self.params["n_respoints"],
                                n0_points=self.params["n0_points"],
                                sigmaI=self.params["sigmaI"], sigmaF=self.params["sigmaF"], sigmaB=self.params["sigmaB"]
                                )
            prior_dist = Laplace(0, 1)

        self.model = PINN_Bayesian(layer_dims_list=self.params["nn_architecture"],
                                   weight_prior=prior_dist, bias_prior=prior_dist,
                                   activation_function=self.params['activation'])

        start_time = time.time()
        self.history = self.model.fit(T_=self.T_, A_=self.A_, O_=self.O_, K_=self.K_,
                                      weight_ic=self.params["weight_ic"], weight_bcu=self.params["weight_bcu"],
                                      weight_bcd=self.params["weight_bcd"], weight_res=self.params["weight_res"],
                                      n_epochs=self.params["epochs"], lr=self.params["learning_rate"],
                                      check_path=cfg.checkpoint_path, history_path=cfg.history_path,
                                      optimizer_2=self.params["optimizer_2"], n_respoints=self.params["n_respoints"],
                                      n0_points=self.params["n0_points"], nbc_points=self.params["nbc_points"],
                                      sigmaI=self.params["sigmaI"], sigmaF=self.params["sigmaF"], sigmaB=self.params["sigmaB"]
                                      )
        end_time = time.time()
        self.training_time = end_time - start_time  # Training time in seconds
        self.logger.info(f"Training completed in {self.training_time:.2f} seconds.")

    def model_evaluation(self):
        self.logger.info("Evaluating model...")

        delete_all_files(cfg.results_path)
        RES_X_NUM = 81

        all_results = []
        partial_results = []

        instants = list(range(0, len(self.T_), 1))
        # instants = list(range(0, len(self.T_), 4))

        x = torch.linspace(0, 1, RES_X_NUM).reshape(-1, 1)
        start_time = time.time()
        for i, instant in enumerate(instants):
            print(f"Instant {i} evaluation")
            # K_now = self.K_[instant]
            # tau_ = self.time[instant] #self.params["lambda_factor"] * instant
            # tau = torch.tensor([[tau_]]).repeat(80, 1)
            # inputs = torch.cat((x, tau), dim=1).requires_grad_(True)
            t_ = torch.Tensor.to(self.T_[instant], dtype=torch.float32)
            # u_mean, u_std = self.model.evaluate(t_, x, mc_iterations=self.params["mc_inference"], res_x_num=RES_X_NUM)
            results = self.model.evaluate(t_, x, mc_iterations=self.params["mc_inference"], res_x_num=RES_X_NUM)
            # results = self.model.evaluate(inputs, mc_iterations=self.params["mc_inference"])
            u_true = self.y_fem[:, instant]
            u_vanilla = self.y_vanilla[instant, :]
            if self.params["nn_architecture"][-1] == 2:
                instant_data = {
                    'Instant': instant,
                    'X': x.squeeze().numpy(),
                    'Pred_mean': results['Pred_mean'],
                    'Total_Unc': results['Total_Unc'],
                    'Aleatoric': results['Aleatoric'],
                    'Epistemic': results['Epistemic'],
                    'Vanilla': u_vanilla,
                    'Ground_truth': u_true
                }
            else:
                instant_data = {
                    'Instant': instant,
                    #    'Load' : K_now,
                    'X': x.squeeze().numpy(),
                    'Pred_mean': results['Pred_mean'],
                    'Total_Unc': results['Epistemic'],
                    'Vanilla': u_vanilla,
                    'Ground_truth': u_true  # np.squeeze(u_true)
                }

            all_results.append(pd.DataFrame(instant_data))

        end_time = time.time()
        self.testing_time = end_time - start_time
        self.results = pd.concat(all_results, ignore_index=True)
        # pd.DataFrame(results).to_csv(cfg.results_path + '/all_results.csv')

        if UNCERTAINTY_METRICS:
            self.results_p = self.results[self.results["X"].isin([0.0, 0.25, 0.5, 0.75, 1.0])]
            self.results_p = self.results_p[self.results_p["Instant"] % 5 == 0]

        self.logger.info(f"Evaluation completed in {self.testing_time:.2f} seconds.")

    def get_metrics(self):
        self.logger.info("Getting metrics...")
        start_time = time.time()
        if UNCERTAINTY_METRICS:
            # Generate and save metrics
            # self.acc, self.cal, self.sharp, self.score = get_prob_metrics(self.results)
            self.acc, self.cal, self.sharp, self.score = get_prob_metrics(self.results_p)
            metrics_image(self.acc, cfg.results_path + "/accuracy_metrics.png")
            metrics_image(self.cal, cfg.results_path + "/calibration_metrics.png")
            metrics_image(self.sharp, cfg.results_path + "/sharpness_metrics.png")
            metrics_image(self.score, cfg.results_path + "/score_metrics.png")
        run_id = "ni" + str(self.params["n0_points"]) + "_nr" + str(self.params["n_respoints"]) + "_ne" + str(self.params["nn_architecture"][2]) + "_no" + str(
            self.params["sigmaF"])
        self.results.to_csv(cfg.results_path + "/result.csv", index=False)
        # Generate and save plots
        plot_training_history(self.history, cfg.img_path)
        model_cal_sharp(self.results, cfg.img_path)
        if self.params["nn_architecture"][-1] == 2:
            plot_sol_conf(self.results, cfg.img_path)
        else:
            self.diff_max, self.diff_mean, self.picp = plot_sol_conf_epistemic(self.results, self.K_, cfg.img_path)

        end_time = time.time()
        self.metric_time = end_time - start_time
        self.logger.info(f"Metrics completed in {self.metric_time:.2f} seconds.")

    def mlflow_save_params_metrics(self):
        self.logger.info("Saving params...")

        # Log parameters
        mlflow.log_params(self.params)

        # Log metric
        mlflow.log_metric(f"training_loss", self.history["elbo"][-1])
        if UNCERTAINTY_METRICS:
            mlflow.log_metric(f"test_mae", self.acc['mae'].values[0])
            mlflow.log_metric(f"test_mse", self.acc['mse'].values[0])
            mlflow.log_metric(f"test_crps", self.score['crps'].values[0])
            mlflow.log_metric(f"test_nll", self.score['nll'].values[0])
        mlflow.log_metric(f'picp', self.picp)
        mlflow.log_metric(f"max_diff", self.diff_max)
        mlflow.log_metric(f"mean_diff", self.diff_mean)

        # Log training and testing times
        mlflow.log_metric("training_time", self.training_time)
        mlflow.log_metric("testing_time", self.testing_time)
        mlflow.log_metric("metric_time", self.metric_time)

    def mlflow_save_artifacts(self):
        self.logger.info("Saving additional artifacts...")
        # Log Results
        mlflow.log_artifact(f"{cfg.results_path}")
        # Log Models
        mlflow.log_artifact(f"{cfg.model_artifacts_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', help='Path to config file (JSON/YAML)')
    parser.add_argument('--params', help='JSON string of parameters')
    args = parser.parse_args()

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
        params = {"prior": "Laplace", "epochs": 15000, "batch_size": 16, "nn_architecture": [2, 50, 50, 1],
                  "optimizer": "Adam", "activation": "tanh", "learning_rate": 0.01, "loss": "gaussian_nll",
                  "mc_inference": 50,
                  "runs": 5, "seed": 1236,
                  "optimizer_2": None, "pepochs": 10000,
                  "n_respoints": 10000, "n0_points": 200, "nbc_points": 5760,
                  "weight_ic": 1.0, "weight_bcu": 1.0, "weight_bcd": 1.0,
                  "weight_res": 0.0001,
                  "sigmaI": 0.1, "sigmaF": 0.1, "sigmaB": 1.0
                  }
        params_t = None
        # TEST FILE
        # args.config = 'configs/config_gaussian_100_5000.yaml'
        # "configs/config_mixture_gaussian_50_neuron.yaml"
        # args.params = '{"seed" : 1244}'  #"prior" : "Factory"}'
        if args.config:
            params_t = load_params_from_file(args.config)
            for k, v in params_t.items():
                params[k] = v
        if args.params:
            print(args.params)
            params_t = json.loads(args.params)
            for k, v in params_t.items():
                params[k] = v
        if params_t is not None:
            print(params)

        # else:
        #    params = {"prior": "Laplace", "epochs": 15000, "batch_size": 16, "nn_architecture": [2, 50, 50, 1],
        #              "optimizer": "Adam", "activation": "tanh", "learning_rate": 0.01, "loss": "gaussian_nll",
        #              "mc_inference": 5000, "lambda_factor": 0.05, "seed": 1234, "optimizer_2": None,
        #              "n_respoints": 10000, "n0_points": 200, "weight_ic": 1.0, "weight_bcu": 1.0, "weight_bcd": 1.0, "weight_res": 0.0001,
        #              "sigmaI": 0.1, "sigmaF":0.1, "sigmaB": 1.0
        #              }

        # PIPE = None
        if False:  # params["runs"] > 1:
            PIPE = []
            for counter in range(params["runs"]):
                run_params = params.copy()
                run_params["seed"] += 1
                pipeline = Pipeline(params)
                pipeline.load_data()
                pipeline.preprocessing()
                pipeline.split_data()
                pipeline.model_training()
                pipeline.model_evaluation()
                pipeline.get_metrics()
                pipeline.mlflow_save_params_metrics()
                pipeline.mlflow_save_artifacts()
            PIPE.append(pipeline)
        else:
            pipeline = Pipeline(params)
            pipeline.load_data()
            pipeline.preprocessing()
            pipeline.split_data()
            pipeline.model_training()
            pipeline.model_evaluation()
            pipeline.get_metrics()
            pipeline.mlflow_save_params_metrics()
            pipeline.mlflow_save_artifacts()
