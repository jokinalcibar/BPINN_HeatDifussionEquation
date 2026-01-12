#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 5/2/25 at 12:32:37

@author: jalcibar
"""
import pandas as pd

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
import tensorflow as tf

from src.data.preprocessing import load_data_op, load_data_fact
from src.evaluation.metrics import *
from src.evaluation.plots2 import *
from src.Prior.priors import *
# from Code.src.models.BPINN import BayesianNeuralNetwork
from src.models.BPINN_2 import *
from src.models.MCD_PINN_TF import MCDPINN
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
        self.acc1 = None
        self.cal1 = None
        self.sharp1 = None
        self.score1 = None
        self.picp_ = None
        self.picp1 = None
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

        print("Initialize BPINN")
        self.model = MCDPINN(params=self.params, layer_dims_list=self.params["nn_architecture"], T_=self.T_, A_=self.A_, O_=self.O_, K_=self.K_)

        start_time = time.time()
        print("Training BPINN")
        n_dummy_samples = 1000
        X_train_dummy = tf.random.uniform((n_dummy_samples, 2))
        Y_train_dummy = tf.random.uniform((n_dummy_samples, 1))
        self.history = self.model.train_model(X_train=X_train_dummy, Y_train=Y_train_dummy, check_path=cfg.checkpoint_path, history_path=cfg.history_path)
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
        # instants = [0, 180]

        x = tf.linspace(0.0, 1.0, RES_X_NUM)
        x = tf.reshape(x, (-1, 1))

        start_time = time.time()
        for i, instant in enumerate(instants):
            print(f"Instant {i} evaluation")

            # Get the time value for this instant
            t_value = self.T_[instant]

            t_repeated = tf.fill((RES_X_NUM, 1), t_value)
            inputs = tf.concat([t_repeated, x], axis=1)
            results = self.model.evaluate_model(inputs, mc_iterations=self.params["mc_inference"])

            # Get ground truth and vanilla predictions
            u_true = self.y_fem[:, instant]
            u_vanilla = self.y_vanilla[instant, :]

            instant_data = {
                'Instant': instant,
                'X': x.numpy().squeeze(),
                'Pred_mean': results['Pred_mean'],
                'Total_Unc': results['Total_Unc'],
                'Aleatoric': results['Aleatoric'],
                'Epistemic': results['Epistemic'],
                'Vanilla': u_vanilla,
                'Ground_truth': u_true
            }

            all_results.append(pd.DataFrame(instant_data))

        end_time = time.time()
        self.testing_time = end_time - start_time
        self.results = pd.concat(all_results, ignore_index=True)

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
            self.acc, self.cal, self.sharp, self.score, self.picp = get_prob_metrics_instant(self.results)
            self.acc1, self.cal1, self.sharp1, self.score1, self.picp1 = prob_metric(self.results)
            # metrics_image(self.acc, cfg.results_path + "/accuracy_metrics.png")
            # metrics_image(self.cal, cfg.results_path + "/calibration_metrics.png")
            # metrics_image(self.sharp, cfg.results_path + "/sharpness_metrics.png")
            # metrics_image(self.score, cfg.results_path + "/score_metrics.png")
        run_id = "ni" + str(self.params["n0_points"]) + "_nr" + str(self.params["n_respoints"]) + "_ne" + str(self.params["nn_architecture"][2]) + "_no" + str(
            self.params["sigmaF"])
        self.results.to_csv(cfg.results_path + "/result.csv", index=False)
        # Generate and save plots
        plot_training_history_MCD_TF(self.history, cfg.img_path)
        model_cal_sharp(self.results, cfg.img_path)
        # plot_sol_conf(self.results, cfg.img_path)
        self.diff_max, self.diff_mean, self.picp_ = plot_sol_conf_total(self.results, self.K_, cfg.img_path)

        end_time = time.time()
        self.metric_time = end_time - start_time
        self.logger.info(f"Metrics completed in {self.metric_time:.2f} seconds.")

    def mlflow_save_params_metrics(self):
        self.logger.info("Saving params...")

        # Log parameters
        mlflow.log_params(self.params)

        # Log metric
        mlflow.log_metric(f"training_loss", self.history["loss"][-1])
        if UNCERTAINTY_METRICS:
            mlflow.log_metric(f"test_mae", self.acc1['mae'])
            mlflow.log_metric(f"test_mse", self.acc1['mse'])
            mlflow.log_metric(f"test_crps", self.score1['crps'])
            mlflow.log_metric(f"test_nll", self.score1['nll'])
        mlflow.log_metric(f'picp', self.picp1['picp'])
        mlflow.log_metric(f"max_diff", self.diff_max)
        mlflow.log_metric(f"mean_diff", self.diff_mean)

        # Log training and testing times
        mlflow.log_metric("training_time", self.training_time)
        mlflow.log_metric("testing_time", self.testing_time)
        mlflow.log_metric("metric_time", self.metric_time)

        # ? Log the df as a table
        mlflow.log_table(data=self.acc, artifact_file="accuracy_results.json")
        mlflow.log_table(data=self.sharp, artifact_file="sharpness_results.json")
        mlflow.log_table(data=self.score, artifact_file="score_results.json")
        mlflow.log_table(data=self.cal, artifact_file="calibration_results.json")
        mlflow.log_table(data=self.picp, artifact_file="coverage_results.json")
        mlflow.log_table(data=self.acc1, artifact_file="accuracy_results_1.json")
        mlflow.log_table(data=self.sharp1, artifact_file="sharpness_results_1.json")
        mlflow.log_table(data=self.score1, artifact_file="score_results_1.json")
        mlflow.log_table(data=self.cal1, artifact_file="calibration_results_1.json")
        mlflow.log_table(data=self.picp1, artifact_file="coverage_results_1.json")

    def mlflow_save_artifacts(self):
        self.logger.info("Saving additional artifacts...")
        # Log Results1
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
        params = {"prior": "Laplace", "epochs": 15000, "batch_size": 16, "nn_architecture": [2, 50, 50, 2],
                  "optimizer": "Adam", "activation": "tanh", "learning_rate": 0.01, "loss": "gaussian_nll",
                  "mc_inference": 50, "runs": 5, "seed": 1236, "optimizer_2": None, "pepochs": 10000,
                  "n_respoints": 10000, "n0_points": 200, "nbc_points": 5760, "weight_ic": 1.0, "weight_bcu": 1.0, "weight_bcd": 1.0,
                  "weight_res": 0.0001, "sigmaI": 0.1, "sigmaF": 0.1, "sigmaB": 1.0, "dropout_rate": 0.05,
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

