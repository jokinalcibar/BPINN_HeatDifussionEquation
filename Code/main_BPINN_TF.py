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
from src.models.BPINN_TF import BayesPINN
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
        self.acc1 = None
        self.cal1 = None
        self.sharp1 = None
        self.score1 = None
        self.picp_ = None
        self.picp = None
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


        print("Initialize BPINN")
        self.model = BayesPINN(params=self.params, layer_dims_list=self.params["nn_architecture"], T_=self.T_, A_=self.A_, O_=self.O_, K_=self.K_)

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
        # instants = [0, 180, 360, 1089, 1500, 2900]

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
        plot_training_history_TF(self.history, cfg.img_path)
        model_cal_sharp(self.results, cfg.img_path)
        self.diff_max, self.diff_mean, self.picp_ = plot_sol_conf_total(self.results, self.K_, cfg.img_path)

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
        params = {"prior": "Laplace", "epochs": 15000, "batch_size": 16, "nn_architecture": [2, 50, 50, 2],
                  "optimizer": "Adam", "activation": "tanh", "learning_rate": 0.01, "loss": "gaussian_nll",
                  "mc_inference": 50, "runs": 5, "seed": 1236, "optimizer_2": None, "pepochs": 10000,
                  "n_respoints": 10000, "n0_points": 200, "nbc_points": 5760, "weight_ic": 1.0, "weight_bcu": 1.0, "weight_bcd": 1.0,
                  "weight_res": 0.0001, "sigmaI": 0.1, "sigmaF": 0.1, "sigmaB": 1.0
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


#
# # %% Get BPINN results
# df_BPINN_1 = pd.read_csv("/home/jalcibar/Documents/MGEP Dropbox/Jokin Alcibar Ibarzabal/PhD/PhD Documents/50 - Projects/61 - PHM_2025/Code/BPINN_homos_results_1.csv")
# df_BPINN_2 = pd.read_csv("/home/jalcibar/Documents/MGEP Dropbox/Jokin Alcibar Ibarzabal/PhD/PhD Documents/50 - Projects/61 - PHM_2025/Code/BPINN_homos_results_2.csv")
#
#
# def acc_metric(results_df):
#     metrics = uct.metrics.get_all_accuracy_metrics(results_df["Vanilla"].values[::], results_df["Ground_truth"].values[::])
#     metrics["mse"] = ((results_df['Ground_truth'] - results_df['Vanilla']) ** 2).mean()
#     return pd.DataFrame([metrics])
#
#
# def prob_metric(results_df, confidence_level=0.95):
#     metrics = uct.metrics.get_all_metrics(results_df["Pred_mean"].values[::],
#                                           results_df["Total_Unc"].values[::],
#                                           results_df["Ground_truth"].values[::])
#     metrics["accuracy"]["mse"] = ((results_df['Ground_truth'] - results_df['Pred_mean']) ** 2).mean()
#
#     # Calculate PICP
#     pred_mean = results_df["Pred_mean"].values
#     total_unc = results_df["Total_Unc"].values
#     ground_truth = results_df["Ground_truth"].values
#     # Z-score for normal distribution (1.96 for 95% confidence)
#     z_score = 1.96 if confidence_level == 0.95 else np.abs(np.percentile(np.random.randn(1000000),
#                                                                          (1 + confidence_level) * 50))
#     # Calculate prediction interval
#     lower = pred_mean - z_score * total_unc
#     upper = pred_mean + z_score * total_unc
#     # Calculate PICP metrics
#     coverage = np.logical_and(ground_truth >= lower, ground_truth <= upper)
#     picp_value = np.mean(coverage) * 100
#     # Calculate MPIW (Mean Prediction Interval Width)
#     mpiw_value = np.mean(upper - lower)
#     df_picp = {
#         "picp": picp_value,
#         "mpiw": mpiw_value,
#         "confidence_level": confidence_level * 100,
#         "coverage_count": int(np.sum(coverage)),
#         "total_points": len(coverage)
#     }
#
#     df_acc = metrics["accuracy"]
#     df_cal = metrics["avg_calibration"]
#     df_sharp = metrics["sharpness"]
#     df_score = metrics["scoring_rule"]
#
#     return df_acc, df_cal, df_sharp, df_score, df_picp
#
#
# def compute_metrics_summary(acc_list, cal_list, sharp_list, score_list, picp_list):
#
#     def compute_stats_for_category(metrics_list, category_name):
#         """Helper function to compute stats for a category of metrics"""
#         # Collect all metric names
#         metric_names = list(metrics_list[0].keys())
#
#         # Initialize dictionaries for means and stds
#         means = {}
#         stds = {}
#
#         # For each metric, collect values across all runs
#         for metric in metric_names:
#             values = [run[metric] for run in metrics_list]
#             means[f"{metric}_mean"] = np.mean(values)
#             stds[f"{metric}_std"] = np.std(values, ddof=1)  # sample std
#
#         return {f"{category_name}_mean": means, f"{category_name}_std": stds}
#
#     # Compute statistics for each category
#     acc_stats = compute_stats_for_category(acc_list, "acc")
#     cal_stats = compute_stats_for_category(cal_list, "cal")
#     picp_stats = compute_stats_for_category(picp_list, "picp")
#
#     # Handle sharpness (single metric dictionaries)
#     sharp_values = [s['sharp'] for s in sharp_list]
#     sharp_stats = {
#         "sharp_mean": {"sharp_mean": np.mean(sharp_values)},
#         "sharp_std": {"sharp_std": np.std(sharp_values, ddof=1)}
#     }
#
#     # Compute statistics for scores
#     score_stats = compute_stats_for_category(score_list, "score")
#
#     # Combine all results
#     results = {
#         **acc_stats,
#         **cal_stats,
#         **picp_stats,
#         **sharp_stats,
#         **score_stats
#     }
#
#     return results
#
#
# def create_summary_table(acc_list, cal_list, sharp_list, score_list, picp_list):
#     stats = compute_metrics_summary(acc_list, cal_list, sharp_list, score_list, picp_list)
#
#     summary = {}
#
#     # Process accuracy metrics
#     for metric in acc_list[0].keys():
#         mean_val = stats["acc_mean"][f"{metric}_mean"]
#         std_val = stats["acc_std"][f"{metric}_std"]
#         summary[f"acc_{metric}"] = f"{mean_val:.4f} ± {std_val:.4f}"
#
#     # Process calibration metrics
#     for metric in cal_list[0].keys():
#         mean_val = stats["cal_mean"][f"{metric}_mean"]
#         std_val = stats["cal_std"][f"{metric}_std"]
#         summary[f"cal_{metric}"] = f"{mean_val:.4f} ± {std_val:.4f}"
#
#     # Process PICP metrics
#     for metric in picp_list[0].keys():
#         # Skip non-numeric metrics if present
#         if metric in ['confidence_level']:
#             # For confidence level, just show the value (should be same across runs)
#             summary[f"picp_{metric}"] = f"{picp_list[0][metric]:.1f}%"
#         else:
#             mean_val = stats["picp_mean"][f"{metric}_mean"]
#             std_val = stats["picp_std"][f"{metric}_std"]
#             if metric == 'picp':  # PICP is a percentage
#                 summary[f"picp_{metric}"] = f"{mean_val:.1f}% ± {std_val:.1f}%"
#             else:
#                 summary[f"picp_{metric}"] = f"{mean_val:.4f} ± {std_val:.4f}"
#
#     # Process sharpness
#     sharp_mean = stats["sharp_mean"]["sharp_mean"]
#     sharp_std = stats["sharp_std"]["sharp_std"]
#     summary["sharp"] = f"{sharp_mean:.4f} ± {sharp_std:.4f}"
#
#     # Process score metrics
#     for metric in score_list[0].keys():
#         mean_val = stats["score_mean"][f"{metric}_mean"]
#         std_val = stats["score_std"][f"{metric}_std"]
#         summary[f"score_{metric}"] = f"{mean_val:.4f} ± {std_val:.4f}"
#
#     return summary
#
#
# def compute_Vanilla_metric_summary(acc_list):
#
#     def compute_stats_for_category(metrics_list, category_name):
#         """Helper function to compute stats for a category of metrics"""
#         # Collect all metric names
#         metric_names = list(metrics_list[0].keys())
#
#         # Initialize dictionaries for means and stds
#         means = {}
#         stds = {}
#
#         # For each metric, collect values across all runs
#         for metric in metric_names:
#             values = [run[metric] for run in metrics_list]
#             means[f"{metric}_mean"] = np.mean(values)
#             stds[f"{metric}_std"] = np.std(values, ddof=1)  # sample std
#
#         return {f"{category_name}_mean": means, f"{category_name}_std": stds}
#
#     # Compute statistics for each category
#     acc_stats = compute_stats_for_category(acc_list, "acc")
#
#
#     # Combine all results
#     results = {
#         **acc_stats,
#     }
#
#     return results
#
#
# def create_Vanilla_summary_table(acc_list):
#     stats = compute_Vanilla_metric_summary(acc_list)
#
#     summary = {}
#
#     # Process accuracy metrics
#     for metric in acc_list[0].keys():
#         mean_val = stats["acc_mean"][f"{metric}_mean"]
#         std_val = stats["acc_std"][f"{metric}_std"]
#         summary[f"acc_{metric}"] = f"{mean_val:.4f} ± {std_val:.4f}"
#     return summary
#
#
#
#
#
# acc_1, cal_1, sharp_1, score_1, picp_1 = prob_metric(df_BPINN_1)
# acc_2, cal_2, sharp_2, score_2, picp_2 = prob_metric(df_BPINN_2)
#
# acc_metric_1 = acc_metric(df_BPINN_1)
# acc_metric_2 = acc_metric(df_BPINN_2)
#
# # Create lists from your data
# acc_list = [acc_1, acc_2]
# cal_list = [cal_1, cal_2]
# sharp_list = [sharp_1, sharp_2]
# score_list = [score_1, score_2]
# picp_list = [picp_1, picp_2]
# # Create lists from your data
# acc_metric_list = [acc_metric_1, acc_metric_2]
#
#
# formatted_summary = create_summary_table(acc_list, cal_list, sharp_list, score_list, picp_list)
# print("\n\nFormatted Summary Table:")
# for metric, value in formatted_summary.items():
#     print(f"{metric}: {value}")
#
# formatted_summary = create_Vanilla_summary_table(acc_list)
# print("\n\nFormatted Summary Table:")
# for metric, value in formatted_summary.items():
#     print(f"{metric}: {value}")
#
#
#
#
# # %% Get BPINN instants results
#
# df_BPINN_1 = pd.read_csv("/home/jalcibar/Documents/MGEP Dropbox/Jokin Alcibar Ibarzabal/PhD/PhD Documents/50 - Projects/61 - PHM_2025/Code/BPINN_heteros_results_1.csv")
# df_BPINN_2 = pd.read_csv("/home/jalcibar/Documents/MGEP Dropbox/Jokin Alcibar Ibarzabal/PhD/PhD Documents/50 - Projects/61 - PHM_2025/Code/BPINN_heteros_results_2.csv")
#
#
#
# def get_prob_metrics_instant(results_df, confidence_level=0.95):
#
#     accuracy_list = []
#     calibration_list = []
#     sharpness_list = []
#     scoring_list = []
#     picp_list = []
#
#     # instants = results_df['Instant'].unique()
#     instants = [0, 60, 180, 360, 1080, 1500, 3000]
#     # instants = [60]
#
#     # Z-score for normal distribution (1.96 for 95% confidence)
#     z_score = 1.96 if confidence_level == 0.95 else np.abs(np.percentile(
#         np.random.randn(1000000), (1 + confidence_level) * 50))
#
#     for instant in instants:
#         df = results_df[results_df['Instant'] == instant]
#         df.reset_index(inplace=True, drop=True)
#         print(f"****** Instant {instant} ******")
#         # Get original metrics
#         metrics = uct.metrics.get_all_metrics(df["Pred_mean"].values[::],
#                                               df["Total_Unc"].values[::],
#                                               df["Ground_truth"].values[::])
#
#         metrics["accuracy"]["mse"] = ((df['Ground_truth'] - df['Pred_mean']) ** 2).mean()
#
#         # Add Instant column to each metric dictionary
#         metrics["accuracy"]["Instant"] = instant
#         metrics["avg_calibration"]["Instant"] = instant
#         metrics["sharpness"]["Instant"] = instant
#         metrics["scoring_rule"]["Instant"] = instant
#
#         # Calculate PICP for this instant
#         pred_mean = df["Pred_mean"].values
#         total_unc = df["Total_Unc"].values
#         ground_truth = df["Ground_truth"].values
#
#         # Calculate prediction interval
#         lower = pred_mean - z_score * total_unc
#         upper = pred_mean + z_score * total_unc
#
#         # Calculate PICP metrics
#         coverage = np.logical_and(ground_truth >= lower, ground_truth <= upper)
#         picp_value = np.mean(coverage) * 100
#         mpiw_value = np.mean(upper - lower)
#
#         # Create PICP dictionary
#         picp_dict = {
#             "picp": picp_value,
#             "mpiw": mpiw_value,
#             "confidence_level": confidence_level * 100,
#             "coverage_count": int(np.sum(coverage)),
#             "total_points": len(coverage),
#             "Instant": instant
#         }
#
#         accuracy_list.append(metrics["accuracy"])
#         calibration_list.append(metrics["avg_calibration"])
#         sharpness_list.append(metrics["sharpness"])
#         scoring_list.append(metrics["scoring_rule"])
#         picp_list.append(picp_dict)
#
#     # Convert lists to DataFrames
#     df_acc = pd.DataFrame(accuracy_list)
#     df_cal = pd.DataFrame(calibration_list)
#     df_sharp = pd.DataFrame(sharpness_list)
#     df_score = pd.DataFrame(scoring_list)
#     df_picp = pd.DataFrame(picp_list)
#
#     return df_acc, df_cal, df_sharp, df_score, df_picp
#
#
#
# def compute_metrics_summary(acc_list, cal_list, sharp_list, score_list, picp_list):
#
#     def compute_stats_for_category(metrics_list, category_name):
#         """Helper function to compute stats for a category of metrics"""
#         # Collect all metric names
#         metric_names = list(metrics_list[0].keys())
#
#         # Initialize dictionaries for means and stds
#         means = {}
#         stds = {}
#
#         # For each metric, collect values across all runs
#         for metric in metric_names:
#             values = [run[metric] for run in metrics_list]
#             means[f"{metric}_mean"] = np.mean(values)
#             stds[f"{metric}_std"] = np.std(values, ddof=1)  # sample std
#
#         return {f"{category_name}_mean": means, f"{category_name}_std": stds}
#
#     # Compute statistics for each category
#     acc_stats = compute_stats_for_category(acc_list, "acc")
#     cal_stats = compute_stats_for_category(cal_list, "cal")
#     picp_stats = compute_stats_for_category(picp_list, "picp")
#
#     # Handle sharpness (single metric dictionaries)
#     sharp_values = [s['sharp'] for s in sharp_list]
#     sharp_stats = {
#         "sharp_mean": {"sharp_mean": np.mean(sharp_values)},
#         "sharp_std": {"sharp_std": np.std(sharp_values, ddof=1)}
#     }
#
#     # Compute statistics for scores
#     score_stats = compute_stats_for_category(score_list, "score")
#
#     # Combine all results
#     results = {
#         **acc_stats,
#         **cal_stats,
#         **picp_stats,
#         **sharp_stats,
#         **score_stats
#     }
#
#     return results
#
#
# def create_summary_table_by_instant(acc_list, cal_list, sharp_list, score_list, picp_list):
#     """
#     Create summary tables for each instant separately.
#     Returns a dictionary where keys are instants and values are summary dictionaries.
#     """
#
#     # Get all unique instants
#     all_instants = sorted(picp_list[0]['Instant'].unique())
#
#     instant_summaries = {}
#
#     for instant in all_instants:
#         # Filter data for this instant across all runs
#         acc_instant_runs = [df[df['Instant'] == instant] for df in acc_list]
#         cal_instant_runs = [df[df['Instant'] == instant] for df in cal_list]
#         sharp_instant_runs = [df[df['Instant'] == instant] for df in sharp_list]
#         score_instant_runs = [df[df['Instant'] == instant] for df in score_list]
#         picp_instant_runs = [df[df['Instant'] == instant] for df in picp_list]
#
#         # Convert to dictionaries for compute_metrics_summary
#         # Extract first row from each filtered DataFrame (should be only one row per instant)
#         acc_dicts = [df.iloc[0].to_dict() for df in acc_instant_runs]
#         cal_dicts = [df.iloc[0].to_dict() for df in cal_instant_runs]
#         sharp_dicts = [{'sharp': df.iloc[0]['sharp']} for df in sharp_instant_runs]
#         score_dicts = [df.iloc[0].to_dict() for df in score_instant_runs]
#         picp_dicts = [df.iloc[0].to_dict() for df in picp_instant_runs]
#
#         # Compute stats for this instant
#         stats = compute_metrics_summary(acc_dicts, cal_dicts, sharp_dicts, score_dicts, picp_dicts)
#
#         summary = {}
#
#         # Process accuracy metrics
#         for metric in acc_dicts[0].keys():
#             if metric != 'Instant':  # Skip Instant column
#                 mean_val = stats["acc_mean"][f"{metric}_mean"]
#                 std_val = stats["acc_std"][f"{metric}_std"]
#                 summary[f"acc_{metric}"] = f"{mean_val:.4f} ± {std_val:.4f}"
#
#         # Process calibration metrics
#         for metric in cal_dicts[0].keys():
#             if metric != 'Instant':  # Skip Instant column
#                 mean_val = stats["cal_mean"][f"{metric}_mean"]
#                 std_val = stats["cal_std"][f"{metric}_std"]
#                 summary[f"cal_{metric}"] = f"{mean_val:.4f} ± {std_val:.4f}"
#
#         # Process PICP metrics
#         for metric in picp_dicts[0].keys():
#             if metric != 'Instant':  # Skip Instant column
#                 if metric in ['confidence_level']:
#                     # For confidence level, just show the value (should be same across runs)
#                     confidence_value = picp_dicts[0][metric]
#                     summary[f"picp_{metric}"] = f"{confidence_value:.1f}%"
#                 else:
#                     mean_val = stats["picp_mean"][f"{metric}_mean"]
#                     std_val = stats["picp_std"][f"{metric}_std"]
#                     if metric == 'picp':  # PICP is a percentage
#                         summary[f"picp_{metric}"] = f"{mean_val:.1f}% ± {std_val:.1f}%"
#                     else:
#                         summary[f"picp_{metric}"] = f"{mean_val:.4f} ± {std_val:.4f}"
#
#         # Process sharpness
#         sharp_mean = stats["sharp_mean"]["sharp_mean"]
#         sharp_std = stats["sharp_std"]["sharp_std"]
#         summary["sharp"] = f"{sharp_mean:.4f} ± {sharp_std:.4f}"
#
#         # Process score metrics
#         for metric in score_dicts[0].keys():
#             if metric != 'Instant':  # Skip Instant column
#                 mean_val = stats["score_mean"][f"{metric}_mean"]
#                 std_val = stats["score_std"][f"{metric}_std"]
#                 summary[f"score_{metric}"] = f"{mean_val:.4f} ± {std_val:.4f}"
#
#         instant_summaries[instant] = summary
#
#     return instant_summaries
#
#
#
#
# def get_Vanilla_metrics_instant(results_df, confidence_level=0.95):
#
#     accuracy_list = []
#
#     # instants = results_df['Instant'].unique()
#     instants = [0, 60, 180, 360, 1080, 1500, 3000]
#     # instants = [60]
#
#     for instant in instants:
#         df = results_df[results_df['Instant'] == instant]
#         df.reset_index(inplace=True, drop=True)
#         print(f"****** Instant {instant} ******")
#         # Get original metrics
#         metrics = uct.metrics.get_all_accuracy_metrics(df["Vanilla"].values[::], df["Ground_truth"].values[::])
#         metrics["mse"] = ((df['Ground_truth'] - df['Vanilla']) ** 2).mean()
#         # Add Instant column to each metric dictionary
#         metrics["Instant"] = instant
#         accuracy_list.append(metrics)
#
#     df_acc = pd.DataFrame(accuracy_list)
#     return df_acc
#
#
#
# def compute_Vanilla_metrics_summary(acc_list):
#
#     def compute_stats_for_category(metrics_list, category_name):
#         """Helper function to compute stats for a category of metrics"""
#         # Collect all metric names
#         metric_names = list(metrics_list[0].keys())
#
#         # Initialize dictionaries for means and stds
#         means = {}
#         stds = {}
#
#         # For each metric, collect values across all runs
#         for metric in metric_names:
#             values = [run[metric] for run in metrics_list]
#             means[f"{metric}_mean"] = np.mean(values)
#             stds[f"{metric}_std"] = np.std(values, ddof=1)  # sample std
#
#         return {f"{category_name}_mean": means, f"{category_name}_std": stds}
#
#     # Compute statistics for each category
#     acc_stats = compute_stats_for_category(acc_list, "acc")
#
#     # Combine all results
#     results = {
#         **acc_stats,
#     }
#     return results
#
#
# def create_Vanilla_summary_table_by_instant(acc_list):
#     """
#     Create summary tables for each instant separately.
#     Returns a dictionary where keys are instants and values are summary dictionaries.
#     """
#
#     # Get all unique instants
#     all_instants = sorted(acc_list[0]['Instant'].unique())
#
#     instant_summaries = {}
#
#     for instant in all_instants:
#         # Filter data for this instant across all runs
#         acc_instant_runs = [df[df['Instant'] == instant] for df in acc_list]
#
#         # Convert to dictionaries for compute_metrics_summary
#         # Extract first row from each filtered DataFrame (should be only one row per instant)
#         acc_dicts = [df.iloc[0].to_dict() for df in acc_instant_runs]
#
#         # Compute stats for this instant
#         stats = compute_Vanilla_metrics_summary(acc_dicts)
#
#         summary = {}
#
#         # Process accuracy metrics
#         for metric in acc_dicts[0].keys():
#             if metric != 'Instant':  # Skip Instant column
#                 mean_val = stats["acc_mean"][f"{metric}_mean"]
#                 std_val = stats["acc_std"][f"{metric}_std"]
#                 summary[f"acc_{metric}"] = f"{mean_val:.4f} ± {std_val:.4f}"
#
#         instant_summaries[instant] = summary
#
#     return instant_summaries
#
#
#
# acc_1, cal_1, sharp_1, score_1, picp_1 = get_prob_metrics_instant(df_BPINN_1)
# acc_2, cal_2, sharp_2, score_2, picp_2 = get_prob_metrics_instant(df_BPINN_2)
#
# acc_metric_1 = get_Vanilla_metrics_instant(df_BPINN_1)
# acc_metric_2 = get_Vanilla_metrics_instant(df_BPINN_2)
#
# # Create lists from your data
# acc_list = [acc_1, acc_2]
# cal_list = [cal_1, cal_2]
# sharp_list = [sharp_1, sharp_2]
# score_list = [score_1, score_2]
# picp_list = [picp_1, picp_2]
#
# # Create lists from your data
# acc_metric_list = [acc_metric_1, acc_metric_2]
#
#
# # Get the instant summaries
# instant_summaries = create_summary_table_by_instant(acc_list, cal_list, sharp_list, score_list, picp_list)
# for instant, summary in instant_summaries.items():
#     print(f"\n{'='*60}")
#     print(f"Summary for Instant {instant}:")
#     print(f"{'='*60}")
#     for metric, value in summary.items():
#         print(f"{metric}: {value}")
#     print()
#
# # Get the instant summaries
# instant_summaries = create_Vanilla_summary_table_by_instant(acc_metric_list)
# for instant, summary in instant_summaries.items():
#     print(f"\n{'='*60}")
#     print(f"Summary for Instant {instant}:")
#     print(f"{'='*60}")
#     for metric, value in summary.items():
#         print(f"{metric}: {value}")
#     print()



# # %% plot 1
# import pandas as pd
# import matplotlib.pyplot as plt
# import numpy as np
#
#
# df_BPINN = pd.read_csv("/home/jalcibar/Documents/MGEP Dropbox/Jokin Alcibar Ibarzabal/PhD/PhD Documents/50 - Projects/61 - PHM_2025/Code/result_BPINN_Heteros.csv")
# df_BPINN.rename(columns={
#     df_BPINN.columns[2]: "Pred_mean_BPINN",
#     df_BPINN.columns[3]: "Total_Unc_BPINN",
#     df_BPINN.columns[4]: "Aleatoric_BPINN",
#     df_BPINN.columns[5]: "Epistemic_BPINN"
# }, inplace=True)
# df_BPINN = df_BPINN.drop(["Instant", "X", "Vanilla", "Ground_truth"], axis=1)
#
#
# df_MCD = pd.read_csv("/home/jalcibar/Documents/MGEP Dropbox/Jokin Alcibar Ibarzabal/PhD/PhD Documents/50 - Projects/61 - PHM_2025/Code/result_DPINN_Heteros.csv")
# df_MCD.rename(columns={
#     df_MCD.columns[2]: "Pred_mean_MCD",
#     df_MCD.columns[3]: "Total_Unc_MCD",
#     df_MCD.columns[4]: "Aleatoric_MCD",
#     df_MCD.columns[5]: "Epistemic_MCD"
# }, inplace=True)
#
# df = pd.concat([df_MCD, df_BPINN], axis=1)
#
# def plot_sol_conf_total(results_df, img_path=None):
#     # instants = results_df['Instant'].unique()
#     # instants = [0, 180, 360, 1089, 1500, 2900]
#     instants = [0, 180, 360, 1080, 1500, 3000]
#     # instants = [0, 180]
#
#     full_mean = None
#     full_unc = None
#     full_true = None
#     full_vanilla = None
#
#     for instant in instants:
#         instant_data = results_df[results_df['Instant'] == instant]
#         instant_data = instant_data.sort_values('X')
#
#         x = instant_data["X"].values
#
#         # ========= create composite figure (main + epistemic + aleatoric) =========
#         fig, ax1 = plt.subplots()
#         # Ground truth
#         ax1.plot(instant_data["X"], instant_data["Ground_truth"],
#                  'r-', linewidth=2, label='Ground Truth')
#
#         # Vanilla PINN
#         ax1.plot(instant_data["X"], instant_data["Vanilla"],
#                  'g-', linewidth=2, label='Vanilla PINN')
#
#         # MCD model prediction
#         ax1.plot(instant_data["X"], instant_data["Pred_mean_MCD"],
#                  'm-', linewidth=2, label='MCD Predictive Mean')
#
#         # BPINN model prediction
#         ax1.plot(instant_data["X"], instant_data["Pred_mean_BPINN"],
#                  'b-', linewidth=2, label='BPINN Predictive Mean')
#
#
#         # BPINN uncertainty (2σ)
#         ax1.fill_between(
#             instant_data["X"],
#             instant_data['Pred_mean_BPINN'] - 2 * instant_data['Total_Unc_BPINN'],
#             instant_data['Pred_mean_BPINN'] + 2 * instant_data['Total_Unc_BPINN'],
#             alpha=0.2, color='blue', edgecolor='darkblue', linewidth=1,
#             linestyle='--', label='BPINN Total Unc. (2σ)'
#         )
#
#         # MCD
#         ax1.fill_between(
#             instant_data["X"],
#             instant_data['Pred_mean_MCD'] - instant_data['Total_Unc_MCD'],
#             instant_data['Pred_mean_MCD'] + instant_data['Total_Unc_MCD'],
#             alpha=0.15, color='magenta', edgecolor='darkmagenta', linewidth=1,
#             linestyle='--', label='MCD Total Unc. (2σ)'
#         )
#
#         ax1.set_title(f'1D Heat Equation at t = {instant / 60:.2f} (hours)',
#                       fontsize=20, pad=10)
#         ax1.set_xlabel('Position (x)', fontsize=16, labelpad=5)
#         ax1.set_ylabel(r'Temperature ($\circ C$)', fontsize=16, labelpad=5)
#         # ax1.grid(True, linestyle='--', alpha=0.5)
#         ax1.legend(fontsize=12, loc='best', framealpha=1)
#         ax1.set_xlim(instant_data["X"].min(), instant_data["X"].max())
#         y_min = min(
#             instant_data["Ground_truth"].min(),
#             instant_data["Vanilla"].min(),
#             (instant_data["Pred_mean_MCD"] - 2 * instant_data["Total_Unc_MCD"]).min(),
#             (instant_data["Pred_mean_BPINN"] - 2 * instant_data["Total_Unc_BPINN"]).min()
#         ) - 0.1
#
#         y_max = max(
#             instant_data["Ground_truth"].max(),
#             instant_data["Vanilla"].max(),
#             (instant_data["Pred_mean_MCD"] + 2 * instant_data["Total_Unc_MCD"]).max(),
#             (instant_data["Pred_mean_BPINN"] + 2 * instant_data["Total_Unc_BPINN"]).max()
#         ) + 0.1
#
#         ax1.set_ylim(y_min, y_max)
#
#
#         plt.tight_layout(pad=0)
#         plt.show()
#         fig.savefig(f"/home/jalcibar/Downloads/instant_{instant:.2f}.svg", format='svg', bbox_inches='tight')
#         plt.close()
#
# plot_sol_conf_total(df)
#
# # %% Aleatoric and Epistemic
#
# import seaborn as sns
# import matplotlib.pyplot as plt
# import numpy as np
# import matplotlib
#
# df = pd.read_csv("/home/jalcibar/Documents/MGEP Dropbox/Jokin Alcibar Ibarzabal/PhD/PhD Documents/50 - Projects/61 - PHM_2025/Code/result_BPINN_Heteros.csv")
#
#
# # Assuming aleatoric and epistemic uncertainties are arrays of shape (5760,)
# aleatoric = df['Aleatoric'].values
# epistemic = df['Epistemic'].values
#
# # ! 2. Hexbin Plot for Large Datasets
# plt.figure(figsize=(10, 8))
# hb = plt.hexbin(aleatoric, epistemic, gridsize=50, cmap='Blues', bins='log')
# plt.xlabel('Aleatoric Uncertainty')
# plt.ylabel('Epistemic Uncertainty')
# plt.title('Uncertainty Distribution - Hexbin')
# cb = plt.colorbar(hb)
# cb.set_label('log10(count)')
# plt.show()
# # ! 3. Time-Aggregated Scatter with Transparency
# plt.figure(figsize=(10, 8))
#
# # Option A: Aggregate by hour (96 points instead of 5760)
# hourly_ale = df.groupby(df.index // 60)['Aleatoric'].mean()
# hourly_epi = df.groupby(df.index // 60)['Epistemic'].mean()
#
# plt.scatter(hourly_ale, hourly_epi, alpha=0.6, s=50,
#            c=np.arange(len(hourly_ale)), cmap='plasma')
# plt.xlabel('Average Aleatoric Uncertainty (per hour)')
# plt.ylabel('Average Epistemic Uncertainty (per hour)')
# plt.colorbar(label='Hour (0-95)')
# plt.title('Hourly Average Uncertainty Distribution')
# plt.show()
# # ! 4. Animated Time Progression
# from matplotlib.animation import FuncAnimation
#
# fig, ax = plt.subplots(figsize=(10, 8))
# scat = ax.scatter([], [], alpha=0.5, s=20)
# ax.set_xlim(aleatoric.min(), aleatoric.max())
# ax.set_ylim(epistemic.min(), epistemic.max())
# ax.set_xlabel('Aleatoric Uncertainty')
# ax.set_ylabel('Epistemic Uncertainty')
#
# def update(frame):
#     # Show last N minutes in a moving window
#     window_size = 120  # 2 hours
#     start = max(0, frame - window_size)
#     scat.set_offsets(np.c_[aleatoric[start:frame], epistemic[start:frame]])
#     ax.set_title(f'Uncertainty Evolution - Minute {frame}')
#     return scat,
#
# ani = FuncAnimation(fig, update, frames=range(0, len(aleatoric), 60),  # every hour
#                    interval=100, blit=True)
# plt.show()
# # ! 5. Density by Time Periods
# fig, axes = plt.subplots(2, 2, figsize=(12, 10))
#
# # Day 1 vs Day 2
# periods = {
#     'Day 1': (0, 1440),
#     'Day 2': (1440, 2880),
#     'Day 3': (2880, 4320),
#     'Day 4': (4320, 5760)
# }
#
# for ax, (title, (start, end)) in zip(axes.flat, periods.items()):
#     mask = (df.index >= start) & (df.index < end)
#     sns.kdeplot(x=df.loc[mask, 'Aleatoric'],
#                y=df.loc[mask, 'Epistemic'],
#                ax=ax, fill=True, alpha=0.8, cmap='viridis')
#     ax.set_title(title, fontsize=16,)
#     ax.set_xlabel('Aleatoric', fontsize=14)
#     ax.set_ylabel('Epistemic', fontsize=14)
#
# plt.tight_layout(pad=2.0, h_pad=2.5, w_pad=2.5)
# fig.savefig(f"/home/jalcibar/Downloads/Uncertainty_Density.svg", format='svg', bbox_inches='tight')
#
# plt.show()
#
# # %% ! 5. Density by Time Periods with Colorbars
# fig, axes = plt.subplots(2, 2, figsize=(14, 10))
#
# # Day 1 vs Day 2
# periods = {
#     'Day 1': (0, 1440),
#     'Day 2': (1440, 2880),
#     'Day 3': (2880, 4320),
#     'Day 4': (4320, 5760)
# }
#
# for ax, (title, (start, end)) in zip(axes.flat, periods.items()):
#     mask = (df.index >= start) & (df.index < end)
#
#     # Create the KDE plot and capture the artist
#     kde_plot = sns.kdeplot(
#         x=df.loc[mask, 'Aleatoric'],
#         y=df.loc[mask, 'Epistemic'],
#         ax=ax,
#         fill=True,
#         alpha=0.8,
#         cmap='viridis'
#     )
#
#     # Get the contour collection for the colorbar
#     collections = ax.collections
#     if collections:
#         # Get the actual density range
#         contour = collections[-1]
#         vmin, vmax = contour.get_clim()
#         # Add colorbar for this subplot
#         cbar = plt.colorbar(collections[-1], ax=ax, pad=0.02)
#         cbar.set_label('Density', fontsize=12, rotation=270, labelpad=20)
#         # cbar.mappable.set_clim(0, 0.5)
#         # Relabel the ticks to show 0-1 range
#         cbar.set_ticks([vmin, (vmin + vmax) / 2, vmax])
#         cbar.set_ticklabels(['0', '0.5', '1'])
#
#     ax.set_title(title, fontsize=16)
#     ax.set_xlabel('Aleatoric', fontsize=14)
#     ax.set_ylabel('Epistemic', fontsize=14)
#
# plt.tight_layout(pad=2.0, h_pad=2.5, w_pad=2.5)
# fig.savefig(f"/home/jalcibar/Downloads/Uncertainty_Density.svg", format='svg', bbox_inches='tight')
# plt.show()
#
# # %% Sensitivity analysis
# import numpy as np
# import matplotlib.pyplot as plt
#
# # Data: CRPS[I][R] in the order [B1, B2, B3, B4]
# # B1=2880, B2=5760, B3=8640, B4=11520
# crps_values = {
#     5: {
#         5000:  [3.181, 2.349, 2.084, 2.704],  # I1, R1
#         10000: [2.760, 1.671, 0.971, 0.662],  # I1, R2
#         20000: [3.192, 2.291, 1.332, 1.591],  # I1, R3
#     },
#     100: {
#         5000:  [2.863, 2.355, 2.112, 2.295],  # I2, R1
#         10000: [2.553, 2.256, 2.039, 1.731],  # I2, R2
#         20000: [2.440, 1.823, 1.553, 1.787],  # I2, R3
#     },
#     200: {
#         5000:  [3.026, 2.420, 1.855, 2.137],  # I3, R1
#         10000: [2.695, 2.379, 1.897, 1.964],  # I3, R2
#         20000: [2.482, 2.344, 1.848, 1.314],  # I3, R3
#     },
# }
#
# # Standard deviations from the table: std[I][R] in order [B1, B2, B3, B4]
# crps_std = {
#     5: {
#         5000:  [0.25, 0.31, 0.21, 0.44],
#         10000: [0.51, 0.22, 0.11, 0.06],
#         20000: [0.52, 0.05, 0.02, 0.26],
#     },
#     100: {
#         5000:  [0.41, 0.27, 0.21, 0.52],
#         10000: [0.72, 0.41, 0.53, 0.54],
#         20000: [0.46, 0.35, 0.41, 0.35],
#     },
#     200: {
#         5000:  [0.21, 0.49, 0.52, 0.25],
#         10000: [0.35, 0.36, 0.28, 0.44],
#         20000: [0.28, 0.13, 0.24, 0.25],
#     },
# }
#
# I_values = [5, 100, 200]
# R_values = [5000, 10000, 20000]
#
# # Increasing x-axis: B1..B4
# B_values = np.array([2880, 5760, 8640, 11520])
#
# # Residual encoding
# R_markers = {5000: '*', 10000: 'o', 20000: 's'}
# R_linestyles = {5000: '--', 10000: '-', 20000: '-.'}
#
# # IMPORTANT: do NOT prefix hex colors with "tab:"
# R_colors = {
#     5000: '#5599ffff',
#     10000: '#ffb380ff',
#     20000: '#80ffb3ff'
# }
#
# def plot_crps_corrected():
#     # Y-limits must consider both mean and (text) placement, so include std padding as well
#     all_means = [v for I in I_values for R in R_values for v in crps_values[I][R]]
#     all_stds  = [s for I in I_values for R in R_values for s in crps_std[I][R]]
#     ymin, ymax = min(all_means), max(all_means)
#     yspan = (ymax - ymin) if (ymax - ymin) > 0 else 1.0
#     pad = 0.08 * yspan
#
#     fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
#
#     # Vertical offsets (in data units) to reduce overlap of the "±std" labels
#     std_offsets = {
#         5000:  0.12,
#         10000: -0.12,
#         20000: 0.20
#     }
#
#     for ax, I in zip(axes, I_values):
#         for R in R_values:
#             ax.plot(
#                 B_values,
#                 crps_values[I][R],
#                 color='black',
#                 linestyle=R_linestyles[R],
#                 linewidth=2.2,
#                 marker=R_markers[R],
#                 markersize=8 if R != 5000 else 15,
#                 markerfacecolor=R_colors[R],
#                 markeredgecolor='black',
#                 markeredgewidth=1.4,
#                 label=f'Residual = {R:,}'
#             )
#
#             # Add ±std text at each point (no error bars)
#             for x, y, s in zip(B_values, crps_values[I][R], crps_std[I][R]):
#                 ax.text(
#                     x,
#                     y + std_offsets[R],
#                     f"±{s:.2f}",
#                     fontsize=10,
#                     ha='center',
#                     va='center',
#                     color='black'
#                 )
#
#         ax.set_title(f'Initial samples= {I}', fontsize=14)
#         ax.set_xlabel('Boundary samples', fontsize=14)
#         ax.set_xticks(B_values)
#         ax.tick_params(axis='x', labelsize=13)
#         ax.tick_params(axis='y', labelsize=13)
#         ax.grid(True, linestyle='--', alpha=0.3)
#         ax.set_ylim(ymin - pad, ymax + pad)
#
#     axes[0].set_ylabel('CRPS', fontsize=14)
#     axes[0].legend(loc='lower left', frameon=True)
#
#     # Optional note (uncomment if you want it in-panel)
#     # axes[0].text(0.02, 0.02, "Values shown as mean ± std",
#     #              transform=axes[0].transAxes, fontsize=10, va='bottom')
#
#     plt.tight_layout()
#     fig.savefig("/home/jalcibar/Downloads/Sensitivity_analysis.svg",
#                 format='svg', bbox_inches='tight')
#     plt.show()
#
# if __name__ == "__main__":
#     plot_crps_corrected()


