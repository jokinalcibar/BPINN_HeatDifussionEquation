#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 5/9/25 at 12:44:47

@author: jalcibar
"""
import pandas as pd
import uncertainty_toolbox as uct
import numpy as np


# def get_prob_metrics(results_df):
#     """
#        Calculate Mean Absolute Error (MAE), Root Mean Square Error (RMSE).
#
#        Parameters:
#        df_pred (pd.Dataframe): True labels, Prediction.
#
#        Returns:
#        Dataframe: MAE, RMSE.
#        """
#
#     accuracy_list = []
#     calibration_list = []
#     sharpness_list = []
#     scoring_list = []
#
#     instants = results_df['Instant'].unique()
#
#     for instant in instants:
#         df = results_df[results_df['Instant'] == instant]
#         df.reset_index(inplace=True, drop=True)
#         metrics = uct.metrics.get_all_metrics(df["Pred_mean"].values[::], df["Total_Unc"].values[::],
#                                               df["Ground_truth"].values[::])
#
#         metrics["accuracy"]["mse"] = ((df['Ground_truth'] - df['Pred_mean']) ** 2).mean()
#
#         metrics["accuracy"]["Instant"] = instant
#         metrics["avg_calibration"]["Instant"] = instant
#         metrics["sharpness"]["Instant"] = instant
#         metrics["scoring_rule"]["Instant"] = instant
#
#         accuracy_list.append(metrics["accuracy"])
#         calibration_list.append(metrics["avg_calibration"])
#         sharpness_list.append(metrics["sharpness"])
#         scoring_list.append(metrics["scoring_rule"])
#
#     df_acc = pd.DataFrame(accuracy_list)
#     df_cal = pd.DataFrame(calibration_list)
#     df_sharp = pd.DataFrame(sharpness_list)
#     df_score = pd.DataFrame(scoring_list)
#
#     return df_acc, df_cal, df_sharp, df_score


def get_prob_metrics_instant(results_df, confidence_level=0.95):
    """
    Calculate probabilistic metrics including PICP for each time instant.

    Parameters:
    results_df (pd.DataFrame): DataFrame with predictions, uncertainties, and ground truth
    confidence_level (float): Confidence level for prediction intervals (default: 0.95)

    Returns:
    tuple: (df_acc, df_cal, df_sharp, df_score, df_picp)
    """

    accuracy_list = []
    calibration_list = []
    sharpness_list = []
    scoring_list = []
    picp_list = []

    instants = results_df['Instant'].unique()

    # Z-score for normal distribution (1.96 for 95% confidence)
    z_score = 1.96 if confidence_level == 0.95 else np.abs(np.percentile(
        np.random.randn(1000000), (1 + confidence_level) * 50))

    for instant in instants:
        df = results_df[results_df['Instant'] == instant]
        df.reset_index(inplace=True, drop=True)
        print(f"****** Instant {instant} ******")
        # Get original metrics
        metrics = uct.metrics.get_all_metrics(df["Pred_mean"].values[::],
                                              df["Total_Unc"].values[::],
                                              df["Ground_truth"].values[::])

        metrics["accuracy"]["mse"] = ((df['Ground_truth'] - df['Pred_mean']) ** 2).mean()

        # Add Instant column to each metric dictionary
        metrics["accuracy"]["Instant"] = instant
        metrics["avg_calibration"]["Instant"] = instant
        metrics["sharpness"]["Instant"] = instant
        metrics["scoring_rule"]["Instant"] = instant

        # Calculate PICP for this instant
        pred_mean = df["Pred_mean"].values
        total_unc = df["Total_Unc"].values
        ground_truth = df["Ground_truth"].values

        # Calculate prediction interval
        lower = pred_mean - z_score * total_unc
        upper = pred_mean + z_score * total_unc

        # Calculate PICP metrics
        coverage = np.logical_and(ground_truth >= lower, ground_truth <= upper)
        picp_value = np.mean(coverage) * 100
        mpiw_value = np.mean(upper - lower)

        # Create PICP dictionary
        picp_dict = {
            "picp": picp_value,
            "mpiw": mpiw_value,
            "confidence_level": confidence_level * 100,
            "coverage_count": int(np.sum(coverage)),
            "total_points": len(coverage),
            "Instant": instant
        }

        accuracy_list.append(metrics["accuracy"])
        calibration_list.append(metrics["avg_calibration"])
        sharpness_list.append(metrics["sharpness"])
        scoring_list.append(metrics["scoring_rule"])
        picp_list.append(picp_dict)

    # Convert lists to DataFrames
    df_acc = pd.DataFrame(accuracy_list)
    df_cal = pd.DataFrame(calibration_list)
    df_sharp = pd.DataFrame(sharpness_list)
    df_score = pd.DataFrame(scoring_list)
    df_picp = pd.DataFrame(picp_list)

    return df_acc, df_cal, df_sharp, df_score, df_picp


def prob_metric(results_df, confidence_level=0.95):
    metrics = uct.metrics.get_all_metrics(results_df["Pred_mean"].values[::],
                                          results_df["Total_Unc"].values[::],
                                          results_df["Ground_truth"].values[::])
    metrics["accuracy"]["mse"] = ((results_df['Ground_truth'] - results_df['Pred_mean']) ** 2).mean()

    # Calculate PICP
    pred_mean = results_df["Pred_mean"].values
    total_unc = results_df["Total_Unc"].values
    ground_truth = results_df["Ground_truth"].values
    # Z-score for normal distribution (1.96 for 95% confidence)
    z_score = 1.96 if confidence_level == 0.95 else np.abs(np.percentile(np.random.randn(1000000),
                                                                         (1 + confidence_level) * 50))
    # Calculate prediction interval
    lower = pred_mean - z_score * total_unc
    upper = pred_mean + z_score * total_unc
    # Calculate PICP metrics
    coverage = np.logical_and(ground_truth >= lower, ground_truth <= upper)
    picp_value = np.mean(coverage) * 100
    # Calculate MPIW (Mean Prediction Interval Width)
    mpiw_value = np.mean(upper - lower)
    df_picp = {
        "picp": picp_value,
        "mpiw": mpiw_value,
        "confidence_level": confidence_level * 100,
        "coverage_count": int(np.sum(coverage)),
        "total_points": len(coverage)
    }

    df_acc = metrics["accuracy"]
    df_cal = metrics["avg_calibration"]
    df_sharp = metrics["sharpness"]
    df_score = metrics["scoring_rule"]

    return df_acc, df_cal, df_sharp, df_score, df_picp


def get_accuracy_metrics_instant(results_df):

    accuracy_list = []
    instants = results_df['Instant'].unique()

    for instant in instants:
        df = results_df[results_df['Instant'] == instant]
        df.reset_index(inplace=True, drop=True)
        print(f"****** Instant {instant} ******")

        # Get accuracy metrics
        metrics = uct.metrics.get_all_accuracy_metrics(
            df["Pred_mean"].values[::],
            df["Ground_truth"].values[::]
        )

        # Calculate MSE
        metrics["mse"] = ((df['Ground_truth'] - df['Pred_mean']) ** 2).mean()

        # Add Instant column
        metrics["Instant"] = instant

        accuracy_list.append(metrics)

    # Convert list to DataFrame
    df_acc = pd.DataFrame(accuracy_list)

    return df_acc


def accuracy_metric(results_df):

    metrics = uct.metrics.get_all_accuracy_metrics(
        results_df["Pred_mean"].values[::],
        results_df["Ground_truth"].values[::]
    )

    # Calculate MSE
    metrics["mse"] = ((results_df['Ground_truth'] - results_df['Pred_mean']) ** 2).mean()

    return metrics