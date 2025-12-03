#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 5/9/25 at 12:44:47

@author: jalcibar
"""
import pandas as pd
import uncertainty_toolbox as uct


def get_prob_metrics(results_df):
    """
       Calculate Mean Absolute Error (MAE), Root Mean Square Error (RMSE).

       Parameters:
       df_pred (pd.Dataframe): True labels, Prediction.

       Returns:
       Dataframe: MAE, RMSE.
       """

    accuracy_list = []
    calibration_list = []
    sharpness_list = []
    scoring_list = []

    instants = results_df['Instant'].unique()

    for instant in instants:
        df = results_df[results_df['Instant'] == instant]
        df.reset_index(inplace=True, drop=True)
        metrics = uct.metrics.get_all_metrics(df["Pred_mean"].values[::], df["Total_Unc"].values[::],
                                              df["Ground_truth"].values[::])

        metrics["accuracy"]["mse"] = ((df['Ground_truth'] - df['Pred_mean']) ** 2).mean()

        metrics["accuracy"]["Instant"] = instant
        metrics["avg_calibration"]["Instant"] = instant
        metrics["sharpness"]["Instant"] = instant
        metrics["scoring_rule"]["Instant"] = instant

        accuracy_list.append(metrics["accuracy"])
        calibration_list.append(metrics["avg_calibration"])
        sharpness_list.append(metrics["sharpness"])
        scoring_list.append(metrics["scoring_rule"])

    df_acc = pd.DataFrame(accuracy_list)
    df_cal = pd.DataFrame(calibration_list)
    df_sharp = pd.DataFrame(sharpness_list)
    df_score = pd.DataFrame(scoring_list)

    return df_acc, df_cal, df_sharp, df_score


def prob_metric(results_df):
    metrics = uct.metrics.get_all_metrics(results_df["Pred_mean"].values[::], results_df["Total_Unc"].values[::],
                                          results_df["Ground_truth"].values[::])
    metrics["accuracy"]["mse"] = ((results_df['Ground_truth'] - results_df['Pred_mean']) ** 2).mean()
    df_acc = metrics["accuracy"]
    df_cal = metrics["avg_calibration"]
    df_sharp = metrics["sharpness"]
    df_score = metrics["scoring_rule"]
    return df_acc, df_cal, df_sharp, df_score
