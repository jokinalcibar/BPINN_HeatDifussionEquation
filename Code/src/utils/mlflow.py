#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 2/16/24 at 15:14:15

@author: jalcibar
"""

import mlflow


def find_best_run_for_experiment(exp_id, metric, asc_desc):
    # Retrieve all runs from the specified experiment
    metric = f"metrics.{metric}"
    order_command = f"{metric} {asc_desc}"
    runs = mlflow.search_runs(experiment_ids=[exp_id], order_by=[order_command])
    # Check if there are any runs in the experiment
    if len(runs) > 0:
        # The first run after ordering by test_loss in ascending order will have the lowest test_loss
        best_run = runs.iloc[0]
        return best_run["run_id"], best_run[metric]
    else:
        return None


def find_best_run_for_experiment_with_parameter(exp_id, metric, asc_desc, parameter_name, parameter_value):
    # Construct the filter string for the parameter
    parameter_filter = f"params.{parameter_name} = '{parameter_value}'"

    # Retrieve all runs from the specified experiment that match the parameter filter
    metric = f"metrics.{metric}"
    order_command = f"{metric} {asc_desc}"
    runs = mlflow.search_runs(experiment_ids=[exp_id], filter_string=parameter_filter, order_by=[order_command])

    # Check if there are any runs in the experiment that match the criteria
    if len(runs) > 0:
        # The first run after ordering by the specified metric in the specified order will have the best value
        best_run = runs.iloc[0]
        return best_run["run_id"], best_run[metric]
    else:
        return None

