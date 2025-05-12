#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 5/12/25 at 09:02:43

@author: jalcibar
"""
import numpy as np


def analytical_solution(x, tau, alpha, lambda_factor):
    return np.exp(-np.pi ** 2 * alpha * (tau / lambda_factor)) * np.sin(np.pi * x.numpy())
