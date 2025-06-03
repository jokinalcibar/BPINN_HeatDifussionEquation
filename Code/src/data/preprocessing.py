#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 5/30/25 at 08:29:49

@author: jalcibar
"""

from configs import config
import os
import pandas as pd
import numpy as np

def load_data_op(file_path):
    # CSV_FILE = file_path
    dfbig = pd.read_csv(file_path, index_col='Datetime', parse_dates=['Datetime'])
    # if os.path.exists(CSV_FILE):
    #     dfbig = pd.read_csv(CSV_FILE, index_col='Datetime', parse_dates=['Datetime'])
    # else:
    #     dfbig = ormazabal.loadSierraBravaOperational()
    #     dfbig.to_csv(CSV_FILE, index_label='Datetime')
    day = 32
    if day is not None:
        start_date_num = (1440 * day)  # 82 two cloudless days661 first day and X=32 more ahead.
        start_date = dfbig.index[start_date_num]
        end_date = dfbig.index[1440 * 4 + start_date_num - 1]
        print('Today is from ' +str(start_date) + ' to '+ str(end_date))
        dfsmall = dfbig[start_date:end_date]  # .resample('10min').mean()

        TOT = dfsmall['TOT']
        Tamb = dfsmall['Ambient temperature']
        K = dfsmall['Load']
        time = np.array(list(range(len(TOT))))
    time = np.array(time)
    Tamb = np.array(Tamb)
    K = np.array(K)
    TOT = np.array(TOT)
    return time.flatten()[:, None],TOT.flatten()[:, None],Tamb.flatten()[:, None],K.flatten()[:, None]
