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

def load_data_fact():
    path_str = r'/home/iramirezg/MGEP Dropbox/Ibai Ramirez Garcia/Datasets/OCT_Data/'
    data1 = pd.read_excel(path_str + r'200214_CA_304632_fibra+sensores.xlsx', index_col ='Time', parse_dates = True)
    data1.Tiempo = data1.Tiempo/(60*60)
    data1 = data1.set_index('Tiempo')
    TOT = data1['Oil temperature 2']
    #HST = data1['TW 1']
    Tamb = data1['Tamb']
    K = data1[['Current L1','Current L2','Current L3']].max(axis=1) / 1587.7
    time = np.array(list(range(len(TOT))))/6
    Tamb = np.array(Tamb)
    K = np.array(K)
    TOT = np.array(TOT)
    #doi = TOT.iloc[0]-Tamb.iloc[0]
    #doi = [doi]*len(TOT)
    #Kacc = np.cumsum(K) / (time + 1)
    return time.flatten()[:, None],TOT.flatten()[:, None],Tamb.flatten()[:, None],K.flatten()[:, None]
    #return time,Tamb,K,Kacc,doi,TOT,HST