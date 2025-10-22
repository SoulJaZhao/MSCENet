import numpy as np
import pandas as pd
import os
from sklearn.preprocessing import StandardScaler
from deepod.models.time_series import DeepSVDDTS, TranAD, PReNetTS, TimesNet
from deepod.metrics import ts_metrics
from deepod.metrics import point_adjustment # execute point adjustment for time series ad

if __name__ == '__main__':
    print(os.getcwd())
    dataset_name = 'SMD'
    model_name = 'TimesNet'
    scaler = StandardScaler()
    if dataset_name == 'SMD':
        train_data = np.load('dataset/SMD/SMD_train.npy')
        scaler.fit(train_data)
        test_data = np.load('dataset/SMD/SMD_test.npy')
        scaler.fit(test_data)
        X_train = scaler.transform(train_data)
        X_test = scaler.transform(test_data)
        labels = np.load('dataset/SMD/SMD_test_label.npy')
    elif dataset_name == 'PSM':
        train_data = pd.read_csv('dataset/PSM/train.csv').values[:, 1:]
        train_data = np.nan_to_num(train_data)
        test_data = pd.read_csv('dataset/PSM/test.csv').values[:, 1:]
        test_data = np.nan_to_num(test_data)
        labels = pd.read_csv('dataset/PSM/test_label.csv').values[:, 1:]
        scaler.fit(train_data)
        scaler.fit(test_data)
        X_train = scaler.transform(train_data)
        X_test = scaler.transform(test_data)
    elif dataset_name == 'SMAP':
        train_data = np.load('dataset/SMAP/SMAP_train.npy')
        test_data = np.load('dataset/SMAP/SMAP_test.npy')
        labels = np.load('dataset/SMAP/SMAP_test_label.npy')
        scaler.fit(train_data)
        scaler.fit(test_data)
        X_train = scaler.transform(train_data)
        X_test = scaler.transform(test_data)
    elif dataset_name == 'SWAT':
        train_data = pd.read_csv('dataset/SWAT/swat_train2.csv')
        test_data = pd.read_csv('dataset/SWAT/swat2.csv')
        labels = test_data.values[:, -1:]
        train_data = train_data.values[:, :-1]
        test_data = test_data.values[:, :-1]
        scaler.fit(train_data)
        scaler.fit(test_data)
        X_train = scaler.transform(train_data)
        X_test = scaler.transform(test_data)

    if model_name == 'TransAD':
        clf = TranAD(device='cpu')
    elif model_name == 'TimesNet':
        clf = TimesNet(device='cpu')

    clf.fit(X_train)
    scores = clf.decision_function(X_test)

    # evaluation of time series anomaly detection
    eval_metrics = ts_metrics(labels, scores)
    print(eval_metrics)
    adj_eval_metrics = ts_metrics(labels, point_adjustment(labels, scores))
    print(adj_eval_metrics)