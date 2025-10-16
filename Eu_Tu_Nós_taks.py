# -*- coding: utf-8 -*-
"""
Created on Mon Oct 13 16:17:57 2025

@author: rodri
"""
from Trabalho_AA2_1 import arranjar_data, submit_kaggle, gerar_inicio_fim, separar, sample_mem, func_rmse, pred_teste, regressao, regressao_linear, plot_y_yhat, blocos, validate_poly_regression, plot_melhores_graus, distribuição_graus, regressao_polinomial, tirar_variavel, tirar_train_val_test, ver_correlacao_1, adic_variaveis, ver_correlacao_2, recriar_df, validate_knn_regression, best_knn_regression

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
import seaborn as sns
from sklearn.linear_model import RidgeCV
from sklearn.neighbors import KNeighborsRegressor
import time
from sklearn.preprocessing import StandardScaler

path_to_file_1 = 'C:/Users/ferre/OneDrive/Desktop/mlNOVA/X_train.csv'

path_to_file_2 = 'C:/Users/ferre/OneDrive/Desktop/mlNOVA/X_test.csv'

# Carrega o ficheiro para um dataframe
dados = pd.read_csv(path_to_file_1, thousands=',', index_col=13,parse_dates=True)

teste = pd.read_csv(path_to_file_2, thousands=',', index_col=0,parse_dates=True)

#dados["t"] = dados.index

#dados.set_index("Id", inplace = True)

#dados.set_columns= ["t", "x_1", "y_1", "v_x_1", "v_y_1", "x_1", "y_2", "v_x_2", "v_y_2" "x_3", "y_3", "v_x_3", "v_y_3"]

n = int(len(dados)/257)

def task_1_2():
    dados_1 = arranjar_data(dados, n)
    kag = submit_kaggle(teste)
    X_train,X_val,X_test,y_train,y_val,y_test = separar(dados_1)
    regressao_linear(X_train, y_train, X_val, y_val, X_test, y_test, kag, resultados=True)

def task_2_2():
    dados_1 = arranjar_data(dados, n)
    kag = submit_kaggle(teste)
    X_train,X_val,X_test,y_train,y_val,y_test = separar(dados_1)
    tam = sample_mem(X_train)
    regressao_polinomial(X_train[0:3000], y_train[0:3000], X_val, y_val, X_test, y_test, kag, RidgeCV(alphas=np.logspace(-3, 3, 20)), 14, 'polynomial_submission') 

def task_3_2():
    dados_1 = arranjar_data(dados, n)
    X_train,X_val,X_test,y_train,y_val,y_test = separar(dados_1)
    X_train, X_val, X_test = tirar_train_val_test(6, X_train, X_val, X_test) #y3
    X_train, X_val, X_test = tirar_train_val_test(1, X_train, X_val, X_test) #x1
    kag = submit_kaggle(teste)
    kag = tirar_variavel(6, kag) #y3
    kag = tirar_variavel(1, kag) #x1
    regressao_polinomial(X_train[0:10000], y_train[0:10000], X_val, y_val, X_test, y_test, kag, RidgeCV(alphas=np.logspace(-3, 3, 20)), 14, 'reduced_polynomial_submission')

def task_3_4():
    dados_1 = arranjar_data(dados, n)
    X_train,X_val,X_test,y_train,y_val,y_test = separar(dados_1)
    kag = submit_kaggle(teste)
    X_train = adic_variaveis(X_train)
    X_val = adic_variaveis(X_val)
    X_test = adic_variaveis(X_test)
    kag = adic_variaveis(kag)
    regressao_polinomial(X_train[0:5000], y_train[0:5000], X_val, y_val, X_test, y_test, kag, RidgeCV(alphas=np.logspace(-3, 3, 20)), 10, 'augmented_polynomial_submission')

def task_4_2():
    

    kag  = submit_kaggle(teste)
    dados_1 = arranjar_data(dados, n)
    X_train,X_val,X_test,y_train,y_val,y_test = separar(dados_1)
    
    X_train = adic_variaveis(X_train)
    X_val = adic_variaveis(X_val)
    X_test = adic_variaveis(X_test)
    kag = adic_variaveis(kag)
    
    X_train, X_val, X_test = tirar_train_val_test(6, X_train, X_val, X_test) #y3
    X_train, X_val, X_test = tirar_train_val_test(1, X_train, X_val, X_test) #x1
    kag = tirar_variavel(6, kag)
    kag = tirar_variavel(1, kag)
    
    best_knn_regression(X_train, y_train, X_val, y_val, X_test, y_test, kag, k=4, nome_csv="knn_submission")
task_4_2()