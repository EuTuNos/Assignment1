#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Converted from Jupyter Notebook: notebook.ipynb
Conversion Date: 2025-10-13T15:09:40.921Z
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import PolynomialFeatures
import random
from sklearn.linear_model import LassoCV
from sklearn.model_selection import KFold
from sklearn.linear_model import RidgeCV
import seaborn as sns
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neighbors import NearestNeighbors
import psutil

import time

#definir uma trajétória para acessar os dados
path_to_file_1 = 'C:/Users/ferre/OneDrive/Desktop/mlNOVA/X_train.csv'

path_to_file_2 = 'C:/Users/ferre/OneDrive/Desktop/mlNOVA/X_test.csv'

# Carrega o ficheiro para um dataframe, através da trajetória
dados = pd.read_csv(path_to_file_1, thousands=',', index_col=13,parse_dates=True)

teste = pd.read_csv(path_to_file_2, thousands=',', index_col=0,parse_dates=True)

# Aqui defenimos o n, para ser o numero de trajetórias existentes, antes de qualquer alteração no dataframe
n = int(len(dados)/257)


def arranjar_data(data, n):
    #dividir os dados
    data1=data.drop(["v_x_1","v_y_1","v_x_2","v_y_2","v_x_3","v_y_3"],axis=1)
    data2=np.array_split(data1.to_numpy(), n)
    #ver soma por linhas, para procurar linhas só de zeros (colisões)
    for i, item in enumerate(data2):
        soma = np.sum(abs(item), axis=1)
        for j, (a, b) in enumerate(zip(soma, soma[1:])):
            if a == b == 0:
                data2[i] = item[:j+1] #retira a partir do índice j+1, da segunda linha de zeros
                break 

    pos_inic = []
    ind = []
    #retirar posições iniciais iguais
    for k in range(n):
        if not any(np.array_equal(data2[k][0], x) for x in pos_inic):
            pos_inic.append(data2[k][0])
        else:
            ind.append(k)

    #retirar da ultima posição inicial igual para a primeira, para não ocorrerem erros de index trocarem
    for i in range(len(ind)-1, -1, -1):
                del data2[ind[i]]
    data2 = np.array([exp for i,exp in enumerate(data2)], dtype=object)
    return data2

#Como a função anterior nos devolve um array, preferimos criar este função, para podermos ter uma melhor visualização dos nossos dados
def recriar_df(dados):
    # junta todas as trajetórias num único array
    dados_2 = np.vstack(dados)

    # recria o DataFrame com os nomes de colunas originais (menos as que removeste)
    cols = ["x_1","y_1", "x_2", "y_2", "x_3", "y_3", "t"]
    Posicao_tratada = pd.DataFrame(dados_2, columns=cols)
    Posicao_tratada

#Código fornecido pela professora para darmos plot a uma trajetória. Facilita a visualização, e entendimento do problema
def plot_trajetórias(Posicao_tratada):
    #Informações adicionais sobre algumas Trajetórias
    idx = np.hstack((0, Posicao_tratada[Posicao_tratada.t == 10].index.values+1))
    idx.shape, Posicao_tratada.t.min(), Posicao_tratada.t.max()

    # Mostrar uma trajetória aleatória
    k = np.random.randint(idx.shape[0])
    print("Trajetória número", k,":")

    pltidx = range(idx[k], 257+ idx[k])
    pltsquare = idx[k]

    plt.plot(Posicao_tratada.x_1[pltidx], Posicao_tratada.y_1[pltidx])
    plt.plot(Posicao_tratada.x_2[pltidx], Posicao_tratada.y_2[pltidx])
    plt.plot(Posicao_tratada.x_3[pltidx], Posicao_tratada.y_3[pltidx])
    
    plt.plot(Posicao_tratada.x_1[pltsquare], Posicao_tratada.y_1[pltsquare], "s")
    plt.plot(Posicao_tratada.x_2[pltsquare], Posicao_tratada.y_2[pltsquare], "s")

    plt.plot(Posicao_tratada.x_3[pltsquare], Posicao_tratada.y_3[pltsquare], "s")


#Função para submição no kaggle, basicamente apenas torna os dados de teste, num array
def submit_kaggle(teste):
    kag = np.array(teste)
    return kag

#Função exemplo, tb fornecida pela professora, para vermos a frequencia absoluta de uma variável específica
def hist(Posicao_tratada):
    #Teste da variável x_1
    lower = np.percentile(Posicao_tratada["x_1"], 1)   # 1º percentil
    upper = np.percentile(Posicao_tratada["x_1"], 99)  # 99º percentil
    plt.hist(Posicao_tratada["x_1"], bins = 1000, range=( -2, upper))
    plt.xlabel('x_1')
    plt.ylabel('Frequência')
    plt.title('Histograma de x_1')


#Esta função, dividira os nossos dados, em Inicio e Fim
def gerar_inicio_fim(Data):
    #Para não alterarmos o Data original
    Inicio=Data.copy() 
    for i,traj in enumerate(Inicio):
            nova_traj=traj.copy()
            nova_traj[:,1:]=nova_traj[0,1:]
            Inicio[i]=nova_traj
    Inicio=np.concatenate(Inicio)
    #O Inicio(X), será então um dataframe, onde a variável tempo, muda ao longo das trajetórias, no entanto, as variáveis restantes, tomarão apenas os valores iniciais da trajetória
    Final=np.concatenate(Data)
    Final=Final[:,1:]
    #Por outro lado, Final(Y) será o contrário, não existirá variável tempo, no entanto as variáveis restantes, tomam os valores que tinham antes.
    
    Inicio,Final = shuffle(Inicio, Final)
    # Assim, acabamos por dividir os dados, em Uma parte, onde temos as posições iniciais, e outra que será como teste, para a previsão dos valores preditados
    return Inicio,Final


#Agora com esta função, dividimos os dados todos, em dados para treino, teste e validação
def separar(dataset):
    train_data,testdata=train_test_split(dataset,test_size=0.2, random_state=7)#80% dos dados vão para treino
    val_data,test_data=train_test_split(testdata,test_size=0.5, random_state=7)#Os 20 restantes, vão 10%para validação, e 10% para teste

#Esses mesmos depois serão divididos em X,Y(Inicio, Fim)
    X_train,y_train=gerar_inicio_fim(train_data)
    X_val,y_val=gerar_inicio_fim(val_data)
    X_test,y_test=gerar_inicio_fim(test_data)
    
    print("train len", len(X_train), len(y_train))
    print("val len", len(X_val), len(y_val))
    print("test len", len(X_test), len(y_test))
    
    return X_train,X_val,X_test,y_train,y_val,y_test

# Escolha adaptativa do tamanho da sample baseando-se em memória disponível
def sample_mem(X_train, fracao_max_mem: float = 0.1):
    #retorna um pedaço de X_train que caiba numa fração da ram disponível. Tem como default 10%
    
    #analisa os bytes disponíveis para processar
    bytes_disponiveis = psutil.virtual_memory().available
    max_bytes = bytes_disponiveis * fracao_max_mem
    bytes_por_linha = X_train[0].nbytes
    max_linhas = int(max_bytes / bytes_por_linha)
    #define o tamanho do sample
    tamanho_sample = min(len(X_train), max_linhas, 10_000)
    #cria um array de posições random entre 0 e len(X_train) com dimensão = tamanho_sample
    tam = np.sort(np.random.choice(len(X_train), tamanho_sample, replace=False))
    return tam
#Função que devolve o RMSE
def func_rmse(y, y_pred):
    rmse = np.sqrt(mean_squared_error(y,y_pred))
    return rmse

#Função para criar csv com os resultados dos nossos futuros modelos
def pred_teste(mod, nome_csv):
    df = pd.DataFrame(mod, columns=['x_1','y_1','x_2','y_2','x_3','y_3'])
    df.insert(0,'Id',range(0,len(df)))
    df.to_csv(nome_csv, index=False, header=True, sep=',')

model = make_pipeline(StandardScaler(),LinearRegression())

#Simples modelo de regressão linear
def regressao(X, y, model):
    #O y_pred é previsto pelo modelo
    y_pred = model.predict(X)
    #Fazemos o erro, utilizando o y preditado, com o y verdadeiro
    rmse = func_rmse(y, y_pred)
    return rmse

#Função de regressão Linear principal.
def regressao_linear(X_train, y_train, X_val, y_val, X_test, y_test, kag, resultados = False):
    model = make_pipeline(StandardScaler(),LinearRegression())
    model.fit(X_train, y_train) #ajusta o modelo, treinando-o
    train_rmse = regressao(X_train, y_train, model)#erro de treino
    val_rmse = regressao(X_val, y_val, model)#erro de validação
    test_rmse = regressao(X_test, y_test, model)#erro de teste
    print(train_rmse)
    print(val_rmse)
    print(test_rmse)
    if resultados: #Ao fazer isto, apenas usamos a função pred se necessário
        pred_teste(model.predict(kag), 'baseline-model')

#Função dada pela professora, para visualização da efetividade das nossas previsões
def plot_y_yhat(y_test,y_pred, plot_title = "plot"):
    labels = ['x_1','y_1','x_2','y_2','x_3','y_3']
    MAX = 500
    if len(y_test) > MAX:
        idx = np.random.choice(len(y_test),MAX, replace=False)
    else:
        idx = np.arange(len(y_test))
    plt.figure(figsize=(10,10))
    for i in range(6):
        x0 = np.min(y_test[idx,i])
        x1 = np.max(y_test[idx,i])
        plt.subplot(3,2,i+1)
        plt.scatter(y_test[idx,i],y_pred[idx,i])
        plt.xlabel('True '+labels[i])
        plt.ylabel('Predicted '+labels[i])
        plt.plot([x0,x1],[x0,x1],color='red')
        plt.axis('square')
    plt.savefig(plot_title+'.pdf')
    plt.show()

#Dividir os dados analisados na função não linear para facilitar a sua resolução
def blocos(X, model, size):
    #size=256
    y_bloc = []
    for i in range(0, len(X), size):
        x_bloc = X[i:i + size]
        #adiciona a previsão à lista de tamanho 256
        y_bloc.append(model.predict(x_bloc))
        
        #return um array criado através da lista y_bloc
    return np.concatenate(y_bloc, axis=0)

#Analisar o melhor grau para o polinómio
def validate_poly_regression(X_train, y_train, X_val, y_val, regressor, degrees):

    melhor_rmse = float('inf')
    melhor_grau = 0
    melhor_modelo = None

    #cria o ciclo que gera os modelos onde testa todos os modelos desde 1 até máximo grau definido
    for g in degrees:
        polinomial_regr = make_pipeline(PolynomialFeatures(g), StandardScaler(), regressor or LinearRegression())

        polinomial_regr.fit(X_train, y_train)
        
        #partir os valores da previsão treino em blocos de 256 para melhorar o seu processamento
        y_train_pred = blocos(X_train, polinomial_regr,256)
        #partir os valores da previsão em blocos de 256 para melhorar o seu proessamento 
        y_val_pred = blocos(X_val, polinomial_regr,256)

        rmse_train = func_rmse(y_train, y_train_pred)
        rmse_val = func_rmse(y_val, y_val_pred)

        n_output_features = polinomial_regr.named_steps['polynomialfeatures'].n_output_features_
        print(f"Grau {g} → Features: {n_output_features}, RMSE(val): {rmse_val:.4f}, RMSE(train): {rmse_train:.4f}")

        if rmse_val < melhor_rmse:
            melhor_rmse, melhor_grau, melhor_modelo = rmse_val, g, polinomial_regr

    return melhor_rmse, melhor_grau, melhor_modelo

#Plot à distribuição dos melhores graus
def plot_melhores_graus(graus):
    plt.hist(graus, bins=np.arange(1, max(graus) + 2) - 0.5,
             color='skyblue', edgecolor='black', alpha=0.8)
    plt.xticks(graus)
    plt.xlabel("Grau Polinomial")
    plt.ylabel("Frequência")
    plt.title("Distribuição dos Melhores Graus")
    plt.grid(axis='y', alpha=0.5)
    plt.show()

#Corre 10 vezes para ter a lista com os melhores graus
def distribuição_graus(regressor, degrees, dados, n, tam):
    graus_s = []

    for i in range(10):
        X_train, X_val, X_test, y_train, y_val, y_test =  separar(arranjar_data(dados,n))
        
        X_train_sample, y_train_sample = X_train[tam], y_train[tam]
        melhor_grau = validate_poly_regression(X_train_sample, y_train_sample, X_val, y_val,regressor, degrees)[1]
        
        #adiciona o melhor grau à lista grau_s
        graus_s.append(melhor_grau)

    plot_melhores_graus(graus_s)

#faz a regressão polinomial apenas de um grau
def regressao_polinomial(X_train, y_train, X_val, y_val, X_test, y_test, kag, regressor, degrees, nome_csv):
    
    #cria o modelo 
    model = make_pipeline(PolynomialFeatures(degrees), StandardScaler(), regressor)
    model.fit(X_train, y_train)

    #processa o modelo em blocos de 2^8 = 256 para melhorar a eficiência do processo
    y_train_pred = blocos(X_train, model, 256)
    y_val_pred = blocos(X_val, model, 256)
    y_test_pred = blocos(X_test, model, 256)

    train_rmse = func_rmse(y_train, y_train_pred)
    val_rmse = func_rmse(y_val, y_val_pred)
    test_rmse = func_rmse(y_test, y_test_pred)

    print(f"Train RMSE: {train_rmse:.4f}")
    print(f"Val RMSE:   {val_rmse:.4f}")
    print(f"Test RMSE:  {test_rmse:.4f}")

    plot_y_yhat(y_train, y_train_pred, "Train Polinomial")
    plot_y_yhat(y_val, y_val_pred, "Val Polinomial")
    plot_y_yhat(y_test, y_test_pred, "Test Polinomial")
    
    pred_teste(blocos(kag, model, 256), nome_csv)

#Função usada para tirar uma variável
def tirar_variavel(variavel, X):
    X1 = np.delete(X, variavel, axis=1)
    return X1
#Função mais efetiva para retirar variáveis do treino, validação, e teste
def tirar_train_val_test(variavel, X1, X2, X3):
    X1 = tirar_variavel(variavel, X1)
    X2 = tirar_variavel(variavel, X2)
    X3 = tirar_variavel(variavel, X3)
    return X1, X2, X3

#Função para analisar a correlação das variáveis
def ver_correlacao_1(dados_1):
    #cria o dataframe
    df = pd.DataFrame(np.concatenate(dados_1), columns = ['t','x_1','y_1','x_2','y_2','x_3','y_3'])
    
    corr = df.corr()#aplica a correlação ás variáveis do dataframe
    
    sns.heatmap(corr, annot=True)

#iremos remover y3 e x1


def adic_variaveis(dados, df = False):
    
    
    dados1 = pd.DataFrame(dados, columns=['t', 'x_1', 'y_1', 'x_2', 'y_2', 'x_3', 'y_3'])

##############################################

#Algumas das variáveis relativas ao tempo que testamos e vimos que não eram ótimas

##############################################


    #dados1["t_quadrado"] = dados1["t"] ** 2
    #dados1["t_raiz"] = dados1["t"] ** 0.5
    #dados1["t_inv"] = np.where(dados1["t"] == 0, 0, 1 / dados1["t"])

#forma mais rápida de acessar ás colunas desejadas
    x1,y1,x2,y2,x3,y3=dados1["x_1"],dados1["y_1"],dados1["x_2"],dados1["y_2"],dados1["x_3"],dados1["y_3"]

##############################################

#Algumas das variáveis relativas ás posições que testamos e vimos que não eram ótimas

##############################################


    #dados1["d12"]= ((x1-x2)**2+(y1-y2)**2)**0.5
    #dados1["d23"]= ((x2-x3)**2+(y2-y3)**2)**0.5
    #dados1["d13"]= ((x1-x3)**2+(y1-y3)**2)**0.5
    #dados1["1/d12"] = np.where(dados1["d12"] == 0, 0, 1 / dados1["d12"])
    #dados1["1/d23"] = np.where(dados1["d23"] == 0, 0, 1 / dados1["d23"])
    #dados1["1/d13"] = np.where(dados1["d13"] == 0, 0, 1 / dados1["d13"])

    dados1["d10"]= ((x1)**2+(y1)**2)**0.5
    
    dados1["d20"]= ((x2)**2+(y2)**2)**0.5
    
    dados1["d30"]= ((x3)**2+(y3)**2)**0.5
    
    if df: #Novamente uma forma de distinguirmos, se queremos o resultado em dataframe para melhor visualização ou não
        return dados1
    else:
        return dados1.to_numpy()
    
#Função para analisar a correlação das variáveis
def ver_correlacao_2(X_train):
    #cria o dataframe
    df = adic_variaveis(X_train, df = True)
    
    corr = df.corr() #aplica a correlação ás variáveis do dataframe
    
    #Aumenta o tamanho da figura
    plt.figure(figsize=(14, 10))
    sns.heatmap(corr, annot=True)

#Função que validará o nosso modelo knn, e dará muitas informações úteis sobre o mesmo
def validate_knn_regression(X_train, X_val, y_train, y_val,X_test, y_test, k = range(1,15)):
    
    train_times=[] #Criamos a lista onde armazenaremos os tempos de treino
    inference_times=[] #Criamos a lista onde armazenaremos os tempos de inferência
    RMSE = [] #Criamos a lista onde armazenaremos os erros de cada rmse 
    for neighbor in k: #ciclo for para correr o modelo, para cada valor de k vizinhos
    
        knn=KNeighborsRegressor(n_neighbors=neighbor, weights="distance") #função do modelo

        start_train=time.time() #iniciar o tempo de treino
        knn.fit(X_train, y_train) #Treinar o modelo
        end_train=time.time() #terminar o tempo de treino
        train_times.append(end_train - start_train) #adiciona o tempo na lista

        start_inference=time.time() #Iniciar o tempo de inferência
        y_val_pred=knn.predict(X_val) #Fazer a predição de de y_val
        end_inference=time.time() #terminar o tempo de inferência
        inference_times.append(end_inference-start_inference) #adiciona o tempo na lista

        rmse_val=np.sqrt(mean_squared_error(y_val,y_val_pred)) #faz o erro de validação
        RMSE.append(rmse_val) #adiciona o rmse na lista
    
    best_rmse = float("inf") #concideramos inicialmente o melhor erro como infinito
    best_k=0 #iniciamos o a variável soma do melhor valor de k vizinho

    #Função básica para dar plot dos erros de validação por cada k vizinho
    plt.figure(figsize=(8, 5))
    plt.plot(k, RMSE, marker='o', color='tab:green', label='Erro (RMSE)')
    plt.xlabel('Número de vizinhos (k)')
    plt.ylabel('Erro (RMSE)')
    plt.title('Erro de validação em função de k')
    plt.legend()
    plt.grid(True, linestyle='-', alpha=0.6)
    plt.tight_layout()
    plt.show()

    for i in range(len(RMSE)): #iniciamos ciclo for no tamanho da lista rmse
        if RMSE[i] < best_rmse: #se o valor encontrado for menor que o estabelecido anteriormente
            best_rmse=RMSE[i] #o mesmo passa a ser o melhor valor
            best_k= i+1 # o melhor k, será então o correspondente a esse valor, somamos um, devido á indexação da lista
    print(best_k,train_times,inference_times,best_rmse)
    
    return best_k,train_times,inference_times,best_rmse

#Esta função apenas correrá e usará o modelo para fazer a precisãoo das melhores circunstâncias
def best_knn_regression(X_train, y_train, X_val, y_val, X_test, y_test,kag, k,nome_csv):
    knn=KNeighborsRegressor(n_neighbors=k, weights="distance") #função do modelo
    knn.fit(X_train, y_train) #treino de modelo

    y_train_pred = knn.predict(X_train) #predição do y treino
    y_val_pred = knn.predict(X_val) #predição do y validação
    y_test_pred = knn.predict(X_test)# predição do y teste
    
    train_rmse = func_rmse(y_train, y_train_pred) #erro de treino
    val_rmse = func_rmse(y_val, y_val_pred) #erro de validação
    test_rmse = func_rmse(y_test, y_test_pred) #erro de teste

    print(f"Train RMSE: {train_rmse:.4f}")
    print(f"Val RMSE:   {val_rmse:.4f}")
    print(f"Test RMSE:  {test_rmse:.4f}")

    pred_teste(knn.predict(kag), nome_csv)