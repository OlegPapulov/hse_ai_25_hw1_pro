from ast import Return
from typing import Any
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import random
import seaborn as sns
# from ydata_profiling import ProfileReport
import joblib

from sklearn.metrics import r2_score, mean_squared_error as MSE

import streamlit as st

from utils import (r2_score_from_scratch
, adjusted_r2_score_from_scratch
, process_df
, business_metrics
)

random.seed(42)
np.random.seed(42)

import warnings
warnings.filterwarnings("ignore")

import re

@st.cache_resource
def load_model():
    with open("./models/models.pkl", "rb") as f:
        model = joblib.load(f)["Lasso with own preprocessing"]
    return model

@st.cache_data
def load_data():
    return (pd.read_csv("./data/cars_train.csv")
    , pd.read_csv("./data/cars_test.csv") )


# Загружаем модель
try:
    model = load_model()
except Exception as e:
    st.error(f"Ошибка загрузки модели: {e}")
    st.stop()

# Загружаем данные
try:
    df_train, df_test = load_data()
except Exception as e:
    st.error(f"Ошибка загрузки данных: {e}")
    st.stop()




X_train = df_train.drop(columns=["selling_price"])
X_train = process_df(X_train)
y_train = df_train.loc[X_train.index, "selling_price"]


X_test = df_test.drop(columns=["selling_price"])
X_test = process_df(X_test)
y_test = df_test.loc[X_test.index, "selling_price"]

for col in X_train.columns:
  if col not in X_test.columns:
    X_test[col] = 0

X_train["body_type"] = 1
X_train["body_type"] = X_train.apply(lambda row: 0 if row["seats_2"] \
                          else 1 if (row["seats_4"] + row["seats_5"] + row["seats_6"])>1 \
                          else 2, axis=1)

X_test["body_type"] = 1
X_test["body_type"] = X_test.apply(lambda row: 0 if row["seats_2"] \
                          else 1 if (row["seats_4"] + row["seats_5"] + row["seats_6"])>1 \
                          else 2, axis=1)

X_test = X_test[X_train.columns]

X_train = X_train.reset_index(drop=True)
y_train = y_train.reset_index(drop=True)
X_test = X_test.reset_index(drop=True)
y_test = y_test.reset_index(drop=True)

st.title("Предсказание цен на автомобили после feature engineering")
st.header("EDA")

# st.subheader("ydata_profiling")
# profile = ProfileReport(df_train)
# profile

st.write("Pd.describe()")
st.write(X_train.describe())

st.subheader("Корреляционная матрица")
fig, ax = plt.subplots(figsize=(16, 9))
new_columns = [i for i in X_train.columns if "_is_above_median" in i or "_is_above_average" in i or "is_outlier" in i or "is_mode" in i or "_is_na" in i or "seats_" in i or "name_" in i]
new_columns += [i for i in X_train.columns if X_train[col].nunique() == 2]
new_columns += [i for i in X_train.columns if "transmission" in i or "owner" in i or "seller" in i or "fuel" in i or "body_type" in i]

corr = X_train.drop(columns=list(set(new_columns))).corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", ax=ax)
st.pyplot(fig)

st.subheader("Распределение целевой переменной")
fig, ax = plt.subplots(figsize=(16,9))
sns.kdeplot(df_train["selling_price"], ax=ax, label="train")
sns.kdeplot(df_test["selling_price"], ax=ax, label="test")
ax.set_xlabel("Цена автомобиля")
ax.set_ylabel("Плотность")
ax.legend()
st.pyplot(fig)


y_pred = model.predict(X_test)*1000


st.header("Прогноз модели на тестовых данных")
st.subheader("Метрики")
st.write("Примененная модель: Lasso")
st.write(f"Количество признаков: {X_train.shape[1]}")
zero_features = np.sum(np.where(model.coef_ == 0, 1, 0))
st.write(f"Количество признаков, равных нулю: {zero_features}")
st.write(f"Доля признаков, равных нулю: {(zero_features*100/X_train.shape[1]).round(2)}%")
st.write(f"RMSE: {round(MSE(y_test, y_pred)**(1/2), 2)}")
st.write(f"R2: {round(r2_score(y_test, y_pred), 2)}")
st.write(f"Adjusted R2: {round(adjusted_r2_score_from_scratch(y_test, y_pred, cols_used=X_train.columns), 2)}")
st.write(f"Доля отклонений прогноза больше 10% от таргета: {round(100*business_metrics(y_test, y_pred), 2)}%")

coefs = model.coef_
description = X_train.columns
sorted_idx = np.argsort(coefs)[::-1]

st.subheader("Важность признаков")
fig, ax = plt.subplots(figsize=(16,9))
ax.bar(description[sorted_idx], coefs[sorted_idx])
ax.tick_params(axis='x', labelrotation=90)
st.pyplot(fig)

st.subheader("График таргета vs прогноза")
fig, ax = plt.subplots(figsize=(16,9))
ax.scatter(y_test, y_pred)
ax.set_xlabel("Таргет")
ax.set_ylabel("Прогноз")
ax.set_xlim([0, max(y_test.max(), y_pred.max())])
ax.set_ylim([0, max(y_test.max(), y_pred.max())])
st.pyplot(fig)

st.subheader("Распределение отклонений в %")
fig, ax = plt.subplots(figsize=(16,9))
sns.kdeplot((1-y_pred/y_test)*100)
ax.set_xlabel("% отклонения прогноза от таргета")
ax.set_ylabel("Плотность")
st.pyplot(fig)