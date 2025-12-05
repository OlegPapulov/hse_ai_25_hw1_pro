import numpy as np
import re
import pandas as pd

def r2_score_from_scratch(target, predict):
  # https://en.wikipedia.org/wiki/Coefficient_of_determination

  # cчитаем сумму квадрата остатков по предикту - т.е. ошибку
  res_pred = np.sum(np.power(target-predict, 2))

  # cчитаем сумму квадрата остатков по константе - среднему значению таргета
  res_mean = np.sum(np.power(target-target.mean(), 2))

  # считаем коэффициент детерминации
  r2 = 1 - res_pred / res_mean

  return r2


def adjusted_r2_score_from_scratch(target, predict, cols_used=None):
  # https://en.wikipedia.org/wiki/Coefficient_of_determination

  # считаем r2
  r2 = r2_score_from_scratch(target, predict)

  # вычисляем степени свободы
  sample_size_constant = target.shape[0]-1
  sample_size_predict = target.shape[0]-1-len(cols_used)

  # объединяем
  r2_adj = 1 - (1-r2) * sample_size_constant/sample_size_predict

  return r2_adj

def comprehensive_torque_parser(series):
    """
    Комплексный парсер для всех форматов - написано при помощи Deepseek
    """
    # Результаты
    torque_nm = []
    rpm_values = []

    for value in series:
        if pd.isna(value):
            torque_nm.append(np.nan)
            rpm_values.append(np.nan)
            continue

        # Приводим к нижнему регистру
        text = str(value).lower()

        # Удаляем мешающие символы
        text = re.sub(r'[\(\),]', '', text)
        text = re.sub(r'\s+', ' ', text)

        # Извлекаем все числа
        numbers = re.findall(r'[\d\.]+', text)

        # Момент (первое число)
        if numbers:
            torque = float(numbers[0])

            # Конвертируем единицы
            if 'kgm' in text or 'kg' in text:
                torque = torque * 9.80665

            torque_nm.append(round(torque, 2))

            # Обороты (ищем второе число или число перед rpm)
            if len(numbers) > 1:
                rpm = float(numbers[1])
            else:
                # Пытаемся найти число рядом с rpm
                rpm_match = re.search(r'(\d+)\s*rpm', text)
                rpm = float(rpm_match.group(1)) if rpm_match else np.nan

            rpm_values.append(rpm if pd.isna(rpm) else int(rpm))
        else:
            torque_nm.append(np.nan)
            rpm_values.append(np.nan)
    return torque_nm, rpm_values


def process_df(X):
  X = X.copy()

  X['mileage'] = X['mileage'].apply(lambda x: x.split()[0] if ' ' in str(x) else x).astype('float64')
  X['engine'] = X['engine'].apply(lambda x: x.split()[0] if ' ' in str(x) else x).astype('float64')
  X['max_power'] = X['max_power'].apply(lambda x: x.split()[0] if ' ' in str(x) else x)
  X['max_power'] = X['max_power'].apply(lambda x: None if x == 'bhp' else x).astype('float64')

  torque_nm, rpm_values = comprehensive_torque_parser(X['torque'])

  X['torque'] = torque_nm
  X['max_torque_rpm'] = rpm_values


  X['km_per_year'] = X['km_driven'] / (X['year'].max()-X['year']+1)
  X['power_per_litre'] = X['max_power'] / X['engine']
  X['year'] = np.sqrt(X['year'].max()-X['year'] + 1)

  top_10_brands = X['name'].apply(lambda x: x.split()[0]).value_counts(normalize=True).cumsum()[:10].index.tolist()
  X['name'] = X['name'].apply(lambda x: x.split()[0] if x.split()[0] in top_10_brands else 'Rare')

  original_cols = X.columns.tolist()

  for col in original_cols:
      if X[col].dtype != 'O':

        X[col+'_is_above_median'] = (X[col] > X[col].median()).astype('int64')
        X[col+'_is_above_average'] = (X[col] > X[col].mean()).astype('int64')

        lb = np.percentile(X[col], q=25)
        ub = np.percentile(X[col], q=75)
        X[col+'is_outlier'] = (X[col] > 1.5*(ub-lb) + ub).astype('int64') + (X[col] < lb - 1.5*(ub-lb) ).astype('int64')

        X[col+'is_mode'] = (X[col] == X[col].value_counts(dropna=False).index[0]).astype('int64')

        X[col+'_is_na'] = X[col].isna().astype('int64')

  for col in original_cols:
    if X[col].dtype != 'O':
      fill_value = X[col].median()
      X[col] = X[col].fillna(fill_value)

  X['seats'] = X['seats'].astype('int64')

  cat_cols = X.select_dtypes(include='object').columns.tolist()+['seats']

  X = pd.get_dummies(X, columns=cat_cols)
  # X_train_cat = X_train_cat.drop(columns=cat_cols)
  X = X.astype('float64')

  X = X.loc[:, [i for i in X.columns if X[i].nunique() != 1]]

  X['mileage_per_engine'] = X['engine']/(X['mileage']+1)


  return X

def business_metrics(y_true, y_pred):
    # Доля отклонений прогноза больше 10% от таргета
    return np.where(np.abs(1-y_pred/y_true ) > 0.1, 0, 1).sum().item() / y_true.shape[0]
