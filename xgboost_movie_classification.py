# -*- coding: utf-8 -*-
"""
Created on Wed Dec 16 09:53:27 2026

@author: Admin
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split,StratifiedKFold,RandomizedSearchCV
import xgboost as xgb
from sklearn.metrics import classification_report,confusion_matrix,accuracy_score
import warnings
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

#Load Data
path='C:\AI_course\Ensemble_Algo\movies_classification.csv'
df=pd.read_csv(path)
df.head()

#Basic Checks
print("Shape:",df.shape)  #(506,19)
print(df.info())  #No null values , dtypes: float64(12), int64(5), str(2)
print("Missing values per columns:\n",df.isnull.sum())
target_col="Start_Tech_Oscar"
print("Target distribution:\n",df[target_col].value_counts())
#Dataset is imbalanced

#Convert categorical columns safely '3D_available,'Genre'

cat_cols=df.select_dtypes(include=['object','category']).columns.tolist()
df=pd.get_dummies(df,columns=cat_cols,drop_first=True)

#Prepare X,y and split
X=df.drop(columns=[target_col])
y=df[target_col].astype(int)

x_train,x_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=0,stratify=y)

#Baseline model


baseline_model=xgb.XGBClassifier(use_label_encoder=False,eval_metric='logloss',random_state=42,n_jobs=-1)

baseline_model.fit(x_train,y_train)
y_pred_baseline=baseline_model.predict(x_test)
print("Baseline Accuracy(Test):\n",accuracy_score(y_test,y_pred_baseline))
print("Classification Report:\n",classification_report(y_test, y_pred_baseline))
print("Confusion Metrics:\n",confusion_matrix(y_test, y_pred_baseline))

#Randomized search for tunung (ref presentation)
param_dist={
    'n_estimators':[100,300,500,800,1200],
    'max_depth':[3,4,5,6,7,9],
    'learning_rate':[0.01,0.03,0.05,0.08,0.1],
    'gama':[0, 0.05, 0.1, 0.2, 0.3],
    'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
    'colsample_bytree':[0.6, 0.7, 0.8, 0.9, 1.0],
    'reg_alpha': [0, 0.001, 0.01, 0.1, 1],
    'reg_lambda': [0.1, 1, 5, 10]
}

xgb_clf = xgb.XGBClassifier(
    eval_metric='logloss',
    random_state=42,
    n_jobs=-1
)
cv = StratifiedKFold(n_splits=5,shuffle=True, random_state=42)

rs = RandomizedSearchCV(
    xgb_clf,
    param_distributions=param_dist,
    n_iter=60,
    scoring='f1',
    n_jobs=1,
    cv=cv,
    random_state=42,
    verbose=2
)
rs.fit(x_train, y_train)

print("Best params:", rs.best_params_)
print("Best CV f1:", rs.best_score_)

best = rs.best_estimator_
y_pred = best.predict(x_test)
print("Tuned Accuaracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))

# 7. Feature importances
plt.figure(figsize=(8,6))

plt.barh(fi['feature'].head(20)[::-1],
         fi['importance'].head(20)[::-1])

plt.xlabel('Importance')
plt.title('Top 20 Feature Importances (XGBoost)')

plt.tight_layout()
plt.show()

#########################

WHY ACCURACY IS STUCK AT 62%
1. All models are converging to the same accuracy
You already tried:
Logistic Regression
Random Forest
XGBoost (default)
XGBoost (tuned)
GridSearch
Randomized Search
CV scores
All these models giving 60–65% is the strongest possible evidence that:
The features simply do not contain enough information to predict the 
target reliably.
Machine learning cannot create signal where none exists.
2. Your dataset is very small
Only 506 rows
After splitting: ~400 train rows
Many categorical variables → converted to many dummy variables
High dimensionality + small dataset = low generalization ability
Small datasets simply do not support high accuracy unless the problem is trivially
separable.
3. Your target variable is extremely noisy
From the dataset:
Start_Tech_Oscar is influenced by:
Critics’ ratings
Technical innovation
Production quality, VFX quality
Real Oscar jury decisions
Industry factors (production house, director reputation)
Historical award patterns
But your dataset does NOT include any of these.
You only have:
Budget
Marketing budget
IMDb rating
Duration
Gross income
A few genre dummies
3D flag

These features do NOT determine whether a film wins a technical Oscar.

So your model is predicting a complex, subjective, external process — 
using incomplete information.

→ Accuracy will naturally saturate at ~60%.
4. Cross-validation accuracy ≈ Test accuracy
This tells us:
There is no overfitting issue
There is no underfitting issue
The dataset simply contains limited predictive signal
This is good science: the model is honest.}