# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 10:08:04 2026

@author: Admin
"""

import pandas as pd
df=pd.read_csv('movies_classification.csv')
df.head()
df.columns
df.dtypes
#there are two columns of object type
df=pd.get_dummies(df,columns=['3D_available','Genre'],drop_first=True)
################################
#assign input and output
predictors=df.loc[:,df.columns!='Start_Tech_Oscar']
target=df['Start_Tech_Oscar']

#################################################
#train_test_split

from sklearn.model_selection import train_test_split

X_train,X_test,y_train,y_test=train_test_split(predictors,target,test_size=0.2,random_state=0)

from sklearn.ensemble import GradientBoostingClassifier
grand_boost=GradientBoostingClassifier()

grand_boost.fit(X_train,y_train)

#Evaluate Model

from sklearn.metrics import accuracy_score,confusion_matrix

pred1=grand_boost.predict(X_test)
print("Accuracy:\n",accuracy_score(y_test,pred1))
print("Confusion_matrix:\n",confusion_matrix(y_test,pred1))

#Evaluation on training data
pred2=grand_boost.predict(X_train)
print("Accuracy:\n",accuracy_score(y_train,pred2))
print("Confusion_matrix:\n",confusion_matrix(y_train,pred2))
'''
Accuracy(Test):
 0.5784313725490197
Confusion_matrix:
 [[25 19]
 [24 34]]
Accuracy(Train):
 0.9925742574257426
Confusion_matrix:
 [[185   1]
 [  2 216]]'''

#Model is overfitted as acc(train)>acc(Test)
#Hyoer parameter Tunning
grand_boost1=GradientBoostingClassifier(learning_rate=0.02,n_estimators=5000,max_depth=1)

'''
learning_rate=0.02
Controls how much each new tree contributes to the overall prediction.
Lower value → slower learning, but potentially better accuracy.
Works well with larger n_estimators.
n_estimators=5000
Number of boosting rounds (or trees).
Since learning_rate is small, more trees are needed to fit the data.
max_depth=1
Each tree is a shallow tree (decision stump).
Learns only simple rules (1 split per tree).
This helps the model learn gradually and avoid overfitting.


'''
grand_boost1.fit(X_train,y_train)
'''
Trains the gradient boosting classifier on the features and target.
each tree is built sequentially to correct the errors of the previous model.
after 5000 trees, you will get the final boosted model.

'''
#############################################
pred3=grand_boost1.predict(X_test)
accuracy_score(y_test,pred3)
confusion_matrix(y_test,pred3)
'''
accuracy_score(y_test,pred3)
Out[30]: 0.6176470588235294

confusion_matrix(y_test,pred3)
Out[31]: 
array([[26, 18],
       [21, 37]])'''
#####################################
#Evaluation on train data
pred4=grand_boost1.predict(X_train)
accuracy_score(y_train,pred4)
confusion_matrix(y_train,pred4)
'''
array([[164,  22],
       [ 23, 195]])

accuracy_score(y_train,pred4)
Out[33]: 0.8886138613861386
'''
############################################

