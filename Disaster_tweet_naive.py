# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 21:53:14 2026

@author: Admin
"""

#######################################################################
#BUSINESS UNDERSTANDING
#####################################################################
#The disaster_tweets.csv dataset is a Natural Language Processing (NLP) dataset containing tweets posted by users on Twitter (now X). It is used to identify whether a tweet is related to a real disaster or not.

#The dataset contains text messages describing different situations, such as earthquakes, floods, fires, accidents, storms, and other emergency events.

#Business Problem:

#During natural disasters such as earthquakes, floods, fires, hurricanes, and other emergencies, people share information through social media platforms. However, manually monitoring thousands of tweets is time-consuming.


#Objectives
#To build a machine learning classification model that accurately identifies disaster-related tweets and distinguishes them from non-disaster-related tweets that shared on social media.

# Business Objectives
#1. Identify disaster-related information from social media posts.
#2. Classify tweets into disaster and non-disaster categories.
#3. Reduce the time required for manual monitoring of social media.

# Business Success Criteria
#1. High classification performance in identifying disaster-related tweets.
#2. High recall to reduce the number of actual disaster tweets missed by the model.
#3. Good precision to reduce false disaster alerts.
#4. Good F1-score to balance precision and recall.
#5. Ability to classify previously unseen tweets accurately.

###################################################################
#DATA UNDERSTANDING
####################################################
# Feature     | Description                         | Data Type | Relevance
# ----------------------------------------------------------------------------
# id          | Unique ID of each tweet              | Integer   | Identifier
# keyword     | Keyword related to the tweet         | Object    | Important
# location    | Location related to the tweet        | Object    | Important
# text        | Actual content of the tweet          | Object    | Highly Important
# target      | Disaster or Non-Disaster indicator    | Integer   | Target Variable
# ----------------------------------------------------------------------------
# Target Variable:
# target = 0 : Non-Disaster
# target = 1 : Disaster
# Independent Variables: keyword, location, text
# Dependent Variable: target
# Problem Type:  Supervised Machine Learning
# Machine Learning Task: Binary Classification
#############################################################################

#Load Library Files

import pandas as pd

df=pd.read_csv('Disaster_tweets_NB.csv')
df.head()
df.shape  #(7613,5)
df.isnull().sum()
#there are null values present in keyword and location features

df.info()  #dtypes: int64(2), str(3)
df.describe()
#dataset has only two numeric values from thay one is  id which is identifier so we need to drop it. escond one is target variable.

#As dataset has no numerical columns so  we are not checking outliers,skeeness and variance of the features.
import seaborn as sns
import matplotlib.pyplot as plt

#check data Imbalance
sns.countplot(data=df,x='target')
plt.show()
#dataset is imbalanced
df['target'].value_counts()
'''#target
0    4342
1    3271'''
#######################################################################################
#Data Preprocessing
###################################################################################

df.drop(columns='id',inplace=True)


#Fill Missing values
df['keyword'] = df['keyword'].fillna('')
df['location'] = df['location'].fillna('')
df['text'] = df['text'].fillna('')

# Combine text features
df['combined_text'] = (df['keyword'] + ' ' +
                       df['location'] + ' ' +
                       df['text'])

#Drop duplicate values 
df.drop_duplicates(inplace=True)
print("After removal of Duplicates:",df.shape)  #7561,5
#there were duplcate values present in dataset. previous shape was (7613,5)

#Tf-idf
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

tf_idf=TfidfVectorizer(ngram_range=(1,2),min_df=2,
    max_features=10000,
    stop_words='english')

#Train,test and split
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
x=tf_idf.fit_transform(df['combined_text'])

y=df['target']

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42,stratify=y)

#Train the model
nm=MultinomialNB()
nm.fit(x_train,y_train)

y_pred_test=nm.predict(x_test)
y_pred_train=nm.predict(x_train)
#Model accuracy(Test Data)
print("Accuracy(Test):\n",accuracy_score(y_test,y_pred_test))
print("Confusion Matrix:\,",confusion_matrix(y_test,y_pred_test))
print("Classification Report:\n",classification_report(y_test,y_pred_test))

#Model accuracy(Train Data)
print("Accuracy(Train):\n",accuracy_score(y_train,y_pred_train))
print("Confusion Matrix:\,",confusion_matrix(y_train,y_pred_train))
print("Classification Report:\n",classification_report(y_train,y_pred_train))

#hyperparameter Tuning
from sklearn.model_selection import GridSearchCV
grid = GridSearchCV(nm,nm_alpha= [0.1, 0.25, 0.5, 1.0],scoring="f1", cv=5)
grid.fit(x_train,y_train)
print("Best alpha:", grid.best_params_, "Best F1:", grid.best_score_)
y_test_pred=grid.predict(x_test)
y_train_pred=grid.predict(x_train)

#Model accuracy(Test Data)
print("Accuracy(Test):\n",accuracy_score(y_test,y_pred_test))
print("Confusion Matrix:\,",confusion_matrix(y_test,y_pred_test))
print("Classification Report:\n",classification_report(y_test,y_pred_test))

#Model accuracy(Train Data)
print("Accuracy(Train):\n",accuracy_score(y_train,y_pred_train))
print("Confusion Matrix:\,",confusion_matrix(y_train,y_pred_train))
print("Classification Report:\n",classification_report(y_train,y_pred_train))





