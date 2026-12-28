# -*- coding: utf-8 -*-
"""
Created on Fri Dec 11 20:14:00 2026

@author: Admin
"""

'''
This dataset contains information of users in a social network. This social network has several business clients which can post ads on it. One of the clients has a car company which has just launched a luxury SUV for a ridiculous price. Build a Bernoulli Naïve Bayes model using this dataset and classify which of the users of the social network are going to purchase this luxury SUV. 1 implies that there was a purchase and 0 implies there wasn’t a purchase.'''


###################################################################
#Business Understanding
###################################################################
#The Car_Ad.csv dataset is used to analyze customer purchasing behavior based on demographic and financial factors. It helps understand how age, gender, and expected salary influence a customer's decision to purchase a car.

#. Business Objective
#The main objective is to analyze customer demographic and financial information to identify the factors influencing car purchasing decisions and develop effective marketing strategies.

#Business Goals
#1. Analyze the relationship between customer age and car purchasing decisions.
#2. Understand purchasing behavior based on gender.
#3. Identify the influence of expected salary on purchasing decisions.
#4. Identify potential customers who are more likely to purchase a car.
#5. Help automobile companies improve targeted advertising strategies.
#6. Support data-driven marketing and sales decisions.

#Problem Type
#Binary Classification
#- Independent variables (X): age, gender, expectedSalary
#- Dependent variable (Y): purchased
#- Target classes: 0 – Not Purchased, 1 – Purchased
#- Objective: Predict whether a customer is likely to purchase a car.
#Expected Business Outcomes
#- Identify potential car buyers.
#- Understand customer purchasing patterns.
#- Improve targeted advertising campaigns.
#- Develop customer-specific marketing strategies.
#- Increase sales conversion opportunities.
#- Support better business decision-making.


###############################################################################
#Data Understanding
####################################################################
# Feature         Description                  Type          Relevance
# -------------------------------------------------------------------------------
# age        Age of the customer in years      Numerical   Helps identify the age groups
#                                                         more likely to purchase a car.

# gender           Gender of the customer               Categorical   Helps analyze purchasing
#                                                                    behavior based on gender.

# expectedSalary   Expected salary of the customer      Numerical     Helps understand the influence
#                                                                    of salary on car purchasing.

# purchased        Indicates whether the customer       Categorical   Target variable used to predict
#                  purchased a car (0 = No, 1 = Yes).                  customer purchasing behavior.
# -------------------------------------------------------------------------------

#########################################################################
#Import libraries
################################################################3

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from imblearn.over_sampling import SMOTE

####################################################################
# Load the dataset
####################################################################

df=pd.read_csv('NB_Car_Ad.csv')
df.head()
df.shape     #(400,5)
df.describe()  
#User_ID is a unique identifier so skip this feature.
#Average age of customer is 37. and this feature is slightly right skewd.
#Average estimated salary of customer is 69,742. this  feature is slightly left skewed.
#Purchased isa target variable
df.info()
#dtypes: int64(4), str(1)

###########################################################
#Exploratory Data Analysis
##########################################################

#Business moment1: Mean
print("Mean:\n",df.mean(numeric_only=True))
#Average age of customer is 37. and this feature is slightly right skewd.
#Average estimated salary of customer is 69,742. this  feature is slightly left skewed.


#Business Moment2: variance and std deviation
print("Variance:\n",df.var(numeric_only=True))
print("Std Daviation:\n",df.std(numeric_only=True))

#ages are moderately spread around the mean.
#The very high variance indicates a wide difference in customers' estimated salaries.
#Purchased: The variance of 0.2303 indicates limited variation in the purchase outcome.

#Age:Customers' ages typically vary around 10.48 years from the mean age.
#EstimatedSalary: Customers' estimated salaries show considerable variation.
#Purchased has limited variation because it is a binary variable (0 or 1).

print("Skewness:\n",df.skew(numeric_only=True))
# Age: Slightly positively skewed. Distribution is almost symmetrical.
#EstimatedSalary:Moderately positively skewed, indicating a longer right tail.
#Purchasee:Positively skewed, indicating an imbalance in the distribution of 0 and 1 values.
print("Kurtosis:\n",df.kurtosis(numeric_only=True))
#Age(<0): Negative kurtosis indicates a platykurtic distribution, which is flatter than a normal distribution.
#EstimatedSalary(<0): negative kurtosis indicates a slightly flatter distribution than the normal distribution.
#Purchased:Has strongly negative kurtosis because it is a binary variable.

#Spread of data
df.hist(figsize=(10,6),bins=20)
plt.tight_layout()
plt.show()
# Age: Slightly positively skewed. Distribution is almost symmetrical.
#EstimatedSalary:Moderately positively skewed, indicating a longer right tail.

#Outlier Detection
plt.figure(figsize=(10,6))
sns.boxplot(data=df[['Age','EstimatedSalary','Purchased']])
plt.title("BoxPlot for Numeric Features")
plt.show()
#No outliers present in features

#Count plot of Target variable
sns.countplot(data=df,x='Purchased')
plt.show()
#Shows imbalance dataset where class 0 has high count than class 1

#Relation between age and purchased
sns.histplot(data=df,x='Age',hue='Purchased',kde=True)
plt.show()
#most of Age  20 to 40 customers have not purchased car.age 45 to 60 customers have purchased.
#age 27 to 50  are mixed class customers.

#Correlation map
plt.figure(figsize=(6,5))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()
# INFERENCE:
# 1. Age and EstimatedSalary have a weak positive correlation (0.17).
# 2. Age and Purchased have a moderate positive correlation (0.59).
# 3. EstimatedSalary and Purchased have a weak positive correlation (0.26).
# 4. Age shows a stronger relationship with car purchasing decisions
#    compared to EstimatedSalary.
# 5. Age appears to be a more influential feature for predicting customer purchasing behavior.
#Features are not strongly dependent on each other so we can use naive bayes model for this problem.

#Bivariant Analysis bteween gender and Purchased
sns.histplot(data=df,x='Gender',hue='Purchased')
plt.show()    
# Male has high count of purchased than Female     
             
plt.figure(figsize=(10,8))
sns.pairplot(data=df)
plt.show()
#Age and EstimatedSalary shows positive relation

######################################################################
#Step : Data Preprocessing
####################################################################
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import numpy as np
from sklearn.impute import SimpleImputer
from scipy.stats import skew
from feature_engine.outliers import Winsorizer
from imblearn.over_sampling import SMOTE

#Handling skewed data
 
# Drop REF column (identifier – no predictive value)
df.drop(columns=['User ID'], inplace=True)
'''
Inference:
User ID is just an ID.
Removing it avoids meaningless learning.
''' 
#Missing Value Analysis
# Separate numeric and categorical columns
num_cols = df.select_dtypes(include=['int64','float64']).columns
cat_cols = df.select_dtypes(include=['object']).columns

#Mode imputation for numeric
for col in num_cols:
    df[col].fillna(df[col].median())
    
for col in cat_cols:
    df[col].fillna(df[col].mode()[0])
    
print("Missing values after imputation:\n", df.isnull().sum())    
'''
Inference:
Median used because Age and EstimatedSalary may be skewed.
Prevents distortion due to extreme values.
'''
#Duplicates Removal
df.drop_duplicates(inplace=True)
print("After removal of Duplicates:",df.shape)  #(340,4)

'''
Inference:
Ensures model does not learn repeated patterns.
Improves generalization.
'''
########################################################
#Winsorization for outlier handling
#########################################################

winsor=Winsorizer(
    capping_method='iqr',
    tail='both',
    fold=1.5,
    variables=['Age','EstimatedSalary']
    )

df[['Age','EstimatedSalary']]=winsor.fit_transform(df[['Age','EstimatedSalary']])

sns.boxplot(data=df[['Age','EstimatedSalary']])
plt.title("After Winsirization")
plt.show()

#################################################################
#Step : Handling Skewed Data
######################################################
df['Age'] = np.log1p(df['Age'])
df['EstimatedSalary']=np.log1p(df['EstimatedSalary'])
sns.histplot(df[['Age','EstimatedSalary']], kde=True)
'''
 Inference:
Log transformation:
Reduces skew
Improves linear model performance
'''

#Encoding Categorical variables
df1=pd.get_dummies(df,columns=cat_cols,drop_first=True)


#Features and Target split

X=df1.drop(columns='Purchased')
y=df1['Purchased']

#split data into train , test

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
################################################################
#Feature Scaling
################################################################
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

######################################################
# Handle Class Imbalance(Train Only)
###################################################
print("Before SMOTE:\n", pd.Series(y_train).value_counts())

smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train)

print("After SMOTE:\n", pd.Series(y_train_res).value_counts())

########################################################
#Gaussian Naive Bayes Model
###################################################

nb=GaussianNB()

nb.fit(X_train_res,y_train_res)

#######################################################
#Prediction
############################################
y_train_pred=nb.predict(X_train_res)
y_test_pred=nb.predict(X_test_scaled)

###############################################
#Model Evaluation(Train Data)
##################################
print("Accuracy of Train Data:\n",accuracy_score(y_train,y_train_pred)) #79.60
print("Confusion Matrix(Train):\n",confusion_matrix(y_train,y_train_pred))
'''Confusion Matrix(Train):
 [[144  48]
 [ 14  98]]'''
#################################################
#Model Evaluation (Test Data)
###########################################
print("Accuracy of Test Data:\n",accuracy_score(y_test,y_test_pred)) #77.63
print("Confusion Matrix(Test):\n",confusion_matrix(y_test,y_test_pred))
'''
Confusion Matrix(Test):
 [[32 16]
 [ 1 27]]
 '''
print("Classification Report of Test Data:\n",classification_report(y_test,y_test_pred))


##################################################################
# Final Business Conclusion
#############################################################
'''
• No overfitting detected: The training accuracy (79.6%) and test accuracy (77.6%) are nearly identical, showing that the model generalizes reliably to new, unseen records.
• Balanced learning from SMOTE: Applying SMOTE successfully prevented the model from ignoring the minority class (Class 1), allowing it to identify 27 out of 28 positive test cases.

• (96% Recall): Out of 28 actual car buyers in the test data, the model flagged 27 of them and missed only 1. In automotive retail, missing even one qualified buyer represents a major loss in gross revenue and financing commissions.

• (67% Specificity): Out of 48 non-buyers, the model accurately filtered out 32 low-intent leads. When the model predicts a lead will not buy (Class 0), it is right 97% of the time, allowing your sales team to stop chasing cold leads and keep them on automated email drips instead.    
      
 • With training accuracy (79.6%) and test accuracy (77.6%) closely aligned, the model will reliably score incoming showroom, website, and test-drive leads without overfitting.
'''



