#!/usr/bin/env python
# coding: utf-8

# In[392]:


import warnings
warnings.filterwarnings("ignore")


# In[393]:


import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns 
get_ipython().run_line_magic('matplotlib', 'inline')
pd.set_option("display.max_columns",None)


# In[394]:


#read Applicaation CSV :

app_data=pd.read_csv('application_data.csv')
app_data.head()


# In[395]:


#Data Inspection on Application Data 


# In[396]:


app_data.info()


# In[397]:


pd.set_option("display.max_rows",200)
app_data.isnull().mean()*100


# In[398]:


#conclusion : Coloumns with null value more than 47% may give wrong insight 
#Hence we will drop those coloumns 


# In[399]:


percentage=47
threshold=int(((100-percentage)/100)*app_data.shape[0]+1)
app_df=app_data.dropna(axis=1,thresh=threshold)
app_df.head()


# In[400]:


app_df.shape


# In[401]:


app_df.isnull().mean()*100


# In[402]:


#Imputing the missing values : here ,we will check the missing values in the 
#data set


# In[403]:


app_df.info()


# In[404]:


#occupation type column has 31% missing value ,since it is a categorical coloumn 
#therefore we will impute the misssing values with other values


# In[405]:


app_df.OCCUPATION_TYPE.isnull().mean()*100


# In[406]:


app_df.OCCUPATION_TYPE.value_counts(normalize=True)*100


# In[407]:


app_df.OCCUPATION_TYPE.fillna("others",inplace=True)


# In[408]:


app_df.OCCUPATION_TYPE.isnull().mean()*100


# In[409]:


app_df.OCCUPATION_TYPE.value_counts(normalize=True)*100


# In[410]:


#EXT_SOURCE_3: Coloumn has 19% missing value 


# In[411]:


app_df.EXT_SOURCE_3.isnull().mean()*100


# In[412]:


app_df.EXT_SOURCE_3.value_counts(normalize=True)*100


# In[413]:


app_df.EXT_SOURCE_3.describe()


# In[414]:


sns.boxplot(app_df.EXT_SOURCE_3)
plt.show()


# In[415]:


#Conclusion : Since its a numerical coloumn with no outlier and there is not much difference between Mean and Median
#Hence we will impute with mean or median 


# In[416]:


app_df.EXT_SOURCE_3.fillna(app_df.EXT_SOURCE_3.median(),inplace=True)


# In[417]:


app_df.EXT_SOURCE_3.isnull().mean()*100


# In[418]:


app_df.EXT_SOURCE_3.value_counts(normalize=True)*100


# In[419]:


null_cols=list(app_df.isnull().any())
len(null_cols)


# In[420]:


app_df.isnull().mean()*100


# In[421]:


# Now , we will handle missing value in Columns with 13% null value


# In[422]:


app_df.AMT_REQ_CREDIT_BUREAU_HOUR.value_counts(normalize=True)*100


# In[423]:


app_df.AMT_REQ_CREDIT_BUREAU_DAY.value_counts(normalize=True)*100


# In[424]:


#Conclusion : we could see that 99% of values in the columns AMT_REQ_CREDIT_BUREAU_HOUR,
#AMT_REQ_CREDIT_BUREAU_DAY,AMT_REQ_CREDIT_BUREAU_week,AMT_REQ_CREDIT_BUREAU_MON,
#AMT_REQ_CREDIT_BUREAU_QRT,AMT_REQ_CREDIT_BUREAU_YEAR is 0.0
# Hence we will impute this columns with MODE 


# In[425]:


cols=['AMT_REQ_CREDIT_BUREAU_HOUR','AMT_REQ_CREDIT_BUREAU_DAY','AMT_REQ_CREDIT_BUREAU_WEEK','AMT_REQ_CREDIT_BUREAU_MON',
'AMT_REQ_CREDIT_BUREAU_QRT','AMT_REQ_CREDIT_BUREAU_YEAR']


# In[426]:


for col in cols:
    app_df[col].fillna(app_df[col].mode()[0],inplace=True)


# In[427]:


app_df.isnull().mean()*100


# In[428]:


#Handling missing value less than 1% 


# In[429]:


null_cols=list(app_df.columns[app_df.isna().any()])
len(null_cols)


# In[430]:


app_df.NAME_TYPE_SUITE.value_counts(normalize=True)*100


# In[431]:


app_df.EXT_SOURCE_2.value_counts(normalize=True)*100


# In[432]:


app_df.OBS_30_CNT_SOCIAL_CIRCLE.value_counts(normalize=True)*100


# In[433]:


#Conclusion : For categorical coloumns impute the missing values with mode
#             For numerical columns ,imputing missing value with median


# In[434]:


app_df.NAME_TYPE_SUITE.fillna(app_df.NAME_TYPE_SUITE.mode()[0],inplace=True)


# In[435]:


app_df.CNT_FAM_MEMBERS.fillna(app_df.CNT_FAM_MEMBERS.mode()[0],inplace=True)


# In[436]:


# Imputing Nurical columns
app_df.EXT_SOURCE_2.fillna(app_df.EXT_SOURCE_2.median(),inplace=True)
app_df.AMT_GOODS_PRICE.fillna(app_df.AMT_GOODS_PRICE.median(),inplace=True)
app_df.AMT_ANNUITY.fillna(app_df.AMT_ANNUITY.median(),inplace=True)
app_df.DEF_60_CNT_SOCIAL_CIRCLE.fillna(app_df.DEF_60_CNT_SOCIAL_CIRCLE.median(),inplace=True)
app_df.DEF_30_CNT_SOCIAL_CIRCLE.fillna(app_df.DEF_30_CNT_SOCIAL_CIRCLE.median(),inplace=True)
app_df.OBS_30_CNT_SOCIAL_CIRCLE.fillna(app_df.OBS_30_CNT_SOCIAL_CIRCLE.median(),inplace=True)
app_df.OBS_60_CNT_SOCIAL_CIRCLE.fillna(app_df.OBS_60_CNT_SOCIAL_CIRCLE.median(),inplace=True)
app_df.DAYS_LAST_PHONE_CHANGE.fillna(app_df.DAYS_LAST_PHONE_CHANGE.median(),inplace=True)


# In[437]:


null_cols=list(app_df.columns[app_df.isna().any()])
len(null_cols)


# In[438]:


app_df.isnull().mean()*100


# In[439]:


#Convert Negative value to positive in days variables so that median is not affected

app_df.DAYS_BIRTH=app_df.DAYS_BIRTH.apply(lambda x:abs(x))
app_df.DAYS_EMPLOYED=app_df.DAYS_EMPLOYED.apply(lambda x:abs(x))
app_df.DAYS_ID_PUBLISH=app_df.DAYS_ID_PUBLISH.apply(lambda x:abs(x))
app_df.DAYS_LAST_PHONE_CHANGE=app_df.DAYS_LAST_PHONE_CHANGE.apply(lambda x:abs(x))
app_df.DAYS_REGISTRATION=app_df.DAYS_REGISTRATION.apply(lambda x:abs(x))


# In[440]:


# Binning of continuous variables 
## Standardizing Day columns in year for easy binning


# In[441]:


app_df['YEARS_BIRTH']=app_df.DAYS_BIRTH.apply(lambda x:int(x//356))
app_df['YEARS_EMPLOYED']=app_df.DAYS_EMPLOYED.apply(lambda x:int(x//356))
app_df['YEARS_REGISTRATION']=app_df.DAYS_REGISTRATION.apply(lambda x:int(x//356))
app_df['YEARS_ID_PUBLISH']=app_df.DAYS_ID_PUBLISH.apply(lambda x:int(x//356))
app_df['YEARS_LAST_PHONE_CHANGE']=app_df.DAYS_LAST_PHONE_CHANGE.apply(lambda x:int(x//356))


# In[442]:


#Binning AMT_CREDIT Column


# In[443]:


app_df.AMT_CREDIT.value_counts(normalize=True)*100


# In[444]:


app_df.AMT_CREDIT.describe()


# In[445]:


app_df['AMT_CREDIT_Category']=pd.cut(app_df.AMT_CREDIT,[0,200000,400000,600000,800000,1000000],
                                  labels=['Very low Credit','Low Credit','Medium Credit','High Credit','Very High Credit'])
                                      


# In[446]:


app_df["AMT_CREDIT_Category"].value_counts(normalize=True)*100


# In[447]:


app_df["AMT_CREDIT_Category"].value_counts(normalize=True).plot.bar()
plt.show()


# In[448]:


# Conclusion : The credit amount of lone for amount low (2L to 4L)or very high 
#(above 8L)


# In[449]:


# Binning YEAR _BIRTH  Column


# In[450]:


app_df["AGE_Category"]= pd.cut(app_df.YEARS_BIRTH,[0,25,45,65,85],
                               labels=["Below 25","25-45","45-65","65-85"])


# In[451]:


app_df.AGE_Category.value_counts(normalize=True)*100


# In[452]:


app_df["AGE_Category"].value_counts(normalize=True).plot.pie(autopct='%1.2f%%')
plt.show()


# In[453]:


# Conclusion : Most of the application are between 25-45 age group


# # Data Imbalnce Check

# In[454]:


app_df.head()


# In[455]:


#Diving Application Dataset with Target Variabke as 0 and 1


# In[456]:


tar_0=app_df[app_df.TARGET==0]
tar_1=app_df[app_df.TARGET==1]


# In[457]:


app_df.TARGET.value_counts(normalize=True)*100


# In[458]:


#conclusion : 1 out of 9/10 application are default


# # Univariate Analysis

# In[459]:


cat_cols= list(app_df.columns[app_df.dtypes==np.object_])
num_cols=list(app_df.columns[app_df.dtypes==np.int64])+list(app_df.columns[app_df.dtypes==np.float64])


# In[460]:


cat_cols


# In[461]:


num_cols


# In[462]:


for col in cat_cols:
    print(app_df[col].value_counts(normalize=True))
    plt.figure(figsize=[5,5])
    app_df[col].value_counts(normalize=True).plot.pie(labeldistance=None,autopct='%1.2f%%')
    plt.legend()
    plt.show()


# In[463]:


# conclusion : Insight on below columns


# In[464]:


# 1)Name_CONTRACT_TYPE : more application have cash lones than revolving lones 
# 2)CODE_GENDER : number of female applicants are twice than that of male application 
# 3)FLAG_OWN_CAR : Most(70%) of the application do not own a car
# 4)NAME_TYPE_REALITY : Most (70%) of the applicants do not own a house 
# 5)NAME_TYPE_SUITE : Most (81%) of the applicants ar Unaccompanied
# 6)NAME_INCOME_TYPE : Most (51%) of the applicants are earning their income from Work
# 7)Name_EDUCATION_Type : 71% of the applicants have completed Secondary /secondary special education
# 8)NAME_FAMILY_STATUS : 63% of the applicant are married 
# 9)NAME_HOUSING_TYPE : 88% of the housing type of application are HOUSE/Appartment
# 10)OCCUPATION_TYPE : Most (31%) of the applicants have other Occupation type
# 11)WEEDAY_APPR_PROCESS_START : Most of the applicants have applied the lone on Tuesday
# 12)ORGANIZATIONAL_TYPE : Most of the Organization types of employees are Business Entity Type 3


# In[465]:


# Plot  on Numerical Columns

#Categorizing columns with and without flags


# In[466]:


num_cols_withoutflag=[]
num_cols_withflag=[]
for col in num_cols:
    if col.startswith('FLAG'):
        num_cols_withflag.append(col)
    else:
        num_cols_withoutflag.append(col)


# In[467]:


num_cols_withflag


# In[468]:


num_cols_withoutflag


# In[469]:


for col in num_cols_withoutflag:
    print(app_df[col].describe())
    plt.figure(figsize=[8,5])
    sns.boxplot(data=app_df,x=col)
    plt.show()
    print("----------------------")


# In[470]:


#conclude : Few columns are create are with outliers are below
# 1)AMT_INCOME_TOTAL_Columns has few outliers and there is a huge edifference 
#   between the 99th percentile and teh max value ,also we coould see huge 
#   variation in the mean and median due to outlier 
# 2)AMT_CREDIT Column has a few outlier and there is a huge difference between 
#   the 99th percentile and the max value ,also we could see huge variation in mean
#   and median due to outlier 
# 3)AMT_ANNUITY Column has a few outliers and there is a huge difference between 
#  the 99th percentile and the max value ,also we could see significant variation 
#  in mean and median due to outlier 
# 4)AMT_GOODS_PRICE Columns has a few outlier and there is a huge difference 
#  between the 99th percentile and the max value , also we could see significant 
#  variation in mean and median due to outlier 
# 5)REGION_POPULATION_ReLATIVE Columns has a one outlier and there is not much differance 
#  betweeen mean and median


# # Univariate Analysis on Columns with Target 0 and 1

# In[ ]:


for col in cat_cols:
    print(f"Plot on {col} for Target 0 and 1 ")
    plt.figure(figsize=[10,7])
    plt.subplot(1,2,1)
    tar_0[col].value_counts(normalize=True).plot.bar()
    plt.title('Target 0')
    plt.xlabel(col)
    plt.ylabel("Density")
    plt.subplot(1,2,2)
    tar_1[col].value_counts(normalize=True).plot.bar()
    plt.title("Target 1")
    plt.xlabel(col)
    plt.ylabel("Density")
    plt.show()
    print("\n\n---------------------------\n\n")


# In[ ]:


# Conclusion : Below are the columns insights

# 1)NAME_CONTRACT_TYPE : The Applicants are receiving more of cash than Revolving 
#   lones both for Target 0 and 1 
# 2)CODE_GENDER : Number of female applicant are twice than male applicant both for
#   Target 0 and 1
# 3)FLAG_OWN_CAR : Most(70%)of the applicants do not own a car both for Target 0 and 1
# 4)FLAG_OWN_REATILTY : Most(70%) of the applicants do not own a house both for Target 0 and 1
# 5)NAME_TYPES_SUITE : Most (81%)of the applicant are Unaccomp;anied both for Target 0 and 1
# 6)NAME_INCOME_TYPE : For both Target 0 and 1,Most (51%)of the applicants ar eearning their income
#  from Work
# 7)NAME_EDUCATION_TYPE : For both Target 0 and 1 ,almost 71% of thr applicants are earning
#   their income from work
# 8)NAME_EDUCATION_TYPE :63% of the applicants are Married for
#   both Target 0 and 1
# 9)NAME_HOUSING_TYPE : 88% of the housing type of applicants are Hoouse/apartment for
#   both Target 0 and 1
# 10)OCCUPATION_TYPE :Most (31%)of the applicants have other occupaation type,are 
#   non defaulters and Laborere,Sales staff ,Driver and core staff are not able 
#   to repay the lone on time
# 11)WEEKDAY_APPR_PROCESS_START : Most of the applicant have applied for the lone on Tuesday 
#   and the least on Sunday
# 12)ORGANIZATION_TYPE : Most of the applicants are working in Business Entity Type 3,
#   self Employed and other Organization type


# In[ ]:


# Analysis on AMT_GOOD_PRICE on Target 0 and 1 


# In[ ]:


plt.figure(figsize=(10,6))
sns.distplot(tar_0['AMT_GOODS_PRICE'],label='tar_0',hist=False)
sns.distplot(tar_1['AMT_GOODS_PRICE'],label='tar_1',hist=False)
plt.legend()
plt.show()


# In[ ]:


# Conclusion : The price of the goods for which lone is given has the same variation for Target 0 and 1


# In[ ]:


#Bivariate and Multivariate Analysis 

#Bivariate Analysis between WEEKDAY_APPR_PROCESS_START vs HOUR_APPR_PROCESS_START


# In[ ]:


plt.figure(figsize=(15,10))

plt.subplot(1,2,1)
sns.boxplot(x='WEEKDAY_APPR_PROCESS_START',y='HOUR_APPR_PROCESS_START',data=tar_0)
plt.subplot(1,2,2)
sns.boxplot(x='WEEKDAY_APPR_PROCESS_START',y='HOUR_APPR_PROCESS_START',data=tar_1)
plt.show()


# In[ ]:


# Conclusion : 
# 1)The Bank operates between 10am to 3 pm expert for Saturday and Sunday its between 10am to 2pm
# 2)We can observe 11:30am to 12pm around 50% of customers visit the branch for 
#  loan application on all the days except for Saturday where the time is between 
#  10am to 11am for both Target 0 and 1
# 3)The loan defaulters have applied for the loan between 9:30am to 10am and 2pm where
#  as the applicants who repay the lone on time have applied for the loan between
#  10am to 3pm


# # Bivariate Analysis between AGE_CATEGORY Vs AMT_CREDIT

# In[ ]:


plt.figure(figsize=(15,10))

plt.subplot(1,2,1)
sns.boxplot(x='AGE_Category',y='AMT_CREDIT',data=tar_0)
plt.subplot(1,2,2)
sns.boxplot(x='AGE_Category',y='AMT_CREDIT',data=tar_1)
plt.show()


# In[ ]:


#Conclusion : 
# 1)The application between age group 25 to 65 have the credit amount of the lone 
#  less than 2500000 and are able to replay the lone Property
# 2)The applicants with less than 100000 Credit amount are with age group greater
#  than 65 may be considered as a lone defaulter
# 3)Most applicants who have the Credit amount of the lone less than 1700000 are lone
#  defaulter with 25 and less age 


# In[ ]:


# Pair plot  of Amount Columns for Target 0 


# In[ ]:


sns.pairplot(tar_0[["AMT_INCOME_TOTAL","AMT_CREDIT","AMT_ANNUITY","AMT_GOODS_PRICE"]])
plt.show()


# In[ ]:


#conclusion : FOR applicants who are able to reply the loan on time
# 1)AMT_CREDIT Increase or varies Linearly with AMT_GOODS_PRICE and AMT_CREDIT
#   Increases with AMT_ANNUITY
# 2)AMT_ANNUITY Increases with Inrease in AMT_GOODS_PRICE amd AMT_Credit
# 3)AMT_GOODS_PRICE Increases with increase in AMT_Credit and AMT_ANNUITY
# 4)AMT_INCOME_TOTAL has a drastic increase with slight increase in AMT_CREDIRAMT_CREDIT,AMT_ANNUITY,
#   AMT_GOODS_PRICE


# In[ ]:


# Pair plot of amount columns for Target 1


# In[ ]:


sns.pairplot(tar_0[["AMT_INCOME_TOTAL","AMT_ANNUITY","AMT_CREDIT","AMT_GOODS_PRICE"]])
plt.show()


# In[ ]:


#conclusion : FOR applicants who are able to reply the loan on time
# 1)AMT_CREDIT Increase or varies Linearly with AMT_GOODS_PRICE and AMT_CREDIT
#   Increases with AMT_ANNUITY
# 2)AMT_ANNUITY Increases with Inrease in AMT_GOODS_PRICE amd AMT_Credit
# 3)AMT_GOODS_PRICE Increases with increase in AMT_Credit and AMT_ANNUITY
# 4)AMT_INCOME_TOTAL has a drastic increase with slight increase in AMT_CREDIRAMT_CREDIT,AMT_ANNUITY,
#   AMT_GOODS_PRICE


# # Co-relation between Numeric Columns

# In[ ]:


corr_data=app_df[["AMT_INCOME_TOTAL","AMT_CREDIT","AMT_ANNUITY","AMT_GOODS_PRICE","YEARS_BIRTH","YEARS_EMPLOYED","YEARS_REGISTRATION","YEARS_LAST_PHONE_CHANGE","YEARS_ID_PUBLISH"]]
corr_data.head()


# In[ ]:


corr_data.corr()


# In[ ]:


plt.figure(figsize=(10,10))
sns.heatmap(corr_data.corr(),annot=True,cmap="RdYlGn")
plt.show()


# In[ ]:


# Conclusioon : 
# 1)AMT_Income_Total : It has a positive corelation index of 0 ,16,0,19,0,16 with
#  AMT_CREDIT,AMT_ANNUITY,AMT_GOODS_PRICE respectively
# 2)AMT_CREDIT : It has negative corelation index of 0.064 with YEARS_EMPLOYED and 
#  and positive corelation index of 0.99,0.77 with AMT_GOODS_PRICE,AMT_ANNUITY respectively 
# 3)AMT_GOODS_PRICE  : It has a positive correlation index of 0.1 with YEAR_EMPLOYED
#  and positive corelation index of 0.77 with AMT_CREDIT
# 4)AMT_GOODS_PRICE  : It has a positive correlation with AMT_CREATE,AMT_ANNUITY
# 5)YEARS_BIRTH : It has a positive correlation with YEARS_EMPLOYED,AMT_GOODS_PRICE and negative
#  correlation with AMT_ANNUITY,AMT_INCOME_TOTAL
# 6)YEARS_EMLOYED : It has negative correlational index of 0.1 with AMT_ANNUITY and has
#   a positive correlation with YEARS_REGISTRSTION ,YEARS_ID_PUBLISH
# 7)YEARS_REGISTRAtiON : It has a positive correlation with YEARS_ID_PUBLISH,
#  YEARS_BIRTH,YEARS_EMPLOYED
# 8)YEARS_ID_PUBLISH : It has a positive correlation with YEARS_REGISTRATION and negative 
#  correlation with AMT_INCOME_TOTAL,AMT_ANNUITY
# 9)YEARS_LAST_PHONE_CHANGE : It has negative correlation with YEARS_EMPLOYED and positive 
#  AMT_GOODS_PRICE,YEARS_ID_PUBLISH


# In[ ]:


# Split the Numerical variable based on Target 0 and 1 to find teh co-relational


# In[ ]:


corr_data_0=tar_0[["AMT_INCOME_TOTAL","AMT_CREDIT","AMT_ANNUITY","AMT_GOODS_PRICE","YEARS_BIRTH","YEARS_EMPLOYED","YEARS_REGISTRATION","YEARS_LAST_PHONE_CHANGE","YEARS_ID_PUBLISH"]]
corr_data_0.head()


# In[ ]:


corr_data_1=tar_1[["AMT_INCOME_TOTAL","AMT_CREDIT","AMT_ANNUITY","AMT_GOODS_PRICE","YEARS_BIRTH","YEARS_EMPLOYED","YEARS_REGISTRATION","YEARS_LAST_PHONE_CHANGE","YEARS_ID_PUBLISH"]]
corr_data_1.head()


# In[ ]:


plt.figure(figsize=(10,10))
sns.heatmap(corr_data_0.corr(),annot=True,cmap="RdYlGn")
plt.show()


# In[ ]:


# Conclusion :

# 1)AMT_INCOME_TOTAL : It has a positive corelation index of 0.34 ,0.42,0.35 with 
#  most of the other Year Columns
# 2)AMT_CREDIT : It has a strong positive correlaation index of 0.99,0.77 with AMT_GOODS_PRICE,
#  AMT_ANNUITY respectivelty 
# 3)AMT_ANNUITY : It has positive corrrelation index of 0.77,0.78 with AMT_CREDIT,
#   AMT_GOODS_PRICE respectively and Negative with most of the other Year column
# 4)AMT_GOODS_PRICE : It has a strong positive correlation index 0.78,0.99 with AMT_ANNUITY
#  ,AMT_CREDIT


# # Read Previous Application CSV

# In[ ]:


papp_data=pd.read_csv('previous_application.csv')
papp_data.head()


# In[ ]:


#Data Ispection on previous Application dataset

#Get info and shape on the dataset 


# In[ ]:


papp_data.info()


# In[ ]:


papp_data.shape


# In[ ]:


# Data Quality Check
#Checking for Percentage null values in Application


# In[ ]:


papp_data.isnull().mean()*100


# In[ ]:


percentage=49
threshold_p= int(((100-percentage)/100)*papp_data.shape[0]+1)
papp_df=papp_data.dropna(axis=1,thresh=threshold_p)
papp_df.head()


# In[ ]:


papp_data.shape


# In[ ]:


#Imputing Missing values 


# In[ ]:


for col in papp_df.columns:
    if papp_df[col].dtypes==np.int64 or papp_df[col].dtypes==np.float64:
        papp_df[col]=papp_df[col].apply(lambda x:abs(x) )


# In[ ]:


# Validate if any null value present in data set


# In[ ]:


null_cols = list(papp_df.columns[papp_df.isna().any()])
len(null_cols)


# In[ ]:


papp_df.isnull().mean()*100


# In[ ]:


# Binning of continuous variable
#Binning AMT_CREDIT_COLUMN


# In[ ]:


papp_df.AMT_CREDIT.describe()


# In[ ]:


papp_df["AMT_CREDIT_Category"]=pd.cut(papp_df.AMT_CREDIT,[0,200000,400000,600000,800000,1000000],labels=['Very low Credit','Low Credit','Medium Credit','High Credit','Very High Credit'])
                                      


# In[ ]:


papp_df["AMT_CREDIT_Category"].value_counts(normalize=True).plot.bar()
plt.show()


# In[ ]:


#Conclusion :The credit amount of the lone for most applications is either low(200000 to 400000) 


# In[ ]:


papp_df['AMT_GOODS_PRICE_Cateegory']=pd.cut(papp_df.AMT_GOODS_PRICE,[0,0.25,0.45,0.65,0.85,1],labels=['Very low Credit','Low Credit','Medium Credit','High Credit','Very High Credit'])


# In[ ]:


#papp_df["AMT_GOODS_PRICE_Category"].value_counts(normalize=True).plot.pie(autopct='%1.2f%%')
#plt.show()


# In[ ]:


# Data Imbalancing Check


# In[ ]:


#Dividing Application Dataset with Name_Contract_Status


# In[ ]:


approved=papp_df[papp_df.NAME_CONTRACT_STATUS=="Approved"]
cancelled=papp_df[papp_df.NAME_CONTRACT_STATUS=="cancelled"]
refused=papp_df[papp_df.NAME_CONTRACT_STATUS=="Refused"]
Unused =papp_df[papp_df.NAME_CONTRACT_STATUS=="Unused offer"]


# In[ ]:


papp_df.NAME_CONTRACT_STATUS.value_counts(normalize=True)*100


# In[ ]:


papp_df.NAME_CONTRACT_STATUS.value_counts(normalize=True).plot.pie(autopct='%1.2f%%')
plt.legend()
plt.show()


# In[ ]:


# Conclusion : 62% of the application have been approved for a lone,10%,17% applicants are rejected or cancelled and 2% are Unused 


# In[ ]:


#Univariate Analysis 


# In[ ]:


cat_cols= list(papp_df.columns[papp_df.dtypes==np.object_])
num_cols=list(papp_df.columns[papp_df.dtypes==np.int64])+list(papp_df.columns[papp_df.dtypes==np.float64])


# In[ ]:


cat_cols


# In[ ]:


num_cols


# In[ ]:


cat_cols= ["NAME_CONTRACT_TYPE","WEEKDAY_APPR_PROCESS_START","NAME_CONTRACT_STATUS","NAME_PAYMENT_TYPE","NAME_CLIENT_TYPE","NAME_SELLER_INDUSTRY","CHANNEL_TYPE","NAME_YEILD_GROUP","PRODUCT_COMBINATION"]


# In[ ]:


num_cols=["HOUR_APPR_PROCESS_START","DAYS_DECISION","AMT_APPLICATION","AMT_CREDIT","ANT_GOODS_PRICE","CNT_PAYMENT"]


# In[ ]:


#Plot on the Categorical Columns


# In[ ]:


for col in cat_cols:
    print(papp_df[col].value_counts(normalize=True)*100)
    plt.figure(figsize=[5,5])
    papp_df[col].value_counts(normalize=True).plot.pie(labeldistance=None,autopct='%1.2f%%')
    plt.legend
    plt.show()
    print("-------------------------------------")


# In[ ]:


# Conclusion :
# 1)NAME_CONTRACT_TYPE : 45% Application received cash loan 44% Application receive 
#  consumed loans 12% received Revolving during previioous application
# 2)WEEKDAY_APPR_PROCESS_START : All the days have almost equal no. of previous loan application 
# 3)NAME_CLIENT_TYPE  : 62% of payment type are Cash through bank 32% other Modes
# 4): 74% of application are Repeated ,18% are New Applicants ,8% are refereshed Applicants 
# 5)NAME_CONTRACT_STATUS : 62% of applications are approved ,19% cancelled ,17% Refused and 2% unused
# 6)NAME_SELLER_INDUSTRY : 51% are from other industries ,24%,17% are from consumer electronics ,connectivity industry
#   respectively 
# 7)CHANNEL_TYPE : 43% channeltype is credit and cash offices ,29% are country wide
# 8)NAME_YEILD_GROUP : Majority of teh yeild group are other
# 9)PRODUCT_COMBINATION : Most used PRODUCT COMBINATION is Cash followed by POS household 
#  mobile with interest


# # Plot on Numerical Columns

# In[ ]:


for col in num_cols:
    print("99th Percentile ",np.percentile(papp_df[col],99))
    print(papp_df[col].describe())
    plt.figure(figsize=[10,6])
    sns.boxplot(data=papp_df,x=col)
    plt.show()
    print("")


# In[ ]:


##### Conclusion :
# 1)HOUR_APPR_PROCESS_START has few outllier and there is difference between mean and median
# 2)AMT_CREDIT column has to few outlier and there is a huge difference between 
#  the 99th percentile and teh max value ,also we could see huge variation in the mean 
#  and median due to outliers
# 3)AMT_ANNUITY column has a few outlier and there is  a huge difference between the 99th percentile
#  and the max value ,also we could see significant variation in mean and median due to outlier
# 4)AMT_GOODS_PRICE Column has a few outlier and there is a huge adiffernce between teh 99th percentile
#  max value also we could see significance variation in mean and median due to outlier
# 5)AMT_APPLICATION Column has a few outlier and there is a huge differnce the 99th percentile and teh max value
#  also we could see huge variation in mean and median due to outlier
# 6)CNT_PAYMENTcolumn has few oultier and there is small differnce between mean and median
# 7)DAYS_DECISION has few outlier and there small difference between mean and median


# # Bivariate or Multivariate Analysis

# In[ ]:


# Bivariate Anallysis between WEEKDAY_APPR_PROCESS_START Vs AMT_APPLLICATION 


# In[ ]:


plt.figure(figsize=[10,5])
sns.barplot(x="WEEKDAY_APPR_PROCESS_START",y="AMT_APPLICATION",data=approved)
plt.title("Plot for Approved ")
plt.show()


# In[ ]:


plt.figure(figsize=[10,5])
sns.barplot(x="WEEKDAY_APPR_PROCESS_START",y="AMT_APPLICATION",data=refused)
plt.title("Plot for Refused ")
plt.show()


# In[ ]:


plt.figure(figsize=[10,5])
sns.barplot(x="WEEKDAY_APPR_PROCESS_START",y="AMT_APPLICATION",data=Unused)
plt.title("Plot for Unused ")
plt.show()


# In[ ]:


# Conclusion :
# 1) The credit Amount of application with approved status is high on Monday and 
#  Wednusday than other days , and least on sunday
# 2)The credit Amount of application with cancelled status is high on sunday and 
#  almost equal on other days 
# 3)The Credit Amount of application with rejected status is least on Sunday and more on Monday
#  and Wednusday
# 4) The Credit Amount of application with unused offer status is almost equal on all days


# In[ ]:


# Bivariate Anallysis between AMT_ANNUITY Vs AMT_GOODS_PRICE 


# In[ ]:


plt.figure(figsize=(15,10))
plt.subplot(1,4,1)
plt.title("Approved")
sns.scatterplot(x="AMT_ANNUITY",y="AMT_GOODS_PRICE",data=approved)

plt.subplot(1,4,2)
plt.title("Cancelled")
sns.scatterplot(x="AMT_ANNUITY",y="AMT_GOODS_PRICE",data=cancelled)

plt.subplot(1,4,3)
plt.title("Refused")
sns.scatterplot(x="AMT_ANNUITY",y="AMT_GOODS_PRICE",data=refused)

plt.subplot(1,4,4)
plt.title("Unused")
sns.scatterplot(x="AMT_ANNUITY",y="AMT_GOODS_PRICE",data=Unused)
plt.show()


# In[ ]:


#Conclusion :
# 1) For loan status as Approved ,Refused ,Cancelled Amount of annuity increase 
# with goods price
# 2)For loan status as Refused it has no linear relation


# # Corelation between Numeric Columns

# In[ ]:


corr_approved = approved[["DAYS_DECISION","AMT_ANNUITY","AMT_APPLICATION","AMT_CREDIT","AMT_GOODS_PRICE","CNT_PAYMENT"]]
corr_refused= refused[["DAYS_DECISION","AMT_ANNUITY","AMT_APPLICATION","AMT_CREDIT","AMT_GOODS_PRICE","CNT_PAYMENT"]]
corr_cancelled =cancelled[["DAYS_DECISION","AMT_ANNUITY","AMT_APPLICATION","AMT_CREDIT","AMT_GOODS_PRICE","CNT_PAYMENT"]]
corr_unused = Unused[["DAYS_DECISION","AMT_ANNUITY","AMT_APPLICATION","AMT_GOODS_PRICE","CNT_PAYMENT"]]


# In[ ]:


# corelation for numerical column for approved


# In[ ]:


plt.figure(figsize=(10,10))
sns.heatmap(corr_approved.corr(),annot=True,cmap="Blues")
plt.title("Heat Map plot for approved ")
plt.show()


# In[ ]:


#Conclusion:
# 1)AMT_APPLICATION has higher corelation with AMT_CREDIT and AMT_GOODS_PRICE,AMT_ANNUI
# 2)DAYS_DECISION has negative Corelation with AMT_GOODS_PRICE,AMT_CREDIT,AMT_APPLICATION<CNT_PAYMENT,AMT_ANNUITY


# In[ ]:


# corelation for numerical column for Refused


# In[ ]:


plt.figure(figsize=(10,10))
sns.heatmap(corr_refused.corr(),annot=True,cmap="Blues")
plt.title("Heat Map plot for refused ")
plt.show()


# In[ ]:


#Conclusion:
# 1)AMT_APPLICATION has higher corelation with AMT_CREDIT and AMT_GOODS_PRICE,AMT_ANNUI
# 2)DAYS_DECISION has negative Corelation with AMT_GOODS_PRICE,AMT_CREDIT,AMT_APPLICATION<CNT_PAYMENT,AMT_ANNUITY


# In[ ]:


# corelation for numerical column for cancelled


# In[ ]:


plt.figure(figsize=(10,10))
sns.heatmap(corr_refused.corr(),annot=True,cmap="Blues")
plt.title("Heat Map plot for cancelled ")
plt.show()


# In[ ]:


#Conclusion:
# 1)AMT_APPLICATION has higher corelation with AMT_CREDIT and AMT_GOODS_PRICE,AMT_ANNUI
# 2)DAYS_DECISION has negative Corelation with AMT_GOODS_PRICE,AMT_CREDIT,AMT_APPLICATION<CNT_PAYMENT,AMT_ANNUITY


# In[ ]:


# corelation for numerical column for cancelled


# In[ ]:


plt.figure(figsize=(10,10))
sns.heatmap(corr_unused.corr(),annot=True,cmap="Blues")
plt.title("Heat Map plot for Unused ")
plt.show()


# In[ ]:


#Conclusion:
# 1)AMT_APPLICATION has higher corelation with AMT_CREDIT and AMT_GOODS_PRICE,AMT_ANNUI
# 2)DAYS_DECISION has negative Corelation with AMT_GOODS_PRICE,AMT_CREDIT,AMT_APPLICATION<CNT_PAYMENT,AMT_ANNUITY


# # Merging the application and Previous Application DataFrame

# In[ ]:


merge_df=app_df.merge(papp_df,on=["SK_ID_CURR"],how='left')
merge_df.head()


# In[ ]:


merge_df.info()


# In[ ]:


#Filtering  required columns for our analysis


# In[ ]:


for col in merge_df.columns:
    if col.startswith("FLAG"):
        merge_df.drop(columns=col,axis=1,inplace=True)
    


# In[ ]:


merge_df.shape


# In[ ]:


res1=pd.pivot_table(data=merge_df,index=["NAME_INCOME_TYPE","NAME_CLIENT_TYPE"],columns=["NAME_CONTRACT_STATUS"],values="TARGET",)
res1


# In[ ]:


# Creating the Heatmap :

plt.figure(figsize=(10,10))
sns.heatmap(res1,annot=True,cmap='BuPu')
plt.show()


# In[ ]:


# Conclusion :

# 1)Application with income type maternity leave and client type are having more chance of getting  teh lone approved
# 2)Application with income type maternity leave , Unemploued and client type repeater are having getting teh loan cacelled
# 3)Application with income type maternity leave, Unemployed and client type Repeater are having gettin gthe loan refuse
# 4)Application with income type maternity leave and client type reepeater ,workking and client type New are not able to utilizer the Bank's offer


# In[ ]:


res2=pd.pivot_table(data=merge_df,index=["CODE_GENDER","NAME_SELLER_INDUSTRY"],
                   columns=["TARGET"],values="AMT_GOODS_PRICE_x",aggfunc='sum')


# In[ ]:


res2


# In[ ]:


plt.figure(figsize=[15,15])
sns.heatmap(res2,annot=True,cmap='BuPu')
plt.show()


# In[ ]:




