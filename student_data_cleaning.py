import pandas as pd
from smartiqr import analyze_iqr
from scipy.stats import f_oneway
import matplotlib.pyplot as plt
import seaborn as sns
import re # regular expression  text madun no kadhysathi 
import numpy as np
# file loading
df=pd.read_csv(r"E:\VISHAKHA PYTHON ALL IMPORTANT DATA VERY IMPORTANT DATA\Vishakha ml small project\mindtrackai\raw\raw_data_student.csv")
print(df)

print(df.describe())
print(df.info)
print(df.isnull().sum())

num_cols=["study_hours_per_day","consistency_score","break_time_hours","revision_count","test_scores","distractions_hours","sleep_hours","subject_difficulty","stress_level"]

# # functions extract from text
def clean_numeric(value): # function text madun no  kadhta 
    if pd.isna(value):
        return np.nan
    value=str(value).strip().lower() # values la string madhe convert karto extraspace and lowercase kadhto 
    match = re.findall(r"-?\d+\.?\d*", value) # rangex used karto no shodhyla 
    if match:
        return float(match[0]) # jar no sapdla 1 st no gheun float madhe convert karto 
    return np.nan
# apply cleaning first
for col in num_cols:
    if col in df.columns:
        df[col]=df[col].apply(clean_numeric)
        df[col]=pd.to_numeric(df[col],errors="coerce")
# now fill missing values
for col in num_cols:
    if col in df.columns:
        df[col]=df[col].fillna(df[col].median())
print(df[num_cols].info())
print(df.columns)

# check 
print("your median values  is ",df[num_cols].median())


# removed iqr method
from smartiqr import analyze_iqr
# result=analyze_iqr(df["study_hours_per_day"])
# print(result)

# result=analyze_iqr(df["consistency_score"])
# print(result)

# revision=analyze_iqr(df["revision_count"])
# print(revision)  #( no outliers)

# test_scores=analyze_iqr(df["test_scores"])
# print(test_scores)

# distrctions=analyze_iqr(df["distractions_hours"])
# print(distrctions)

# sleep_hours=analyze_iqr(df["sleep_hours"])
# print(sleep_hours)

# subject_difficulty=analyze_iqr(df["subject_difficulty"])
# print(subject_difficulty) (no outliers)

# stress_level=analyze_iqr(df["stress_level"])
# print(stress_level)

#show the outliers using box plot
# plt.boxplot(df[num_cols])
# plt.title("box-plot showing iqr")
# plt.tight_layout()
# plt.show()

# removed outliers
for col in num_cols:
    q3=df[col].quantile(0.75)
    q1=df[col].quantile(0.25)
    iqr=q3-q1

    upper= q3 + 1.5 * iqr
    lower= q1 - 1.5 * iqr

    df[col]=np.where(df[col]<lower,lower,df[col])
    df[col]=np.where(df[col]>upper,upper,df[col])

# after removing iqr 
# sns.boxplot(df[num_cols])
# plt.title("after removing outliers")
# plt.tight_layout()
# plt.show()


# # histogram 
# for col in num_cols:
#     plt.figure()
#     plt.hist(df[col].dropna())
#     plt.title(f"df  {col} distribution")
#     plt.xlabel(col)
#     plt.ylabel("frequency")
#     plt.tight_layout()
#     plt.show()

# baghu kiti skewness ahey then reduce karu
print("your skewness is",df.skew(numeric_only=True))


#cleaning part of categorical / text columns (proficiency level column)
df["proficiency_level"]=df["proficiency_level"].astype(str).str.strip().str.lower()
df["proficiency_level"]=df["proficiency_level"].replace({
    "mid": "intermediate",
    "intermidiate": "intermediate",
    "beginer": "beginner",
    "begineer": "beginner",
    "begginer": "beginner",
    "basic": "beginner",
    "advance": "advanced",
    "adv": "advanced",
    "nil": np.nan,
    "-": np.nan,
    "?": np.nan,
    "none": np.nan,
    "unknown": np.nan,
    "nan": np.nan,
    "": np.nan,
    "nil":np.nan
})
df["proficiency_level"]=df["proficiency_level"].fillna(df["proficiency_level"].mode()[0])
print(df["proficiency_level"].value_counts())

# cleaning a column of  job_crack
df["job_crack"]=df["job_crack"].astype(str).str.strip().str.lower()

df["job_crack"]=df["job_crack"].replace({
    "selected":"yes",
    "not placed":"no",
    "rejected":"no",
    "placed":"yes",
    "?":np.nan,
    "-":np.nan,
    "none":np.nan,
    "unknown":np.nan,
    "nan":np.nan,
    "":np.nan,
    "nil":np.nan
})
df["job_crack"]=df["job_crack"].fillna(df["job_crack"].mode()[0])
print(df["job_crack"].value_counts())

# subject categorical column clean 
df["subject"]=df["subject"].astype(str).str.strip().str.lower()
df["subject"]=df["subject"].replace({

"python": "Python",
"pyhton": "Python",
"pythn": "Python",

 "data science": "Data Science",
    "datascience": "Data Science",
    "ds": "Data Science",
    "data scince": "Data Science",

    "ai": "AI",
"a.i.": "AI",
    "artificial intelligence": "AI",

"ml": "ML",
    "machine learning": "ML",
"m.l.": "ML",
    "statistics": "Statistics",
"stats": "Statistics",
    "statitics": "Statistics",

    "english communication": "English Communication",
"eng communication": "English Communication",
    "english comm.": "English Communication",
"communication": "English Communication",

    "nan":np.nan,
     "":np.nan,
     "unknown":np.nan,
    "none":np.nan,
     "-":np.nan,
     "?":np.nan,
     "nil":np.nan
})
df["subject"]=df["subject"].fillna(df["subject"].mode()[0])
print(df["subject"].value_counts())


# group wise annova test ( data divided karte into  group and compare their mean)
print("Suject wise mean scores:")
print(df.groupby("subject")["test_scores"].mean())
print()

subject_groups=[
    group["test_scores"].dropna().values for  name, group in df.groupby("subject") ]

f_stat_subject,p_value_subject=f_oneway(*subject_groups)

print("Annova resutl :  Subject VS Test Scores")
print("f_stast annova : ",f_stat_subject )
print("p-values of annova : ",p_value_subject)

if p_value_subject <0.05:
    print(" there is a difference in  subject wise  test score")
else:
    print("there is a no difference between  subject and test score ")
print("\n" + "="*60 + "\n")

# 2 proficiency level vs test scores
print("proficiency wise mean scores : ")
print(df.groupby("proficiency_level")["test_scores"].mean())
print()
proficency_groups=[group["test_scores"].dropna().values for name , group in df.groupby("proficiency_level")]

f_stat_prof,p_value_prof=f_oneway(*proficency_groups)
print("Annova reult : proficency VS Test Scores ")
print("f_prof annova : ",f_stat_prof)
print("p-values of annova : ",p_value_prof)

if p_value_prof <0.05:
    print("there is a no differnece  btwen  proficiency vs test scores")
else:
    print("there is a diffrence in btewen proficiency vs test scores ")

print("\n" + "="*60 + "\n")

# job crack level vs test scores
print("job crack wise mean scores : ")
print(df.groupby("job_crack")["test_scores"].mean())
print(df.groupby("job_crack")["test_scores"].mean())
print()
job_crack=[group["test_scores"].dropna().values for name ,group in df.groupby("job_crack")]

j_stat_job,p_stat_job=f_oneway(*job_crack)
print("Annova result : job_crack VS Test Scores " )
print("f_stats annova : ",j_stat_job)
print("p-values of annova : ",p_stat_job)

if p_stat_job <0.05:
    print("there is a no difference btwen job crack vs test scores ")
else:
    print("there is a difference is job crack and test scores")

print("\n" + "="*60 + "\n")


# Data Encoding , One Hot encoding, label encoding 
from sklearn.preprocessing import LabelEncoder

# proficiency level
le=LabelEncoder()
df["proficiency_level"]=le.fit_transform(df["proficiency_level"])

# subject(categorical)
df=pd.get_dummies(df,columns=["subject"],drop_first=True)

# job crack
df["job_crack"]=df["job_crack"].map({"yes":1,"no":0})

print(df.columns)

# smart engineering 
# to combile existing columns and create a new meaning-full columns this is call smart feature engineering 

# pefromance score 
df["performance_score"] = (df["test_scores"] * 0.7 +df["revision_count"] * 3 * 0.3) #(test_Score 0.7 70% importance)
#revision30% importance and 3 ne mulitply kela ahey yat 
#  yat apan 3 ne muliply asa kahi nast apla na balance match vhyla hava approx match vahyla hava 


# discpline count
df["discipline_score"] = (df["consistency_score"] * 0.5 +(1 / (df["distractions_hours"] + 1)) * 0.5)
# 3. efficiency score
df["efficiency_score"] = (df["study_hours_per_day"] /(df["break_time_hours"] + df["distractions_hours"] + 1))

# 4. mental score
df["mental_score"] = (df["sleep_hours"] /(df["stress_level"] + 1))

# 5. study consistency
df["study_consistency"] = (df["study_hours_per_day"] * df["consistency_score"])

# 6. stress impact
df["stress_impact"] = (df["stress_level"] * df["distractions_hours"])

# 7. final combined score
df["final_score"] = (
    df["performance_score"] * 0.4 +
    df["discipline_score"] * 0.2 +
    df["efficiency_score"] * 0.15 +
    df["mental_score"] * 0.15 +
    df["study_consistency"] * 0.10
)

print(df.head())
print(df.columns)

#--------------------------------------------------------------------ML- MODEL BUILDING------------------------------------------------------#
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report,confusion_matrix

# # x and y is define 
y=df["job_crack"]

x = df[
    [
        "study_hours_per_day",
        "consistency_score",
        "revision_count",
        "test_scores",
        "efficiency_score",
        "mental_score",
        "study_consistency",
        "stress_impact"
    ]
]
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42,stratify=y)
print("x train shape",x_train)
print("x test shape ",x_test)
print("y train shape ",y_train)
print("y test shape ",y_test)


# decision tree model
df_model=RandomForestClassifier(n_estimators=100,random_state=42,max_depth=7,min_samples_leaf=3,min_samples_split=8,class_weight="balanced")

df_model.fit(x_train,y_train)
predict=df_model.predict(x_test)

print("random forest  accuracy : ",accuracy_score(y_test,predict))

# classification report
print("classification report : ",classification_report(y_test,predict))

cm=confusion_matrix(y_test,predict)
print("confusion matrix is : ",cm)

# roc and auc curved
from sklearn.metrics import roc_auc_score,roc_curve
prob=df_model.predict_proba(x_test)[:,1]
print("your auc score is :",roc_auc_score(y_test,prob))

import joblib

save_path_model = r"E:\VISHAKHA PYTHON ALL IMPORTANT DATA VERY IMPORTANT DATA\Vishakha ml small project\mindtrackai\processed\rf_model.pkl"
save_path_features = r"E:\VISHAKHA PYTHON ALL IMPORTANT DATA VERY IMPORTANT DATA\Vishakha ml small project\mindtrackai\processed\features.pkl"

print("Features used:", x.columns.tolist())
print("Total features:", x.shape[1])

joblib.dump(df_model, save_path_model)
joblib.dump(x.columns.tolist(), save_path_features)

print("Model saved at:", save_path_model)
print("Features saved at:", save_path_features)