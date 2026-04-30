import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report

# =====================================================================
# Task 1 (Hamza) & Task 2 (Hazem) + [Enhanced by Leader] - Preprocessing
# =====================================================================
def master_preprocessing(df, scaler=None, is_train=True):
    # Youssef eldemerdash 
    # Extracting (titles)
    df['Title'] = df['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False)
    df['Title'] = df['Title'].replace(['Lady', 'Countess','Capt', 'Col','Don', 'Dr', 'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona', 'Mme', 'Ms', 'Mlle'], 'Elite')
    title_mapping = {"Mr": 1, "Miss": 2, "Mrs": 3, "Master": 4, "Elite": 5}
    df['Title'] = df['Title'].map(title_mapping).fillna(0)

    # Impute Age بناءً على متوسط اللقب (Leader)
    # df['Age'] = df['Age'].fillna(df['Age'].mean()) (Hamza)
    df["Age"] = df.groupby("Title")["Age"].transform(lambda x: x.fillna(x.median()))

    # --- (Hamza & Hazem Tasks Integrated) ---
    # Family Engineering (Task 2 & Leader Enhancement)
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
    
    # Fare Handling (Leader)
    df['Fare'] = df['Fare'].replace(0, df['Fare'].median())
    df['Fare'] = df['Fare'].apply(np.log1p)  

    # Encoding (Hazem & Eldemerdash)
    df['Sex'] = df['Sex'].map({'male': 0, 'female': 1}) # (Hazem )
    df['Sex_Class'] = df['Sex'] * df['Pclass'] #  ( Youssef eldemerdash )
    
    # Handling Embarked (Hamza)
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0]) #(hamza)
    port_dummies = pd.get_dummies(df['Embarked'], prefix='Port', dtype=int) 
    df = pd.concat([df, port_dummies], axis=1)
    # df = pd.get_dummies(df, columns=['Embarked'], prefix='Port', dtype=int) # (Hazem)


    # Dropping Columns (Hamza & Eldemerdash )
    drop_cols = ['Name', 'Ticket', 'Cabin', 'PassengerId' , 'Embarked' , 'SibSp', 'Parch'] # ()
    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)

    # Scaling (Hazem)
    target_cols = ['Age', 'Fare']
    if is_train:
        scaler = StandardScaler()
        df[target_cols] = scaler.fit_transform(df[target_cols])
        return df, scaler
    else:
        df[target_cols] = scaler.transform(df[target_cols])
        return df

# Data preparing 
train_raw = pd.read_csv("Titanic_train.csv")
test_raw = pd.read_csv("Titanic_test.csv")
train_df, my_scaler = master_preprocessing(train_raw, is_train=True)
test_df = master_preprocessing(test_raw, scaler=my_scaler, is_train=False)

X = train_df.drop("Survived" , axis=1)
y = train_df["Survived"]
X_train , X_val , y_train , y_val = train_test_split(X , y , test_size=0.2 , random_state=42)

# ============================================
# Task 3 (Mohamed Waheed) & Task 4 (Mohamed Abd Elhaleam) - EDA
# ============================================

# Survival vs Sex (Waheed)
plt.figure(figsize=(6,4))
sns.barplot(x=train_df['Sex'], y=train_df['Survived'])
plt.title('Survival Rate by Sex')
plt.show()

# Survival vs Pclass

plt.figure(figsize=(6,4))
sns.barplot(x='Pclass', y='Survived', data=train_df)

plt.title('Survival Rate by Passenger Class')
plt.show()

# Survival vs Fare

plt.figure(figsize=(6,4))
sns.boxplot(x='Survived', y='Fare', data=train_df)

plt.title('Fare Distribution by Survival')
plt.show()

# Age vs Survival (Abd Elhaleam)
plt.figure(figsize=(8,5))
sns.histplot(data=train_df, x="Age", hue="Survived", bins=30, kde=True)
plt.title("Age Distribution vs Survival")
plt.show()

# Family Size vs Survival (Abd Elhaleam)
plt.figure(figsize=(6,4))
sns.barplot(x=train_df['FamilySize'], y=train_df['Survived'])
plt.title("Family Size vs Survival")
plt.show()

# Age Groups
sns.barplot(x="Age", y="Survived", data=train_df )
plt.title("Age Group vs Survival")
plt.show()


# Insights
print("""
- Small families had higher survival chances
- Children survived more than other age groups
- Large families or alone passengers had lower survival
""")

# ============================================
# Task 5 (Khaled Ramzy) - Logistic Regression
# ============================================
log_model = LogisticRegression(solver='liblinear') 

param_grid = {
    'C': [0.01, 0.1, 1, 10, 100],         
    'max_iter': [100, 200, 500, 1000]      
}

grid_search = GridSearchCV(estimator=log_model, param_grid=param_grid, cv=5, scoring='accuracy')
grid_search.fit(X_train, y_train)

best_params = grid_search.best_params_
best_log = grid_search.best_estimator_

y_pred = best_log.predict(X_val)
val_accuracy = accuracy_score(y_val, y_pred)

# print("--- Task 5 Results (Logistic Regression) ---")
# print(f"Best Hyperparameters (C & max_iter): {best_params}")
# print(f"Validation Accuracy: {val_accuracy * 100:.2f}%")
# print("\nDetailed Report:")
# print(classification_report(y_val, y_pred))

# ============================================
# Task 6 (Youssef) - Decision Tree
# ============================================
tree_model = DecisionTreeClassifier(random_state=42)

param_grid = {
    'max_depth': [3, 5, 7, 10], 
    'min_samples_split': [2, 5, 10]    
}

grid_search = GridSearchCV(estimator=tree_model, param_grid=param_grid, cv=5, scoring='accuracy')
grid_search.fit(X_train, y_train)

best_params = grid_search.best_params_
best_tree = grid_search.best_estimator_

y_pred = best_tree.predict(X_val)
val_accuracy = accuracy_score(y_val, y_pred)

# print("--- Task 6 Results (Decision Tree) ---")
# print(f"Best Hyperparameters: {best_params}")
# print(f"Validation Accuracy: {val_accuracy * 100:.2f}%")
# print("\nDetailed Report:")
# print(classification_report(y_val, y_pred))

# =====================================================================
# Task 7 (Youssef Eldemerdash) - SVM (Tuned)
# =====================================================================
params_svm = {"C": [0.1, 1, 10, 100], "gamma": [0.1, 0.01, "scale"], "kernel": ["rbf"]}
grid_svm = GridSearchCV(SVC(probability=True), params_svm, cv=5)
grid_svm.fit(X_train, y_train)
best_svm = grid_svm.best_estimator_
# print(f"SVM Acc: {accuracy_score(y_val, best_svm.predict(X_val)):.4f}")

# =====================================================================
# [YOussef Eldemerdash 's Special Task] - Advanced Models (RF, XGB, Voting)
# =====================================================================
# 1. Random Forest (Leader)
grid_rf = GridSearchCV(RandomForestClassifier(random_state=42), 
                       {'n_estimators': [100, 200], 'max_depth': [7, 10]}, cv=5)
grid_rf.fit(X_train, y_train)
best_rf = grid_rf.best_estimator_

# 2. XGBoost (Leader)
grid_xgb = GridSearchCV(XGBClassifier(random_state=42, eval_metric='logloss'), 
                        {'n_estimators': [100, 200], 'learning_rate': [0.05, 0.1]}, cv=5)
grid_xgb.fit(X_train, y_train)
best_xgb = grid_xgb.best_estimator_

# 3. Voting Classifier (Leader)
voting_clf = VotingClassifier(
    estimators=[('lr', best_log), ('dt', best_tree), ('rf', best_rf), ('xgb', best_xgb), ('svm', best_svm)],
    voting='soft'
)
voting_clf.fit(X_train, y_train)

# =====================================================================
# Final Comparison Table (The Master Result)
# =====================================================================
final_models = {
    "Logistic Regression": best_log,
    "Decision Tree": best_tree,
    "SVM": best_svm,
    "Random Forest": best_rf,
    "XGBoost": best_xgb,
    "Voting Classifier": voting_clf
}

print("\n" + "="*60)
print(f"{'Model Name':<25} | {'Validation Acc':<15} | {'Mean CV Acc':<15}")
print("-" * 60)
for name, model in final_models.items():
    acc = accuracy_score(y_val, model.predict(X_val))
    cv_mean = cross_val_score(model, X, y, cv=10).mean()
    print(f"{name:<25} | {acc:<15.4f} | {cv_mean:<15.4f}")
print("="*60)


# ================= The best model ====================


models = {
    'Logistic': best_log,
    'Tree': best_tree,
    'SVM': best_svm , 
    "RS" : best_rf ,
    'XGB' : best_xgb,
    'voting' : voting_clf
    }
best_model_name = max(models, key=lambda k: accuracy_score(y_val, models[k].predict(X_val)))
print(f"\n Best Model for this project is: {best_model_name}")

# Final prediction on test_data 
final_preds = models[best_model_name].predict(test_df)
# print(final_preds) ; 
