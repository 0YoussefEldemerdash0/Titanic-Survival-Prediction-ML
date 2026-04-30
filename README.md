# 🚢 Titanic - Machine Learning from Disaster

This project provides a comprehensive solution for the Titanic survival prediction challenge. It demonstrates a full data science pipeline, from advanced feature engineering to ensemble learning, achieving robust predictive performance.

## 📊 Performance Comparison
The following table summarizes the performance of various models after fine-tuning and cross-validation:

| Model Name | Validation Acc | Mean CV Acc (10-fold) |
| :--- | :---: | :---: |
| **XGBoost** | **0.8603** | **0.8429** |
| Random Forest | 0.8268 | 0.8295 |
| Decision Tree | 0.8268 | 0.8283 |
| Voting Classifier | 0.8212 | 0.8294 |
| SVM | 0.8101 | 0.8294 |
| Logistic Regression | 0.8045 | 0.8238 |

> **Note:** The XGBoost model was selected as the best performing model for final predictions on the test dataset.

## 🛠️ Key Technical Features
* **Advanced Feature Engineering**: Created impactful interactions such as `Sex_Class` and extracted social status through `Title` mapping.
* **Robust Imputation**: Handled missing age values by using the median of grouped titles to maintain data integrity.
* **Outlier Management**: Applied logarithmic transformations to `Fare` and handled zero-value records.
* **Hyperparameter Tuning**: Utilized `GridSearchCV` to optimize parameters for every individual model.
* **Ensemble Learning**: Implemented a `VotingClassifier` (Soft Voting) to aggregate the strengths of different algorithms.

## 👥 Team Contributors

### **Youssef Eldemerdash (Project Lead)**
* **Feature Engineering**: Designed and implemented complex features (`Sex_Class`, `Title`, `IsAlone`, `Fare` log transformation).
* **Model Implementation**: Developed and tuned the **SVM**, **Random Forest**, **XGBoost**, and **Voting Classifier** models.
* **Comparative Analysis**: Performed a detailed evaluation and benchmarking of all models to identify the optimal predictor.

### **Collaborators**
* **Hamza & Hazem**: Managed the primary Preprocessing, Data Cleaning, and initial Feature Encoding.
* **Mohamed Waheed & Mohamed Abd Elhaleam**: Conducted the Exploratory Data Analysis (EDA) and created survival-based visualizations.
* **Khaled Ramzy**: Developed and optimized the **Logistic Regression** baseline model.
* **Youssef**: Developed and optimized the **Decision Tree** model.

## 🚀 Installation & Usage
1. Clone this repository:
   ```bash
   git clone [https://github.com/YourUsername/Titanic-Survival-Prediction.git](https://github.com/YourUsername/Titanic-Survival-Prediction.git)
