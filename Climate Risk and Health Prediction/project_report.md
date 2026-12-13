# Climate Risk and Health Prediction Using Machine Learning

## 1. Introduction

Climate change and temperature variability are important public health concerns because environmental conditions can influence health outcomes and mortality patterns. Understanding the characteristics of deaths classified as temperature-sensitive may help identify patterns relevant to climate and health research. Machine learning provides a means of examining relationships between demographic, geographical, temporal and meteorological variables and predicting existing classifications within a dataset.

This project investigated the distribution of temperature-sensitive death records and developed machine-learning models to predict the binary variable `is_climate_sensitive`. The analysis examined age, gender, geographical zone, date of death, temperature measurements, precipitation and location coordinates. Exploratory data analysis, statistical testing, feature engineering and predictive modelling were used to investigate the dataset and compare model performance.

The primary objectives were to examine the characteristics of temperature-sensitive records, identify potentially informative predictors, compare the predictive performance of different classification algorithms and generate predictions for an independent test dataset.

## 2. Dataset and Data Preparation

The project used two datasets: a training dataset containing 3,146 records and a test dataset containing 1,030 records. The training dataset included the target variable, `is_climate_sensitive`, whereas the test dataset did not contain target labels.

The predictor variables included age, gender, geographical zone, date of death, average, minimum and maximum temperatures, precipitation, latitude, longitude and location. The target variable was binary, with 1 representing a record labelled temperature-sensitive and 0 representing a record not labelled temperature-sensitive.

Initial data-quality assessment identified no missing or invalid values in the dataset. Therefore, no records were excluded because of missingness or invalid data. The training dataset contained approximately 65.1% temperature-sensitive records and 34.9% non-temperature-sensitive records, indicating an imbalance between the two classes.

Feature engineering was performed to extract the year and month of death from `deathdate`. Temperature range was calculated as the difference between maximum and minimum temperatures. The geographical zone variable was standardised by trimming unnecessary spaces, converting text to lowercase and replacing spaces or hyphens with underscores where necessary.

The maximum temperature variable was excluded from the final candidate feature set because of its strong correlation with average temperature (r = 0.916) and temperature range (r = 0.860). This reduced the inclusion of highly correlated temperature measurements in the model.

The final feature set comprised geographical zone, gender, age, average temperature, minimum temperature, precipitation, latitude, longitude, death year, death month and temperature range.

## 3. Exploratory Data Analysis

### 3.1 Distribution of temperature-sensitive records by age group

Age was examined to determine how temperature-sensitive classifications were distributed across different age groups. Four categories were created: under 18 years, 18–39 years, 40–59 years, and 60 years and above.

The under-18 age group contained the largest number of records and the highest proportion classified as temperature-sensitive. Of the 1,872 records in this group, 1,536 (82.05%) were classified as temperature-sensitive. Among individuals aged 18–39 years, 177 of 339 records (52.21%) were temperature-sensitive. For those aged 40–59 years, 140 of 289 records (48.44%) were classified as temperature-sensitive. In the group aged 60 years and above, 194 of 646 records (30.03%) were classified as temperature-sensitive.

These findings demonstrate that the distribution of target classifications varied across age groups. Although individuals aged 60 years and above had the second-highest number of temperature-sensitive records, their within-group proportion was the lowest among the four age categories. This distinction illustrates why examining percentages alongside absolute counts is important when comparing groups of different sizes.

### 3.2 Association between age group and temperature-sensitive classification

A chi-square test of independence was performed to assess whether age group was associated with the binary target classification.

The test demonstrated a statistically significant association between age group and temperature-sensitive classification, χ²(3, N = 3,146) = 646.229, p < 0.001. Cramér’s V was 0.453, indicating a substantial association between the variables.

The result provides statistical evidence that the distribution of temperature-sensitive and non-temperature-sensitive classifications differed across age groups. The finding is consistent with the descriptive analysis, which showed a higher proportion of temperature-sensitive records among individuals under 18 years and a lower proportion among those aged 60 years and above.

However, this association does not establish a causal relationship between age and temperature-sensitive mortality. Because the dataset contains death records without population denominators, the percentages cannot be interpreted as age-specific mortality rates or as direct measures of mortality risk.

### 3.3 Average temperature and target classification

Average temperature was examined in relation to the target variable. Exploratory analysis showed no noticeable difference in average temperature between records classified as temperature-sensitive and those classified as non-temperature-sensitive.

This observation suggests that average temperature alone did not clearly distinguish the two target groups in the available dataset. However, a lack of an obvious descriptive difference does not establish that temperature is unrelated to the target. Other temperature measures, temporal patterns, interactions and the method used to assign the target classification may influence the relationship.

A feature-ablation comparison was also performed to investigate the predictive contribution of selected temperature variables. The full Random Forest model achieved a validation ROC-AUC of 0.826, compared with 0.827 after removing average temperature, minimum temperature and temperature range. The negligible difference indicated that these features contributed little additional discriminatory performance in that particular validation experiment.

This result should be interpreted as a finding about predictive performance in the current dataset rather than evidence that temperature has no effect on health or mortality.

### 3.4 Geographical zone and target classification

The dataset contained 1,972 records from rural areas and 1,174 records from peri-urban areas. Exploratory analysis showed no noticeable difference in the distribution of geographical zones between the temperature-sensitive and non-temperature-sensitive groups.

Consequently, the available descriptive findings did not suggest a clear separation between the target groups based on rural or peri-urban classification. Nevertheless, the absence of an obvious difference does not establish statistical equivalence between the groups. Formal testing and multivariable analysis would be required to investigate whether zone is independently associated with the target classification.

Furthermore, the geographical categories in this dataset should not automatically be generalised to other populations or regions.

### 3.5 Monthly distribution of temperature-sensitive records

The distribution of temperature-sensitive records was also examined across the 12 months of the year. Monthly proportions varied, ranging from approximately 59.7% in March to 69.3% in January. November also had a relatively high proportion, at approximately 69.0%.

A chi-square test of independence was performed to examine the association between month of death and target classification. The result was not statistically significant, χ²(11) = 11.922, p = 0.370.

Therefore, the analysis did not provide sufficient evidence of an association between month of death and temperature-sensitive classification at the 5% significance level. Although descriptive differences were observed between months, these differences could reflect variation in record counts rather than a systematic monthly association.

## 4. Machine-Learning Methodology

### 4.1 Data splitting and preprocessing

The training dataset was divided into training and validation subsets using an 80:20 split, with stratification to preserve the target-class distribution. A random state of 42 was used to support reproducibility.

The validation subset contained 630 records, comprising 220 non-temperature-sensitive records and 410 temperature-sensitive records.

A preprocessing pipeline was developed for logistic regression. Numerical variables were standardised using `StandardScaler`, while categorical variables were converted into numerical representations using one-hot encoding. The pipeline also included median imputation for numerical variables and most-frequent imputation for categorical variables. Although the dataset contained no missing values, these preprocessing steps were retained as safeguards in the modelling workflow.

The categorical encoding used `OneHotEncoder` with `handle_unknown="ignore"` and `drop="first"`. The logistic regression model was configured with a maximum of 1,000 iterations to support convergence.

### 4.2 Models evaluated

Three classification algorithms were evaluated:

1. **Logistic Regression:** Used as a statistical classification approach capable of modelling relationships between predictors and the probability of the target class.
2. **Random Forest:** An ensemble of decision trees capable of modelling nonlinear relationships and interactions between predictors.
3. **Gradient Boosting:** A boosting-based classification approach that builds successive learners to improve predictive performance.

The models were evaluated using accuracy, precision, recall, F1-score and the area under the receiver operating characteristic curve (ROC-AUC). These metrics were considered together because no single metric fully describes classification performance, particularly when the target classes are imbalanced.

## 5. Results of Machine-Learning Models

### 5.1 Comparative model performance

The validation results are presented in Table 1.

**Table 1. Comparative performance of machine-learning classification models**

| Model | Accuracy | Precision (class 1) | Recall (class 1) | F1-score (class 1) | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.760 | 0.769 | 0.902 | 0.831 | 0.825 |
| Random Forest | 0.749 | 0.862 | 0.732 | 0.792 | 0.826 |
| Gradient Boosting | 0.749 | 0.783 | 0.851 | 0.815 | 0.817 |

*Note: Class 1 represents records labelled temperature-sensitive. All metrics were calculated on the same validation subset.*

Logistic Regression achieved the highest accuracy (0.760), recall for class 1 (0.902) and class-1 F1-score (0.831). Its recall indicates that it correctly identified a high proportion of the temperature-sensitive records in the validation subset.

Random Forest achieved the highest precision for class 1 (0.862) and the highest ROC-AUC (0.826), although its recall was lower than that of Logistic Regression. This indicates that its positive predictions were more precise, but it missed a larger proportion of the records labelled temperature-sensitive.

Gradient Boosting achieved an accuracy of 0.749, class-1 recall of 0.851 and class-1 F1-score of 0.815. Its performance was between that of Logistic Regression and Random Forest on several measures, although its ROC-AUC was the lowest of the three models.

Overall, the models showed broadly similar ROC-AUC values, ranging from 0.817 to 0.826. This suggests that their ability to discriminate between the two target classes was comparable on the validation data.

### 5.2 Selection of the final candidate model

Logistic Regression was selected as the final candidate model because it achieved the highest accuracy, class-1 recall and class-1 F1-score among the three evaluated algorithms.

The choice was based on the overall balance of these metrics rather than on superiority across every measure. Random Forest achieved a slightly higher ROC-AUC and substantially higher class-1 precision. Therefore, the preferred model depends partly on the relative importance of correctly identifying temperature-sensitive records versus limiting false-positive predictions.

Because the target-class assignment process is not documented, the model should be regarded as a classifier of existing labels rather than a validated tool for predicting actual temperature-related deaths.

### 5.3 Detailed performance of Logistic Regression

The classification report and confusion matrix for Logistic Regression provided additional information about the model's performance.

**Table 2. Classification performance of the selected Logistic Regression model**

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Class 0: Not temperature-sensitive | 0.73 | 0.50 | 0.59 | 220 |
| Class 1: Temperature-sensitive | 0.77 | 0.90 | 0.83 | 410 |
| Macro average | 0.75 | 0.70 | 0.71 | 630 |
| Weighted average | 0.76 | 0.76 | 0.75 | 630 |

The confusion matrix was:

| Actual class | Predicted class 0 | Predicted class 1 |
|---|---:|---:|
| Class 0 | 109 | 111 |
| Class 1 | 40 | 370 |

The model correctly classified 370 of the 410 temperature-sensitive records and 109 of the 220 non-temperature-sensitive records. It incorrectly classified 40 temperature-sensitive records as class 0 and 111 non-temperature-sensitive records as class 1.

These results demonstrate that Logistic Regression favoured identifying the temperature-sensitive class, achieving a recall of approximately 90%. However, its recall for class 0 was only 50%, indicating difficulty identifying non-temperature-sensitive records.

This limitation is important when interpreting the model's overall accuracy. A model that performs well for one class may still make a substantial number of errors for the other. Further threshold evaluation, class-specific error analysis and external validation would be needed before considering any practical application.

## 6. Test Dataset Predictions

Following model comparison, the selected Logistic Regression pipeline was fitted to the full training dataset containing 3,146 labelled records. Predictions were then generated for the 1,030 records in the independent test dataset.

The predictions were saved in `climate_risk_predictions.csv`, containing the `ID` field and the predicted `is_climate_sensitive` label.

Because the test dataset did not contain ground-truth target labels, its accuracy, precision, recall, F1-score and ROC-AUC could not be calculated. The reported performance therefore refers to the validation subset, not to the independent test dataset.

The prediction file represents the model's classifications of the test records. These predictions should not be interpreted as confirmed outcomes or as evidence that temperature caused the recorded deaths.

## 7. Limitations

Several limitations should be considered when interpreting the findings.

First, the method used to determine whether a record was temperature-sensitive was not documented in the available dataset. The models therefore learned patterns associated with the supplied labels. They did not establish whether temperature caused or contributed to individual deaths.

Second, the dataset contained death records but no population denominators. Consequently, the proportions calculated within age groups describe the distribution of classifications among recorded deaths and cannot establish population-level mortality rates or comparative mortality risks.

Third, the age-group analysis demonstrated a statistically significant association, but the chi-square test did not adjust for other variables. Differences in age-group composition, time, geography and other characteristics may contribute to the observed relationship. A multivariable analysis would be required to examine whether age remains independently associated with the target.

Fourth, average temperature showed no noticeable descriptive difference between target groups, and removing selected temperature features did not improve or reduce ROC-AUC meaningfully. These findings concern predictive performance in the current dataset and should not be generalised into conclusions about the broader health effects of temperature.

Fifth, the validation results showed that Logistic Regression identified temperature-sensitive records more successfully than non-temperature-sensitive records. This class-specific performance suggests that further model assessment is necessary, especially if correctly identifying both classes is important.

Finally, the analysis was based on a single training dataset and one validation split. Additional validation, including evaluation on data from other periods or geographical settings, would be needed to assess the generalisability of the models.

## 8. Conclusion

This project investigated the characteristics of temperature-sensitive death records and developed machine-learning models to predict the supplied binary classification. Exploratory analysis identified notable differences in the distribution of target classifications across age groups. Individuals under 18 years had the highest proportion of temperature-sensitive records (82.05%), whereas individuals aged 60 years and above had the lowest (30.03%). The association between age group and target classification was statistically significant, χ²(3, N = 3,146) = 646.229, p < 0.001, with a Cramér's V of 0.453.

In contrast, average temperature and geographical zone showed no noticeable descriptive differences between the target groups. The monthly analysis also did not identify a statistically significant association between month of death and target classification (p = 0.370).

Of the three evaluated machine-learning models, Logistic Regression achieved the highest accuracy (0.760), class-1 recall (0.902) and class-1 F1-score (0.831), while Random Forest achieved the highest ROC-AUC (0.826) and class-1 precision (0.862). Logistic Regression was selected as the final candidate based on its overall performance and ability to identify records labelled temperature-sensitive. Nevertheless, its lower recall for class 0 highlighted an important limitation.

The project demonstrates the usefulness of exploratory data analysis, statistical testing and machine learning for investigating patterns in climate and health datasets. However, the results establish associations with the available classifications rather than causal effects of temperature on mortality. Further analysis, clarification of the target-label methodology and external validation are required before the findings can support broader public health conclusions.
