# Workplace Productivity Analysis

## 1. Project Overview

This project investigates how workplace environmental conditions and organizational factors relate to team productivity.

The main objective is to identify groups of teams with similar workplace environments using **Unsupervised Learning**, and then investigate whether these environmental groups contribute to explaining productivity using **Statistical Modeling**.

The project is divided into three main stages:

1. Workplace Environment Clustering
2. Initial Regression Model and Statistical Diagnostics
3. Final Regression Model and Feature Selection

---

## 2. Dataset Description

The dataset contains information about 1,000 teams, including workplace environmental conditions, organizational characteristics, and productivity scores.

### Workplace Environment Features

These variables are used for clustering:

| Feature | Description |
|---|---|
| noise_level_db | Workplace noise level |
| light_exposure_lux | Light exposure |
| temperature_c | Workplace temperature |
| crowding_index | Workplace crowding level |
| meeting_hours | Number of meeting hours |
| remote_work_pct | Percentage of remote work |
| green_space_score | Green space availability |
| break_area_score | Break area quality |

### Productivity and Organizational Features

These variables are used in regression analysis:

- productivity_score
- team_seniority
- project_complexity
- deadline_pressure
- team_size
- manager_support_score
- training_hours

---

## 3. Technologies & Libraries

The project was implemented using Python and the following libraries:

| Library | Purpose |
|---|---|
| Pandas | Data manipulation and analysis |
| Scikit-learn | Standardization and K-Means clustering |
| Matplotlib | Data visualization |
| SciPy | Statistical tests |
| Statsmodels | Linear regression and model diagnostics |

---

# 4. Project Workflow

## Part 1: Workplace Environment Clustering

### 4.1 Data Preparation

The required libraries were imported, and the dataset was loaded using Pandas.

The initial stage focused on understanding the dataset and preparing it for further analysis.

```python
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

df = pd.read_csv('workplace_productivity.csv')
df.head(7)
```

### 4.2 Feature Selection

Eight environmental variables were selected to identify teams with similar workplace conditions.

```python
cluster_vars = [
    'noise_level_db',
    'light_exposure_lux',
    'temperature_c',
    'crowding_index',
    'meeting_hours',
    'remote_work_pct',
    'green_space_score',
    'break_area_score'
]

X = df[cluster_vars].values
```

### 4.3 Data Standardization

Since the selected features have different measurement scales, StandardScaler was applied.

Standardization transforms the variables to have approximately zero mean and unit variance.

This prevents variables with larger numerical scales from disproportionately influencing distance calculations in K-Means.

```python
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### 4.4 Determining the Number of Clusters

To evaluate different clustering configurations, K-Means was tested with values of K ranging from 2 to 6.

Two evaluation metrics were used:

- **Silhouette Score:** Measures how well-separated the clusters are.
- **Inertia:** Measures the within-cluster sum of squared distances.

```python
from sklearn.metrics import silhouette_score

for k in range(2, 7):
    km = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = km.fit_predict(X_scaled)

    print(
        f"k={k}: silhouette={silhouette_score(X_scaled, labels):.4f}, "
        f"inertia={km.inertia_:.1f}"
    )
```

### Evaluation Results

| K | Silhouette Score | Inertia |
|---|---:|---:|
| 2 | 0.0960 | 7214.3 |
| 3 | 0.0923 | 6679.3 |
| 4 | 0.0899 | 6289.7 |
| 5 | 0.0959 | 5955.7 |
| 6 | 0.0957 | 5712.9 |

**Why were 3 clusters selected?**

Although K=2 achieved the highest Silhouette Score, the difference between the scores was relatively small.

Three clusters were selected as a practical compromise between statistical evaluation and interpretability.

The objective was to identify meaningful workplace groups rather than create too many difficult-to-interpret categories.

It is important to note that the relatively low Silhouette Scores indicate weak cluster separation.

### 4.5 Applying K-Means Clustering

After selecting K=3, the final clustering model was fitted.

```python
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

df['cluster_label'] = kmeans.fit_predict(X_scaled)

df['cluster_label'].value_counts()
```

### Cluster Distribution

| Cluster | Number of Teams |
|---|---:|
| 0 | 341 |
| 1 | 329 |
| 2 | 330 |
| **Total** | **1000** |

### 4.6 Cluster Interpretation

To make the results easier to understand, meaningful names were assigned to the clusters.

```python
cluster_names = {
    0: 'On-site - High Amenity',
    1: 'Remote - Meeting Heavy',
    2: 'Low Meeting - Low Amenity'
}

df['cluster_name'] = df['cluster_label'].map(cluster_names)
```

The three identified groups are:

| Cluster | Name | Description |
|---|---|---|
| 0 | On-site - High Amenity | Teams associated with on-site work and better workplace amenities |
| 1 | Remote - Meeting Heavy | Teams characterized by more remote work and meeting activity |
| 2 | Low Meeting - Low Amenity | Teams characterized by fewer meetings and lower workplace amenities |

These names are descriptive interpretations of the cluster profiles.

### 4.7 Cluster Profiling

The mean of the eight environmental variables was calculated for each cluster.

```python
cluster_profile = df.groupby('cluster_label')[cluster_vars].mean().round(2)
```

A summary table was also created to combine cluster sizes, names, and environmental characteristics.

```python
summary = df.groupby('cluster_label').agg(
    count=('cluster_label', 'size'),
    name=('cluster_name', 'first')
).join(cluster_profile)
```

This analysis helps explain the characteristics of each workplace group.

---

# Part 2: Initial Regression Model

## 5. Initial OLS Regression

After identifying the workplace groups, the next objective was to investigate whether workplace environment clusters contribute to explaining team productivity.

An Ordinary Least Squares (OLS) regression model was developed.

The dependent variable was:

- `productivity_score`

The independent variables were:

- `cluster_label`
- `team_seniority`
- `project_complexity`
- `deadline_pressure`
- `team_size`
- `manager_support_score`
- `training_hours`

Cluster labels were treated as categorical variables using `C(cluster_label)`.

```python
import statsmodels.formula.api as smf

model = smf.ols(
    'productivity_score ~ C(cluster_label) + team_seniority + '
    'project_complexity + deadline_pressure + team_size + '
    'manager_support_score + training_hours',
    data=df
).fit()

print(model.summary())
```

### 5.1 Initial Model Results

Key results:

| Metric | Value |
|---|---:|
| R-squared | 0.321 |
| Adjusted R-squared | 0.315 |
| F-statistic | 58.45 |
| Observations | 1000 |

The model explains approximately 32.1% of the variation in productivity scores.

### 5.2 Coefficient Interpretation

The initial regression results indicated that:

| Variable | Coefficient | Interpretation |
|---|---:|---|
| Project Complexity | -0.3459 | Higher complexity is associated with lower productivity |
| Deadline Pressure | -0.8003 | Higher deadline pressure is associated with lower productivity |
| Manager Support | +0.8158 | Greater managerial support is associated with higher productivity |
| Training Hours | +0.2103 | More training hours are associated with higher productivity |

Other variables, including team seniority and team size, did not show statistically significant coefficients at the 0.05 significance level.

For the categorical cluster variable, Cluster 2 showed a statistically significant negative coefficient relative to the reference category (Cluster 0).

---

## 6. Model Diagnostics

Before interpreting the regression results, the main statistical assumptions were evaluated.

### 6.1 Residuals vs Fitted Plot

The residuals were plotted against the fitted values to investigate:

- Linearity
- Homoscedasticity
- Potential systematic residual patterns

```python
import matplotlib.pyplot as plt

plt.scatter(model.fittedvalues, model.resid, alpha=0.5)

plt.axhline(0, color='red', linestyle='--')

plt.xlabel('Fitted Values')
plt.ylabel('Residuals')
plt.title('Residuals vs Fitted')

plt.show()
```

The residuals appeared reasonably scattered around zero without a strong visible pattern.

### 6.2 Normal Q-Q Plot

A Q-Q plot was generated to evaluate the normality of residuals.

```python
import scipy.stats as stats

stats.probplot(model.resid, dist="norm", plot=plt)

plt.title('Normal Q-Q Plot')
plt.show()
```

Most points followed the reference line, with minor deviations in the tails.

This suggests that the residual distribution is approximately normal.

### 6.3 Shapiro-Wilk Test

The Shapiro-Wilk test was used to evaluate residual normality.

```python
from scipy.stats import shapiro

print("Shapiro-Wilk p-value:", shapiro(model.resid)[1])
```

**Result:**

`p-value = 0.1725`

Since the p-value is greater than 0.05, the null hypothesis of normality was not rejected.

### 6.4 Breusch-Pagan Test

The Breusch-Pagan test was used to investigate heteroscedasticity.

```python
from statsmodels.stats.diagnostic import het_breuschpagan

print(
    "Breusch-Pagan p-value:",
    het_breuschpagan(model.resid, model.model.exog)[1]
)
```

**Result:**

`p-value = 0.3775`

Since the p-value is greater than 0.05, there was insufficient evidence of heteroscedasticity.

### 6.5 Multicollinearity Analysis (VIF)

Variance Inflation Factor (VIF) was calculated to investigate multicollinearity among the independent variables.

```python
from statsmodels.stats.outliers_influence import variance_inflation_factor

vif = pd.DataFrame({
    'Variable': model.model.exog_names,
    'VIF': [
        variance_inflation_factor(model.model.exog, i)
        for i in range(model.model.exog.shape[1])
    ]
})

print(vif)
```

The VIF values for the independent variables were close to 1, indicating no concerning multicollinearity.

---

# Part 3: Final Regression Model

## 7. Model Simplification

After evaluating the initial regression model, some variables did not demonstrate statistically significant contributions.

Therefore, a simpler model was developed by removing:

- `team_seniority`
- `team_size`

The objective was to create a more parsimonious model while maintaining its explanatory performance.

The final model retained:

- `C(cluster_label)`
- `project_complexity`
- `deadline_pressure`
- `manager_support_score`
- `training_hours`

## 8. Final Model Diagnostics

The statistical assumptions were evaluated again using the final model.

### Results

| Statistical Test | p-value | Interpretation |
|---|---:|---|
| Shapiro-Wilk | 0.1814 | No significant evidence against normality |
| Breusch-Pagan | 0.3430 | No significant evidence of heteroscedasticity |

Both tests produced p-values greater than 0.05.

Therefore, the final model showed no significant evidence of violations of these two assumptions.

## 9. Final Model Interpretation

The final regression analysis highlighted several important relationships.

### Deadline Pressure

Higher deadline pressure was associated with lower productivity.

The estimated coefficient was approximately -0.80.

### Manager Support

Greater managerial support was associated with higher productivity.

The estimated coefficient was approximately +0.81.

### Training Hours

Training hours showed a positive relationship with productivity.

The estimated effect of an additional 10 training hours was:

**Approximately +2.10 productivity points.**

### Workplace Environment Clusters

Cluster 2 (Low Meeting - Low Amenity) showed approximately 1.75 points lower productivity compared with the reference cluster (Cluster 0), holding other variables constant.

This suggests that workplace environment groups may contribute to explaining productivity differences.

---

# 10. Feature Selection Strategies

Several approaches can be considered for further feature selection and model optimization:

1. **Stepwise Selection:** Selecting variables based on criteria such as AIC or BIC.
2. **LASSO Regression:** Applying regularization with cross-validation to identify important predictors.
3. **Manual Selection:** Evaluating statistical significance, model performance, and VIF values.

The project primarily used statistical significance and model simplification to develop the final regression model.

---

# 11. Key Findings

The main findings of this project are:

- K-Means identified three workplace environment groups.
- Workplace environment variables were standardized before clustering.
- The selected clusters provided a practical way to categorize teams based on environmental similarities.
- The initial OLS model explained approximately 32.1% of productivity variation.
- Deadline pressure and project complexity were negatively associated with productivity.
- Managerial support and training hours were positively associated with productivity.
- The final model retained the relevant predictors while removing two statistically non-significant variables.
- Statistical diagnostics did not indicate significant problems with residual normality or heteroscedasticity.

## 12. Conclusion

This project demonstrates how unsupervised learning and statistical modeling can be combined to investigate workplace productivity.

First, K-Means clustering was used to discover groups of teams with similar environmental conditions.

Then, OLS regression was applied to investigate the relationship between workplace environment groups, organizational factors, and productivity.

The results highlight the importance of managerial support, employee training, project complexity, and deadline pressure when studying team productivity.

Overall, the project provides a structured approach to workplace segmentation and productivity analysis using Python, Machine Learning, and Statistical Analysis.

---

## 13. Project Files

| File | Description |
|---|---|
| `workplace_productivity.csv` | Original dataset |
| `df_with_clusters.csv` | Dataset containing cluster labels and names |
| `README.md` | Project documentation |

---

## 14. How to Run

### Step 1: Clone the Repository

```bash
git clone YOUR_REPOSITORY_URL
cd YOUR_REPOSITORY_NAME
```

### Step 2: Install Dependencies

```bash
pip install pandas numpy scikit-learn matplotlib scipy statsmodels
```

### Step 3: Run the Analysis

Open the project notebook in Jupyter Notebook or JupyterLab and execute the cells in order.

---

**Tools:** Python | Pandas | Scikit-learn | Statsmodels | SciPy | Matplotlib

**Methods:** K-Means Clustering | OLS Regression | Statistical Hypothesis Testing | Model Diagnostics | VIF Analysis