#!/usr/bin/env python
# coding: utf-8


import pandas as pd

# 1. Loading datasets
grades_df = pd.read_csv('grades_deduplicated.csv')
enrolled_df = pd.read_csv('cleaned_enrolled_data_FINAL_VERIFIED.csv')

# 2. Remove enrollment records for future terms (2026 and beyond) to focus on completed/ongoing cohorts
future_years = ['2026', '2027', '2028', '2029', '2030']
enrolled_df = enrolled_df[~enrolled_df['TERM_DESC_GRAD'].astype(str).str.contains('|'.join(future_years), na=False)]

# 3. Get the latest enrollment record per student (each student identified by PIDM)
enrolled_df_sorted = enrolled_df.sort_values(by=['PIDM', 'TERM_DESC_GRAD'], ascending=[True, False])
enrolled_df_latest = enrolled_df_sorted.drop_duplicates(subset='PIDM', keep='first')

# 4. Merge grades with latest enrollment info (left join on PIDM)
merged_df = pd.merge(grades_df, enrolled_df_latest, how='left', on='PIDM')

# 5. Clean up major names: replace "Unknown Major" with "Undeclared" for clarity
merged_df['CURR_1_1_MAJR_DESC'] = merged_df['CURR_1_1_MAJR_DESC'].replace("Unknown Major", "Undeclared")

# 6. Handle missing values in the merged data
merged_df_cleaned = merged_df.copy()
# For categorical (object) columns, fill NaN with "Unknown"
object_cols = merged_df_cleaned.select_dtypes(include='object').columns
merged_df_cleaned[object_cols] = merged_df_cleaned[object_cols].fillna("Unknown")
# For numeric columns, fill NaN with 0.0
numeric_cols = merged_df_cleaned.select_dtypes(include='number').columns
merged_df_cleaned[numeric_cols] = merged_df_cleaned[numeric_cols].fillna(0.0)

# (Repeat major name fix in case any newly filled "Unknown" majors should be "Undeclared")
merged_df_cleaned['Curr_1_1_Majr_Desc'] = merged_df_cleaned['Curr_1_1_Majr_Desc'].replace("Unknown Major", "Undeclared")

# 7. Sanity check that no missing values remain
print("\nSanity Check — Any Missing Values Left?")
print(merged_df_cleaned.isnull().sum().sum())  # should print 0

# Show summary of missing values by column (all should be 0 after cleaning)
missing_summary = pd.DataFrame({
    'Column_Name': merged_df_cleaned.columns,
    'Missing_Values_After_Cleaning': merged_df_cleaned.isnull().sum().values
})
print("\nMissing Values Summary (after cleaning):")
print(missing_summary)

# 8. Preview the cleaned merged dataset
pd.set_option('display.max_columns', None)
print("\nPreview of Cleaned Merged Dataset (first 5 rows):")
print(merged_df_cleaned.head(5))

# 9. Final dataset dimensions
print(f"\nFinal dataset shape → Rows: {merged_df_cleaned.shape[0]}, Columns: {merged_df_cleaned.shape[1]}")

# 10. Save the cleaned dataset for further analysis
merged_df_cleaned.to_csv("FINAL_cleaned_dataset_ready_for_modeling.csv", index=False)
print("\nDataset saved as: FINAL_cleaned_dataset_ready_for_modeling.csv")



# Load the cleaned dataset for EDA
df = pd.read_csv('FINAL_cleaned_dataset_ready_for_modeling.csv', low_memory=False)

# Number of courses taken per student (course enrollments per PIDM)
course_counts = df['PIDM'].value_counts().reset_index()
course_counts.columns = ['PIDM', 'Courses_Taken']
print("\nTop 10 students by number of courses:")
print(course_counts.head(10))

# Most popular majors (top 10)
print("\nTop 10 Majors:")
print(df['Curr_1_1_Majr_Desc'].value_counts().head(10))

# Most common degree types (top 10)
print("\nTop 10 Degrees:")
print(df['Curr_1_Degc_Desc'].value_counts().head(10))

# Instructors with the most course enrollments (top 10)
print("\nTop 10 Instructors:")
print(df['Instr_1_FMIL'].value_counts().head(10))

# Distribution of the target variable (graduation flag)
print("\nDegree Awarded Flag Distribution:")
print(df['Degree_Awarded_Flag'].value_counts())



# Extract term season and year from Term_Desc (e.g., "Fall 2020") for grouping
df['Term_Desc'] = df['Term_Desc'].str.strip()
df['Term_Season'] = df['Term_Desc'].str.extract(r'^(Fall|Spring|Summer I|Summer II|Summer III)', expand=False)
df['Term_Year'] = df['Term_Desc'].str.extract(r'(\d{4})', expand=False).astype(float)

# Map seasons to an order for chronological sorting within each year
term_order_map = {'Spring': 1, 'Summer I': 2, 'Summer II': 3, 'Summer III': 4, 'Fall': 5}
df['Term_Order'] = df['Term_Season'].map(term_order_map)

# Drop any rows with unrecognized term format (if any)
df_cleaned_terms = df.dropna(subset=['Term_Year', 'Term_Order'])
df_cleaned_terms['Term_Label'] = df_cleaned_terms['Term_Year'].astype(int).astype(str) + ' ' + df_cleaned_terms['Term_Season']

# Compute total course enrollments per term
term_counts = df_cleaned_terms.groupby(['Term_Year', 'Term_Order', 'Term_Label']).size().reset_index(name='Enrollments')
term_counts = term_counts.sort_values(by=['Term_Year', 'Term_Order'])

# Plot enrollments by term
import matplotlib.pyplot as plt
plt.figure(figsize=(18, 6))
bars = plt.bar(term_counts['Term_Label'], term_counts['Enrollments'], color='mediumseagreen', edgecolor='black')
plt.title("Cleaned Enrollment per Term")
plt.ylabel("Number of Courses Taken")
plt.xlabel("Academic Term")
plt.xticks(rotation=90)
plt.tight_layout()

# Add labels on each bar
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 500, f'{int(yval):,}', ha='center', va='bottom', fontsize=8)

plt.show()



# Round credit hours and count how many courses of each credit value
df['Credit_Hr_Clean'] = df['Credit_Hr'].round()  # Round to nearest whole credit hour
credit_counts = df['Credit_Hr_Clean'].value_counts().sort_index()

# Plot distribution of course credit hours
plt.figure(figsize=(12, 6))
bars = credit_counts.plot(kind='bar', color='skyblue', edgecolor='black')
plt.title("How Many Courses Were Taken by Credit Hour", fontsize=15)
plt.xlabel("Credit Hours per Course (Rounded)", fontsize=13)
plt.ylabel("Total Course Enrollments (All Students)", fontsize=13)
plt.xticks(rotation=0)
plt.grid(axis='y', linestyle='--', alpha=0.6)

# Add value labels on bars
for index, value in enumerate(credit_counts.values):
    plt.text(index, value + 2000, f"{value:,}", ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.show()



# Top 10 courses by enrollment count
course_enrollment = df['Crse_Title'].value_counts().head(10)

plt.figure(figsize=(12, 6))
bars = course_enrollment.plot(kind='bar', color='coral', edgecolor='black')
plt.title("Top 10 Most Enrolled Courses")
plt.xlabel("Course Title")
plt.ylabel("Total Enrollments")
plt.xticks(rotation=45, ha='right')
plt.grid(axis='y', linestyle='--', alpha=0.6)

for index, value in enumerate(course_enrollment.values):
    plt.text(index, value + 100, f"{value:,}", ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.show()



import seaborn as sns

withdraw_counts = df['Withdrawn_Flag'].value_counts().sort_index()
plt.figure(figsize=(6,4))
sns.barplot(x=withdraw_counts.index.astype(int), y=withdraw_counts.values, palette='Set2')
plt.title("Student Course Withdrawals")
plt.xlabel("Withdrawn Flag (0 = No, 1 = Yes)")
plt.ylabel("Number of Course Enrollments")
plt.tight_layout()
plt.show()


# **Feature Engineering — Creating Student-Level Features**


# (We continue using df from the cleaned dataset loaded above)

# 1. Compute student-level aggregates:
# Total number of courses per student:
courses_taken = df.groupby('PIDM').size().reset_index(name='Courses_Taken')

# Average credit hours per student:
avg_credit = df.groupby('PIDM')['Credit_Hr'].mean().reset_index(name='Avg_Credit_Hours')

# Whether the student has ever withdrawn from a course:
# (max of Withdrawn_Flag per student will be 1 if they withdrew at least once, otherwise 0)
withdraw_flag = df.groupby('PIDM')['Withdrawn_Flag'].max().reset_index(name='Has_Withdrawn')

# Latest major and degree for each student:
# (We already have the latest record per student from the merge; we can reuse enrolled_df_latest for accuracy,
# but using df_sorted again to be sure it's consistent with any removed future terms)
df['TERM_DESC_GRAD'] = df['TERM_DESC_GRAD'].astype(str)
df_sorted = df.sort_values(by=['PIDM', 'TERM_DESC_GRAD'], ascending=[True, False])
latest_info = df_sorted.drop_duplicates(subset='PIDM', keep='first')[['PIDM', 'Curr_1_1_Majr_Desc', 'Curr_1_Degc_Desc', 'Degree_Awarded_Flag']]

# 2. Merge all engineered features into one DataFrame
student_features = courses_taken.merge(avg_credit, on='PIDM') \
                                .merge(withdraw_flag, on='PIDM') \
                                .merge(latest_info, on='PIDM')

print("\nEngineered Student-Level Features:")
print(student_features.head(5))



from sklearn.preprocessing import LabelEncoder

model_data = student_features.copy()

# Label encode the Major and Degree categorical fields
major_encoder = LabelEncoder()
degree_encoder = LabelEncoder()
model_data['Encoded_Major'] = major_encoder.fit_transform(model_data['Curr_1_1_Majr_Desc'])
model_data['Encoded_Degree'] = degree_encoder.fit_transform(model_data['Curr_1_Degc_Desc'])

# Drop the original text columns (we'll use Encoded_Major and Encoded_Degree instead)
model_data = model_data.drop(columns=['Curr_1_1_Majr_Desc', 'Curr_1_Degc_Desc'])

print("\nEncoded Model Data Sample:")
print(model_data.head(5))

# Save the prepared student-level dataset for modeling
model_data.to_csv("model_ready_student_data.csv", index=False)
print("\nSaved encoded data as: model_ready_student_data.csv")


# Now we have the final student-level dataset (model_ready_student_data.csv) with the features:
# *	**Courses_Taken** (numeric),
# *	**Avg_Credit_Hours** (numeric),
# *	**Has_Withdrawn** (numeric 0/1),
# *	**Encoded_Major** (numeric category code),
# *	**Encoded_Degree** (numeric category code),
# *	**Degree_Awarded_Flag** (target, 0/1).


from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load the student-level dataset
df_model = pd.read_csv('model_ready_student_data.csv')
X = df_model.drop(columns=['PIDM', 'Degree_Awarded_Flag'])  # Features (drop ID and target)
y = df_model['Degree_Awarded_Flag']                         # Target

# Train-test split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)

# Evaluate on test set
y_pred = rf_model.predict(X_test)
print("\nRandom Forest Model Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report (Random Forest):")
print(classification_report(y_test, y_pred))


# Now, let’s check which features the Random Forest found most important:


# Feature importance from the Random Forest
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf_model.feature_importances_
}).sort_values(by='Importance', ascending=False)
print("\nTop Features by Importance (Random Forest):")
print(feature_importance)


# Typically, we expect **Courses_Taken** to be highly important (students who take more courses are more likely to reach graduation), and **Has_Withdrawn** to also influence negatively. The Random Forest importance might indicate which features have the strongest predictive power.
# 

# **Random Forest with Top 5 Features Only**


# Select the top 5 features (which are actually all our features in this case)
selected_features = ['Courses_Taken', 'Encoded_Major', 'Avg_Credit_Hours', 'Encoded_Degree', 'Has_Withdrawn']
X_top5 = df_model[selected_features]
y_top5 = df_model['Degree_Awarded_Flag']

X_train, X_test, y_train, y_test = train_test_split(X_top5, y_top5, test_size=0.2, random_state=42)

# Train Random Forest on top 5 features
rf_model_top5 = RandomForestClassifier(random_state=42)
rf_model_top5.fit(X_train, y_train)
y_pred_top5 = rf_model_top5.predict(X_test)

print("\nAccuracy with Top 5 Features (Random Forest):", accuracy_score(y_test, y_pred_top5))
print("\nClassification Report (Top 5 Features - Random Forest):")
print(classification_report(y_test, y_pred_top5))


# **XGBoost Classifier (Top 5 Features)**


import xgboost as xgb

# Using the same X_top5, y_top5 and train/test split from above
xgboost_model = xgb.XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss')
xgboost_model.fit(X_train, y_train)

y_pred_xgb = xgboost_model.predict(X_test)
print("\nXGBoost Model Accuracy:", accuracy_score(y_test, y_pred_xgb))
print("\nXGBoost Classification Report:")
print(classification_report(y_test, y_pred_xgb))

# Feature importance from XGBoost
xgb_importance = pd.DataFrame({
    'Feature': X_top5.columns,
    'Importance': xgboost_model.feature_importances_
}).sort_values(by='Importance', ascending=False)
print("\nXGBoost Top Features by Importance:")
print(xgb_importance)


# **Logistic Regression (Baseline)**


from sklearn.linear_model import LogisticRegression

log_model = LogisticRegression(max_iter=1000, random_state=42)
log_model.fit(X_train, y_train)
y_pred_log = log_model.predict(X_test)

print("\nLogistic Regression Accuracy:", accuracy_score(y_test, y_pred_log))
print("\nLogistic Regression Classification Report:")
print(classification_report(y_test, y_pred_log))


# **Model Performance Comparison**


from sklearn.metrics import precision_score, recall_score, f1_score

model_names = ['Logistic Regression', 'Random Forest', 'XGBoost']
predictions = [y_pred_log, y_pred_top5, y_pred_xgb]

metrics = {'Model': [], 'Accuracy': [], 'Precision (Grad)': [], 'Recall (Grad)': [], 'F1 Score (Grad)': []}
for name, pred in zip(model_names, predictions):
    metrics['Model'].append(name)
    metrics['Accuracy'].append(accuracy_score(y_test, pred))
    metrics['Precision (Grad)'].append(precision_score(y_test, pred, pos_label=1.0))
    metrics['Recall (Grad)'].append(recall_score(y_test, pred, pos_label=1.0))
    metrics['F1 Score (Grad)'].append(f1_score(y_test, pred, pos_label=1.0))

comparison_df = pd.DataFrame(metrics)
print("Full Model Metrics Comparison:")
print(comparison_df.round(4))


# Key takeaways: The **XGBoost model outperforms** the Random Forest and logistic regression across all metrics. It achieves the highest accuracy (81.4%) and especially excels in recall for graduates (~89% vs ~85% for RF). The Random Forest is a strong second, while logistic regression lags behind. Given these results, we select **XGBoost as the final model** for its superior ability to identify students who graduate (and overall strong performance).

# Visual Comparison of Model Performance


import matplotlib.pyplot as plt

# Transpose the comparison dataframe for grouped bar chart
comparison_melted = comparison_df.set_index("Model").T

plt.figure(figsize=(12, 6))
comparison_melted.plot(kind='bar', figsize=(12, 6), colormap='tab10', edgecolor='black')

plt.title(" Model Performance Comparison", fontsize=15)
plt.ylabel("Score")
plt.xticks(rotation=0)
plt.ylim(0.6, 1.0)
plt.legend(title='Model', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()


# **Confusion Matrix for Final Model (XGBoost)**


from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

cm = confusion_matrix(y_test, y_pred_xgb)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Not Graduated", "Graduated"])
disp.plot(cmap='Blues', values_format='d')
plt.title("XGBoost Confusion Matrix")
plt.show()


# **Feature Importance Analysis**


import matplotlib.pyplot as plt
import seaborn as sns

# Sort features by importance for plotting
xgb_importance_sorted = xgb_importance.sort_values(by='Importance', ascending=True)

plt.figure(figsize=(8, 5))
sns.barplot(x='Importance', y='Feature', data=xgb_importance_sorted, palette='crest')
plt.title("Feature Importance - XGBoost Model", fontsize=14)
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()


# **Predicting Graduation for New (Unseen) Students**


import numpy as np
import pandas as pd

# Example profiles of new students (unseen by the model during training)
# Each row represents: [Courses_Taken, Encoded_Major, Avg_Credit_Hours, Encoded_Degree, Has_Withdrawn]
new_students = pd.DataFrame([
    [40, 31, 3.2, 4, 0],   # Strong candidate: many courses, no withdrawals
    [12, 280, 2.5, 13, 1], # At risk: few courses, withdrawal present, uncommon major
    [25, 277, 3.0, 16, 0]  # Moderate case: average profile
], columns=['Courses_Taken', 'Encoded_Major', 'Avg_Credit_Hours', 'Encoded_Degree', 'Has_Withdrawn'])

# Predict graduation outcomes for new students using the final XGBoost model
predictions = xgboost_model.predict(new_students)
probs = xgboost_model.predict_proba(new_students)

# Display predictions in a human-readable format
for i, (pred, prob) in enumerate(zip(predictions, probs)):
    outcome = "Graduated" if pred == 1.0 else "Not Graduated"
    print(f"Student {i+1} → Prediction: {outcome}, Probability of Graduating: {prob[1]:.2f}")



import shap

# Initialize SHAP Explainer for the XGBoost model
explainer = shap.Explainer(xgboost_model)
# Calculate SHAP values for a few example students (let's use the 3 new_students defined later or a sample from test set)
shap_values = explainer(X_test.sample(1, random_state=42))  # explain one random test student for demonstration

# Force/Waterfall plot for a single student's prediction
shap.plots.waterfall(shap_values[0], show=True)

# Summary bar plot for global feature importance (mean absolute SHAP values)
shap.plots.bar(explainer(X_test))



import plotly.graph_objects as go

# Define nodes (categories)
labels = [
    "Withdrawn", "Not Withdrawn",          # Input category 1 (withdraw status)
    "Low Course Load", "High Course Load", # Input category 2 (course load)
    "Graduated", "Not Graduated"          # Output categories
]

# Dummy flow values for illustration:
# e.g., 120 withdrawn -> not graduated, 580 not withdrawn -> graduated, etc.
source = [0, 1, 2, 3]              # indices of source nodes
target = [5, 4, 5, 4]              # indices of target nodes
values = [120, 580, 150, 850]      # number of students flowing from each source to target
colors = ["red", "green", "red", "green"]  # color flows: green for graduating, red for not

# Create Sankey diagram
fig = go.Figure(data=[go.Sankey(
    node=dict(pad=15, thickness=20, line=dict(color="black", width=0.5), label=labels, color="lightblue"),
    link=dict(source=source, target=target, value=values, color=colors)
)])
fig.update_layout(title_text="Basic Sankey Diagram: Graduation Outcomes", font_size=13)
fig.show()


# **Real Student Flow (Model-Based Sankey)**


# Prepare data for real Sankey based on model predictions
df_pred = df_model.copy()
# Use the trained XGBoost model to predict graduation for all students in our dataset
X_all = df_pred[['Courses_Taken', 'Encoded_Major', 'Avg_Credit_Hours', 'Encoded_Degree', 'Has_Withdrawn']]
df_pred['Prediction'] = xgboost_model.predict(X_all)

# Bucket the number of courses into Low/Medium/High for visualization purposes
df_pred['Course_Bucket'] = pd.cut(df_pred['Courses_Taken'], bins=[0, 15, 30, df_pred['Courses_Taken'].max()], labels=['Low', 'Medium', 'High'])

# Labels for Sankey nodes
df_pred['Grad_Label'] = df_pred['Prediction'].map({0.0: 'Not Graduated', 1.0: 'Graduated'})
df_pred['Withdraw_Label'] = df_pred['Has_Withdrawn'].map({0.0: 'Not Withdrawn', 1.0: 'Withdrawn'})

# Compute flows: group by (Withdraw_Label, Course_Bucket, Grad_Label) and count
grouped = df_pred.groupby(['Withdraw_Label', 'Course_Bucket', 'Grad_Label']).size().reset_index(name='Count')

# Map labels to indices in Sankey
node_labels = ["Withdrawn", "Not Withdrawn", "Low", "Medium", "High", "Graduated", "Not Graduated"]
node_index = {label: i for i, label in enumerate(node_labels)}

# Prepare source, target, value for Sankey
sources = []
targets = []
values = []
colors = []

for _, row in grouped.iterrows():
    withdraw_label, course_bucket, grad_label, count = row
    # source: either Withdrawn/Not or one of the course buckets
    # We will create a two-stage flow: Withdraw status -> Course bucket -> Outcome
    # So define flows in two parts:
    # Part 1: Withdrawn -> Low/Medium/High AND Not Withdrawn -> Low/Medium/High
    if withdraw_label == "Withdrawn":
        # Withdrawn flows to course bucket
        sources.append(node_index["Withdrawn"])
        targets.append(node_index[course_bucket])
        values.append(int(count))
        # Color these intermediate flows neutral (we'll color final outcome flows next)
        colors.append("#2ca02c")  # using same color for simplicity
    else:
        # Not Withdrawn flows to course bucket
        sources.append(node_index["Not Withdrawn"])
        targets.append(node_index[course_bucket])
        values.append(int(count))
        colors.append("#2ca02c")

    # Part 2 will be handled in another loop for course bucket -> outcome

# Now course bucket -> outcome flows
for _, row in grouped.iterrows():
    withdraw_label, course_bucket, grad_label, count = row
    # Source: course bucket, Target: outcome
    sources.append(node_index[course_bucket])
    targets.append(node_index[grad_label])
    values.append(int(count))
    # Color: green if graduated, red if not graduated
    colors.append("#2ca02c" if grad_label == "Graduated" else "#d62728")

# Build Sankey figure with Plotly
fig = go.Figure(data=[go.Sankey(
    node=dict(pad=15, thickness=20, label=node_labels, color="lightgray"),
    link=dict(source=sources, target=targets, value=values, color=colors)
)])
fig.update_layout(title_text="Real Student Flow to Graduation (Predicted by XGBoost)", font_size=13)
fig.show()

