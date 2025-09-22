import pandas as pd
from sklearn.metrics import r2_score 
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn import metrics
 
import numpy
# Load the dataset
df = pd.read_csv('indian_liver_patient.csv')
# Handle missing values in the 'Albumin_and_Globulin_Ratio' column by filling with the mean
#df[]=df['Albumin_and_Globulin_Ratio'].fillna(df['Albumin_and_Globulin_Ratio'].mean(), inplace=True)
 # Handle missing values in 'Albumin_and_Globulin_Ratio' using mean imputation
imputer = SimpleImputer(strategy='mean')
df['Albumin_and_Globulin_Ratio'] = imputer.fit_transform(df[['Albumin_and_Globulin_Ratio']])
# Convert categorical 'Gender' column to numeric
df['Gender'] = df['Gender'].map({'Female': 0, 'Male': 1})
# Features and target variable
X = df.drop(columns=['Total_Bilirubin', 'Dataset'])  # Excluding 'Dataset' as it's a label column
y = df['Total_Bilirubin']
# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Initialize the Random Forest Regressor
rf_regressor = RandomForestRegressor(n_estimators=100, random_state=42)
# Fit the model
rf_regressor.fit(X_train, y_train)
# Predict on the test set
y_pred = rf_regressor.predict(X_test)
# Calculate the Mean Squared Error
mse = mean_squared_error(y_test, y_pred)
rmse = numpy.sqrt(mse)
r2 = r2_score(y_test, y_pred)
mape = numpy.mean(numpy.abs((y_test - y_pred) / numpy.abs(y_test)))
print('Mean Absolute Error (MAE):', metrics.mean_absolute_error(y_test, y_pred))
print('Mean Absolute Percentage Error (MAPE):', round(mape * 100, 2))
print(f'Root Mean Squared Error: {rmse}')
print(f"R-squared Score: {r2:.2f}")
print('Accuracy:', round(100*(1 - mape), 2))



# Import necessary libraries
import pandas as pd
import sklearn.metrics as metrics
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score, roc_curve
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
# Load the dataset
liver_data = pd.read_csv('indian_liver_patient.csv')
# Handle missing values in 'Albumin_and_Globulin_Ratio' using mean imputation
imputer = SimpleImputer(strategy='mean')
liver_data['Albumin_and_Globulin_Ratio'] = imputer.fit_transform(liver_data[['Albumin_and_Globulin_Ratio']])

# Encode the 'Gender' column
label_encoder = LabelEncoder()
liver_data['Gender'] = label_encoder.fit_transform(liver_data['Gender'])

# Map the target variable (Dataset) to binary values: 0 and 1
liver_data['Dataset'] = liver_data['Dataset'].map({1: 0, 2: 1})

# Define features and target variable
X = liver_data.drop('Dataset', axis=1)
y = liver_data['Dataset']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train a Random Forest Classifier
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)

# Feature importance
importances = rf_model.feature_importances_
feature_names = X.columns
# Plot feature importance
plt.figure(figsize=(17, 10))
plt.barh(feature_names, importances, color="skyblue")
plt.xlabel("Feature Importance")
plt.title("Feature Importance in Liver Disease Prediction")
plt.show()

# Make predictions on the test set
y_pred = rf_model.predict(X_test)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
# class_report = classification_report(y_test, y_pred)
class_report = classification_report(y_test, y_pred, target_names=["1", "2"])

# Print the results
print(f"Accuracy: {accuracy:.2f}")
print("Classification Report:")
print(class_report)

# Calculate ROC AUC
roc_auc = roc_auc_score(y_test, y_pred)
print(f"ROC_AUC:  {roc_auc:.2f}")

# Plot the ROC curve
fpr, tpr, threshold = metrics.roc_curve(y_test, y_pred) 
roc_auc = metrics.auc(fpr, tpr)

plt.plot(fpr, tpr, label='ROC curve (area = %0.2f)' % roc_auc)
# ROC curve for random classifier (no skill)
ns_fpr, ns_tpr, _ = roc_curve(y_test, y_pred, pos_label=1)
plt.plot([0, 1], [0, 1], 'k--', label='Random classifier')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend(loc="lower right")
plt.show()



# Import necessary libraries
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score, roc_curve
# Train a Neural Network (MLPClassifier)
mlp_model = MLPClassifier(hidden_layer_sizes=(100, 50), activation='relu', solver='adam', random_state=42)
mlp_model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = mlp_model.predict(X_test)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
class_report = classification_report(y_test, y_pred, target_names=["1", "2"])

# Print the results
print(f"Accuracy: {accuracy:.2f}")
print("Classification Report for NN:")
print(class_report)

# Calculate ROC AUC
roc_auc = roc_auc_score(y_test, y_pred)
print(f"ROC_AUC:  {roc_auc:.2f}")

# Plot the ROC curve
fpr, tpr, threshold = metrics.roc_curve(y_test, y_pred) 
roc_auc = metrics.auc(fpr, tpr)

plt.plot(fpr, tpr, label='ROC curve (area = %0.2f) NN' % roc_auc)
# ROC curve for random classifier (no skill)
ns_fpr, ns_tpr, _ = roc_curve(y_test, y_pred, pos_label=1)
plt.plot([0, 1], [0, 1], 'k--', label='Random classifier')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend(loc="lower right")
plt.show()

