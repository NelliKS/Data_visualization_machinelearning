#1. First create linear or non-linear regression analysis model. Transform categorical variables into numerical, if needed. Try to find best model for this. Find what are most meaningful features.

#2. Secondly, create neural network model using Tensorflow/Keras or PyTorch. Optimize model. Find most meaningful features. 

#3. Compare which model(s) performed best when tested using testing datasets. Discuss the results.#
import plotly.express as px
import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import seaborn as sns
#data

df = pd.read_csv("digital_marketing_campaign_dataset.csv")
df_cleaned = df.drop(columns=['CustomerID','AdvertisingPlatform','AdvertisingTool','LoyaltyPoints', 'Income','Gender','Age'])
from sklearn.preprocessing import LabelEncoder
label_encoder = LabelEncoder()
df_cleaned['CampaignChannel'] = label_encoder.fit_transform(df_cleaned['CampaignChannel'])
df_cleaned['CampaignType'] = label_encoder.fit_transform(df_cleaned['CampaignType'])

st.header("Predict conversion in digital marketing dataset")
st.subheader("Data used in this project")
st.write("Data from https://www.kaggle.com/datasets/rabieelkharoua/predict-conversion-in-digital-marketing-dataset/data")
st.write("This dataset is fictional data and it is used to predict conversion rates in digital marketing. The dataset includes features like AdSpend, ClickThroughRate, WebsiteVisits, TimeOnSite, PreviousPurchases, Conversion, ConversionRate, SocialShares, CampaignChannel, CampaignType.")
st.write("The goal is to predict conversion rates using different models and find the most meaningful features for the prediction.")
st.divider()
#regression model and most meaningful features for the data
from sklearn.preprocessing import MinMaxScaler
X = df_cleaned[['AdSpend','ClickThroughRate','WebsiteVisits','TimeOnSite','PreviousPurchases','Conversion']]
y = df_cleaned['ConversionRate']
st.divider()
st.subheader("Linear Regression Model for predicting conversion rate")
st.write("Linear regression model with multiple features. MinMaxScaler is used to scale the features.")
# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LinearRegression()
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

st.write(f"Mean Absolute Error (MAE): {mae:.4f}")
st.write(f"Mean Squared Error (MSE): {mse:.6f}")
st.write(f"Root Mean Squared Error (RMSE): {rmse:.6f}")
st.write(f"R² Score: {r2:.4f}")
st.write("The results from the model were bad and the model was not able to predict conversion rates accurately. The R2 score was very low and the mean absolute error is high considerating the values of the conversion rates.")

# 8️⃣ Visualizing the Prediction vs Actual Conversion Rates
fig, ax = plt.subplots()

ax.scatter(X_test['ClickThroughRate'], y_test, color='blue', label='Actual Conversion Rate')
ax.scatter(X_test['ClickThroughRate'], y_pred, color='red', label='Predicted Conversion Rate')
ax.set_xlabel('Click Through Rate')
ax.set_ylabel('Conversion Rate')
ax.set_title('Actual vs Predicted Conversion Rate (Linear Regression)')
ax.legend()

# Display the plot in Streamlit
st.pyplot(fig)

# 9️⃣ Displaying Coefficients of the Linear Regression Model
coefficients = pd.DataFrame(model.coef_, X.columns, columns=['Coefficient'])
st.write("Coefficients of the Linear Regression Model:")
st.write(coefficients)
st.divider()
st.subheader("Most meaningful features")
import plotly.express as px
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.decomposition import PCA
import nbformat
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
df_normalized = pd.DataFrame(scaler.fit_transform(df_cleaned), columns=df_cleaned.columns)
feature_names = df_normalized.columns
X = df_normalized.values

# Perform PCA
pca = PCA(n_components=12)
principal_components = pca.fit_transform(X)

#eigenvalues
eigenvalues = pca.explained_variance_

variance_explained = eigenvalues / np.sum(eigenvalues)

# Plot the explained variance
fig = plt.figure()
plt.plot(variance_explained)
plt.title('Explained Variance')
plt.xlabel('Principal Component')
plt.ylabel('Variance')
#plt.show()
st.pyplot(fig)
fig_2 = plt.figure(figsize=(10, 6))
sns.heatmap(pca.components_, cmap='coolwarm', annot=True, xticklabels=feature_names, yticklabels=[f'PC{i+1}' for i in range(len(pca.components_))])
plt.title("Feature Contributions to Principal Components")
plt.xlabel("Feature")
plt.ylabel("Principal Component")
st.pyplot(fig_2)
st.write("According to the analysis, the most important features for predicting conversion rates are Conversion, TimeOnSite, SocialShares, PreviousPurchases, ClickThroughRate,AdSpend. These features have the highest contributions to the principal components.")
st.divider()
st.subheader("Trial to predict conversion using Random Forest")
st.write("Since the results were not that good from trying to predict conversionrates using regression models, another approach was used to try to predict if conversion happened or not. This was done using Random Forest Classifier and StandardScaler.")
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
y = df_cleaned["Conversion"]
X = df_cleaned.drop(columns=["Conversion"])


# Standardization (Optional for RF, but good for consistency)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Train Random Forest Model
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# Predict
y_pred_rf = rf_model.predict(X_test)
y_prob_rf = rf_model.predict_proba(X_test)[:,1]

# Evaluate Model
accuracy_rf = accuracy_score(y_test, y_pred_rf)
roc_auc_rf = roc_auc_score(y_test, y_prob_rf)

st.write("### Random Forest Model Results")
st.write(f"**Accuracy:** {accuracy_rf:.2f}")
st.write(f"**ROC-AUC Score:** {roc_auc_rf:.2f}")
report = classification_report(y_test, y_pred_rf, output_dict=True)

report_df = pd.DataFrame(report).transpose()

# 7️⃣ Display Classification Report as Table in Streamlit
st.write("in this report 1 represents conversion and 0 represents no conversion")
st.write("### Classification Report")
st.table(report_df)  # Display the report as a table in Streamlit
st.write("This model was able to predict conversions with pretty good accuracy. Results were better with the cases where conversion happened, but it was expected since there were more cases of conversion in the dataset.")

st.divider()
# neural network model and most meaningful features for the data
st.subheader("Neural network model and most meaningful features")
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn import preprocessing
X = df_cleaned[['AdSpend', 'ClickThroughRate', 'WebsiteVisits', 'TimeOnSite', 'PreviousPurchases', 'Conversion']]
y = df_cleaned["ConversionRate"].values.reshape(-1, 1)  # ✅ Reshape to 2D

# Standardize Data
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Build Keras Model
model = Sequential([
    Dense(128, activation="relu", input_shape=(X_train.shape[1],)),
    BatchNormalization(),
    Dropout(0.3),
    
    Dense(64, activation="relu"),
    BatchNormalization(),
    Dropout(0.3),
    
    Dense(32, activation="relu"),
    BatchNormalization(),
    Dropout(0.2),
    
    Dense(1, activation="sigmoid")  # ✅ Use "linear" for regression
])

# Compile Model
model.compile(optimizer="adam", loss="mse", metrics=["mae"])

# Train Model
history = model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=50, batch_size=32, verbose=1)

# Evaluate Model
loss, mae = model.evaluate(X_test, y_test)
st.write(f"Mean Absolute Error: {mae:.4f}")

# Make Predictions
y_pred = model.predict(X_test)


# Make predictions
predictions = model.predict(X_test)

# Compute R² Score
r2 = r2_score(y_test, predictions)
st.write(f"R² Score: {r2:.4f}") 
st.write("The results from this model are also pretty bad, but those are also close to the results from the linear regression model.")

fig, ax = plt.subplots(figsize=(8, 6))

# Scatter Plot for Actual Values
ax.scatter(range(len(y_test)), y_test, color="blue", alpha=0.6, label="Actual")

# Scatter Plot for Predicted Values
ax.scatter(range(len(predictions)), predictions, color="red", alpha=0.6, label="Predicted")

# Labels and Title
ax.set_xlabel("Sample Index")
ax.set_ylabel("Conversion Rate")
ax.set_title("Actual vs. Predicted Conversion Rates")
ax.legend()

# Display Plot in Streamlit
st.pyplot(fig)
st.write("Features were chosen according to the results from PCA plus testing with different features. The chosen features to predict conversion rate were AdSpend, ClickThroughRate, WebsiteVisits, TimeOnSite, PreviousPurchases, Conversion.")


st.divider()
#compare models
st.subheader("Model comparison")
st.write("The results from the models were pretty close to each other and both conversion rate predictions were not accurate. While testing different models, it was hard to even get positive R2 scores. Only model that was successful, was the Random Forest Classifier model, which was able to predict conversions pretty well.")
st.write("In my own opition, the dataset was not good for predicting conversion rates. This dataset was fictional data, since I was not able to use real life data for this case. In the dataset there were lots of irrelevant features and some parts of the data did not make sense according to my expertise on the topic. This is why the results were not good.")
st.write("This would be interesting to test with real life data and see what kind of results could be achieved")



