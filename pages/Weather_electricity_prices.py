import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import seaborn as sns
import statsmodels.api as sm
from statsmodels.graphics.regressionplots import plot_partregress_grid
import datetime
import numpy as np
from sklearn.preprocessing import PolynomialFeatures

df_1 = pd.read_csv("fmi_weather_and_price.csv", parse_dates=['Time'])
df_1['Time'] = pd.to_datetime(df_1['Time'])
df_1['Price_2'] = df_1['Price'].shift(-1)
df_1 = df_1.dropna()

st.header("Regression analysis for waether conditions and electricity prices")

st.subheader("Data used in analysis")
st.write("Data used in this analysis was limited to dates between 2020-03-06 and 2021-10-01. After these dates, there are much higher peaks in prices due to different reason e.g. war, problems with nuclear power plant etc.")

st.write ("Original electricity price data for the whole period in the dataset")
fig = plt.figure(figsize=(12,4))
plt.plot(df_1['Time'], df_1['Price'])
plt.legend(['Price'])
plt.title('Price of Electricity (cents/kWh)')
plt.xlabel('Time')
plt.ylabel('Price (cents/kWh)')
plt.grid()
plt.axis([datetime.date(2020,3,6),datetime.date(2022,11,1), -5, 150])
st.pyplot(fig)

st.write ("Data was reduced to certain time period to downgrade affect of disturbances. Price data was also shifted by one day because it was suggested that the prices are estimated one day before.")


#linear regressions
df_limited = df_1[(df_1['Time'] >= '2020-03-06') & (df_1['Time'] <= '2021-10-01')]
corr = df_limited[['Wind', 'Temp', 'Price_2','Time']].corr()
st.subheader("Correlation between variables in the dataset")
st.write(corr)
st.write("In this table price_2 represents the price of electricity shifted by one day.")
st.write("There seems to be some correlation between temperature and price of electricity, but for other variables correlation is not so clear.")


# Create a linear regression model
X = df_limited[['Temp']]
y = df_limited['Price_2']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)


st.subheader("Regression models for temperature and electricity prices")
st.write("Linear regression model for temperature and electricity prices")

fig = px.scatter(df_limited, x='Temp', y='Price_2', trendline="ols", title='Temperature vs Price')
fig.add_scatter(x=X_test['Temp'], y=y_pred, mode='lines', name='Regression Line')
fig.update_traces(marker=dict(color='blue'))
fig.update_traces(line=dict(color='red'))
fig.update_layout(
    xaxis_title="Temperature (°C)",
    yaxis_title="Price (cents/kWh)"
)
st.plotly_chart(fig)
results = px.get_trendline_results(fig)
results_2 = results.iloc[0].px_fit_results.summary()

st.write('Mean Squared Error:', mean_squared_error(y_test, y_pred), "error is quite high, model is not very good.")
st.write('Mean Absolute Error:', mean_absolute_error(y_test, y_pred), "error is somewhat significant.")
st.write('R2 score:', r2_score(y_test, y_pred), "Score is very low, model is not very good.")
st.write("In this model temperature seems to have some impact on electricity prices, but the overall results are not that good for this model. Linear regression model is not good fit for this data.")
st.divider()
st.write("polynomial regression for temperature and electricity prices")
degree = 2  # Can change this to 3 for cubic, etc.

# Initialize PolynomialFeatures with the desired degree
poly = PolynomialFeatures(degree)

# Transform the features (this will add X, X^2, X^3, ...)
X_poly = poly.fit_transform(df_limited[['Temp']])

# Target variable
y = df_limited['Price_2']
model = LinearRegression()
model.fit(X_poly, y)

X_range = np.linspace(min(df_limited['Temp']), max(df_limited['Temp']), 100).reshape(-1, 1)
X_range_poly = poly.transform(X_range)
y_range = model.predict(X_range_poly)

# Plot the results
fig, ax = plt.subplots()
ax.scatter(df_limited['Temp'], df_limited['Price_2'], color='red', label='Data points')
ax.plot(X_range, y_range, color='blue', label='Polynomial fit')
ax.set_xlabel('Temperature')
ax.set_ylabel('Electricity Price')
ax.set_title('Polynomial Regression (degree 2)')
ax.legend()

# Display plot in Streamlit
st.pyplot(fig)
st.write("mean squared error:", mean_squared_error(y, model.predict(X_poly)))
st.write("mean absolute error:", mean_absolute_error(y, model.predict(X_poly)))
st.write("R² Score:", r2_score(y, model.predict(X_poly)))
st.write("While testing, increasing the degree of polynomial regression did not improve the model. The model is not very good for this data")

# linear regression for wind speed
st.divider()
X = df_limited[['Wind']]
y = df_limited['Price_2']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)


st.subheader("Regression models for windspeed and electricity prices")
st.write("Linear regression model for wind speed and electricity prices")

fig = px.scatter(df_limited, x='Wind', y='Price_2', trendline="ols", title='Wind speed vs Price')
fig.add_scatter(x=X_test['Wind'], y=y_pred, mode='lines', name='Regression Line')
fig.update_traces(marker=dict(color='blue'))
fig.update_traces(line=dict(color='red'))
fig.update_layout(
    xaxis_title="Wind Speed (m/s)",
    yaxis_title="Price (cents/kWh)"
)
st.plotly_chart(fig)
results = px.get_trendline_results(fig)
results_2 = results.iloc[0].px_fit_results.summary()

st.write('Mean Squared Error:', mean_squared_error(y_test, y_pred), "error is quite high, model is not very good.")
st.write('Mean Absolute Error:', mean_absolute_error(y_test, y_pred), "error seems to be almost the same as in previous model.")
st.write('R2 score:', r2_score(y_test, y_pred), "Score is very low, model is not very good.")
st.write("In this model wind speed seems to have very little impact on electricity prices. Linear regression model is not very good for this data.")
st.divider()
st.write("polynomial regression for wind speed and electricity prices")
degree = 2  # Can change this to 3 for cubic, etc.

# Initialize PolynomialFeatures with the desired degree
poly = PolynomialFeatures(degree)

# Transform the features (this will add X, X^2, X^3, ...)
X_poly = poly.fit_transform(df_limited[['Wind']])

# Target variable
y = df_limited['Price_2']
model = LinearRegression()
model.fit(X_poly, y)

X_range = np.linspace(min(df_limited['Wind']), max(df_limited['Wind']), 100).reshape(-1, 1)
X_range_poly = poly.transform(X_range)
y_range = model.predict(X_range_poly)

# Plot the results
fig, ax = plt.subplots()
ax.scatter(df_limited['Wind'], df_limited['Price_2'], color='red', label='Data points')
ax.plot(X_range, y_range, color='blue', label='Polynomial fit')
ax.set_xlabel('Wind Speed')
ax.set_ylabel('Electricity Price')
ax.set_title('Polynomial Regression (degree 2)')
ax.legend()

# Display plot in Streamlit
st.pyplot(fig)
st.write("mean squared error:", mean_squared_error(y, model.predict(X_poly)))
st.write("mean absolute error:", mean_absolute_error(y, model.predict(X_poly)))
st.write("R² Score:", r2_score(y, model.predict(X_poly)))
st.write("While testing, increasing the degree of polynomial regression did not improve the model. The model is not very good for this data")


#multivariable regression
st.divider()
st.header("Multivariable linear regression model for weather conditions and electricity prices")
st.write("Linear regression model without scaling.")
X = df_limited[['Wind', 'Temp']]
y = df_limited['Price_2']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict and evaluate
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

fig, ax = plt.subplots(figsize=(8, 6))  # Create figure and axis

sns.scatterplot(x=y_test, y=y_test, color="blue", label="Actual", ax=ax)
sns.scatterplot(x=y_test, y=y_pred, color="red", label="Predicted", ax=ax)

ax.set_xlabel("Actual Prices (cents/kWh)")
ax.set_ylabel("Predicted Prices (cents/kWh)")
ax.set_title("Actual vs Predicted Electricity Prices")

st.pyplot(fig)  # Display the plot in Streamlit
st.write("Statistics for multivariable linear regression model:")
st.write("Mean Squared Error:", mse, "not very good")
st.write('Mean Absolute Error:', mean_absolute_error(y_test, y_pred))
st.write("R2:", r2, "Score is low, model is not very good.")
st.write("Intercept:", model.intercept_)
st.write("Coefficients:", model.coef_, "First coefficient is for wind speed and second for temperature. In this model wind seems to have little bit bigger impact than temperature.")

#model seems to be not working for this data
st.divider()
st.write("Standardized coefficients for temperature and wind speed in linear regression model for electricity prices")

from sklearn.preprocessing import StandardScaler
X = df_limited[['Wind', 'Temp']]
y = df_limited['Price_2']
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

model_scaled = LinearRegression()
model_scaled.fit(X_scaled, y)
y_pred = model_scaled.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

fig, ax = plt.subplots(figsize=(8, 6))  # Create figure and axis

sns.scatterplot(x=y_test, y=y_test, color="blue", label="Actual", ax=ax)
sns.scatterplot(x=y_test, y=y_pred, color="red", label="Predicted", ax=ax)

ax.set_xlabel("Actual Prices (cents/kWh)")
ax.set_ylabel("Predicted Prices (cents/kWh)")
ax.set_title("Actual vs Predicted Electricity Prices")

st.pyplot(fig)  # Display the plot in Streamlit
st.write("Statistics for multivariable linear regression model with scaled variables:")
st.write("Mean Squared Error:", mse, "little bit better than in previous model but could be improved")
st.write('Mean Absolute Error:', mean_absolute_error(y_test, y_pred), "error is little bit higher than in previous model.")
st.write("R2 score:", r2, "Score is little bit better than in previous model, but still not very good.")
st.write("Intercept:", model_scaled.intercept_)

standard_coefs = model_scaled.coef_
st.write("Standardized coefficients:", standard_coefs, "First coefficient is for wind speed and second for temperature. In this model temperature seems to have much higher impact than wind speed and the difference is bigger than in previous model")

st.divider()
st.subheader("Polynomial regression for multible variables")
st.write("second degree polynomial multible variable regression model for electricity prices using standardized variables")
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

# Define features and target
X = df_limited[['Wind', 'Temp']]
y = df_limited['Price_2']
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Polynomial regression (degree 2)
degree = 2
poly_model = make_pipeline(PolynomialFeatures(degree), LinearRegression())

# Train model
poly_model.fit(X_train, y_train)

# Predict & Evaluate
y_pred_poly = poly_model.predict(X_test)
fig, ax = plt.subplots(figsize=(8, 6))  # Create figure and axis

sns.scatterplot(x=y_test, y=y_test, color="blue", label="Actual", ax=ax)
sns.scatterplot(x=y_test, y=y_pred, color="red", label="Predicted", ax=ax)

ax.set_xlabel("Actual Prices (cents/kWh)")
ax.set_ylabel("Predicted Prices (cents/kWh)")
ax.set_title("Actual vs Predicted Electricity Prices")

st.pyplot(fig)  # Display the plot in Streamlit
st.write("Mean squared error:", mean_squared_error(y_test, y_pred_poly))
st.write("Mean absolute error:", mean_absolute_error(y_test, y_pred_poly))
st.write("R² Score:", r2_score(y_test, y_pred_poly))
st.write("While testing, increasing the degree of polynomial regression did not improve the results significantly")
st.write("This model still seemed to get more accurate results than others, but the model is still not very good for this data")


st.divider()
st.subheader("Summary of the models")
st.write("Linear regression models were not very good for this data. Polynomial regression models seemed to get more accurate results, but the results were still not very good. The best model was polynomial regression model with degree 2 for wind speed and temperature. The model was not very good, but it was the best model for this data in these trials.")
st.write("It seems that there are many more features effecting the electricity prices than just temperature and wind speed. If there would be accurate data about supply and demand of electricity, it would be possible to create more accurate model for electricity prices. For example it would be interesting to see if there is a correlation between the prices and maintenance of power plants.")



