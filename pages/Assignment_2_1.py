import streamlit as st #pip install streamlit
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Models by diffrent companies",
    page_icon="📱",
)

st.header("Mobile device comparisons for devices sold in USA from 2014 to 2025", divider="gray")

st.write("Dataset source: https://www.kaggle.com/datasets/abdulmalik1518/mobiles-dataset-2025")
st.write("This dataset contains information about mobile devices sold in the USA from 2014 to 2025. The dataset includes the company name, model name, launch price, and launch year of the device.")
st.write("The first page includes comparisons by the company during selected years, while the second page includes comparisons by the year for selected companies.")
st.divider()

df = pd.read_csv("mobilesdata.csv" , encoding= "unicode_escape")
df_cleaned = df[['Company Name', 'Model Name', 'Launched Price (USA)','Launched Year']]
df_cleaned.loc[df_cleaned['Model Name'] == 'T21', 'Launched Price (USA)'] = "USD 396"
df_cleaned['Launched Price (USA)'] = df_cleaned['Launched Price (USA)'].str[4:]
df_cleaned['Launched Price (USA)']=df_cleaned['Launched Price (USA)'].str.replace(',', '', regex=True).astype(float)
df_cleaned.loc[df_cleaned['Company Name'] == 'POCO', 'Company Name'] = "Poco"
df_cleaned.loc[df_cleaned['Launched Year'] == 2924 , 'Launched Year'] = 2024

st.header("Number of different models by different companies in chosen year")
st.write("Please choose a year to see the number of models launched by different companies in that year")
year_options = ['All years (2014-2025)','2025', '2024','2023', '2022', '2021', '2020', '2019', '2018', '2017', '2016', '2014']
year_option_selected = st.selectbox('Select a year:', options = year_options)

if year_option_selected != 'All years (2014-2025)':
    df_selected_year = df_cleaned[df_cleaned['Launched Year'] == int(year_option_selected)]
else :
    df_selected_year = df_cleaned




model_count_by_company = df_selected_year['Company Name'].value_counts()

fig = plt.figure(figsize=(15,8))
plt.bar(model_count_by_company.index, model_count_by_company.values)
plt.title('Number of Models by Company')
plt.xlabel('Company')
plt.ylabel('Number of Models')
plt.xticks(rotation=45)
#plt.tight_layout()
plt.grid(axis='y')
st.pyplot(fig)

st.header("Average price of models by different companies in chosen year")
st.write("The red dashed line represents the mean price of all models launched in the selected year")
avg_price_by_company = df_selected_year.groupby('Company Name')['Launched Price (USA)'].mean()
mean_price = df_selected_year['Launched Price (USA)'].mean()
fig_2 = plt.figure(figsize=(12,6))
plt.bar(avg_price_by_company.index, avg_price_by_company.values)
plt.title('Average Launch Price of Models by Company')
plt.xlabel('Company')
plt.ylabel('Average Price (USD)')
plt.xticks(rotation=45)
plt.tight_layout()
plt.grid(axis='y')
plt.axhline(y=mean_price, color='red', linestyle='--', label=f'Mean Price: {mean_price:.2f}')
st.pyplot(fig_2)

