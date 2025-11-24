import streamlit as st #pip install streamlit
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Comparisons by the company",
    page_icon="👋",
)

df = pd.read_csv("mobilesdata.csv" , encoding= "unicode_escape")
df_cleaned = df[['Company Name', 'Model Name', 'Launched Price (USA)','Launched Year']]
df_cleaned.loc[df_cleaned['Model Name'] == 'T21', 'Launched Price (USA)'] = "USD 396"
df_cleaned['Launched Price (USA)'] = df_cleaned['Launched Price (USA)'].str[4:]
df_cleaned['Launched Price (USA)']=df_cleaned['Launched Price (USA)'].str.replace(',', '', regex=True).astype(float)
df_cleaned.loc[df_cleaned['Company Name'] == 'POCO', 'Company Name'] = "Poco"
df_cleaned.loc[df_cleaned['Launched Year'] == 2924 , 'Launched Year'] = 2024

st.header("Comparisons by the company chosen")
st.write("Please choose a company first")
company_options = df_cleaned['Company Name'].unique()
company_option_selected = st.selectbox('Select a company:', options = company_options)
df_chosen_company = df_cleaned[df_cleaned['Company Name'] == company_option_selected]
df_grouped = df_chosen_company.groupby('Launched Year')['Launched Price (USA)'].mean()


fig_3, ax = plt.subplots()
ax.plot(df_grouped.index, df_grouped.values, marker='o', linestyle='-', color='b', label=f'Company: {company_option_selected}')
ax.set_xlabel('Year')
ax.set_ylabel('Average launch price (USD)')
ax.set_title(f'Average launch price trend for {company_option_selected} models')
ax.legend()
ax.grid()

st.pyplot(fig_3)

st.header("Models launched by the company in chosen year")
st.write("Red trendline represents the mean price of all models launched in the selected year")
year_options = df_chosen_company['Launched Year'].unique()
year_option_selected = st.selectbox('Select a year:', options = year_options)
df_chosen_year = df_chosen_company[df_chosen_company['Launched Year'] == year_option_selected]
mean_price = df_cleaned[df_cleaned['Launched Year'] == year_option_selected]['Launched Price (USA)'].mean()

fig_4, ax = plt.subplots()
ax.bar(df_chosen_year['Model Name'], df_chosen_year['Launched Price (USA)'])
ax.set_xlabel('Model')
ax.set_ylabel('Launch price (USD)')
ax.set_title(f'Models launched by {company_option_selected} in {year_option_selected}')
ax.tick_params(axis='x', rotation=90)
ax.grid()
plt.axhline(y=mean_price, color='red', linestyle='--', label=f'Mean Price: {mean_price:.2f}')
st.pyplot(fig_4)


