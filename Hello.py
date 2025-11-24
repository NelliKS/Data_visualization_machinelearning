import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Introduction",
    page_icon="👋",
)


st.header("Online reports for Data Visualization course")

st.sidebar.success("Select a report.")

st.markdown(
    """
  Here you can find all my online reports relaed to Data Visualization course.
  First two pages are for the Assignment 2.
  Weather_electrici_prices is for the Assignment 3.
  Neural networks_marketing_data is for the Assignment 4.
  """
)