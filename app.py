import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="Saudi Apartments Analysis",
    page_icon="🏠",
    layout="wide"
)

# Title
st.title("🏠 Saudi Apartments Data Analysis")
st.write("Exploratory Data Analysis of Saudi Apartments Dataset")

# Load Data
@st.cache_data
def load_data():
    return pd.read_csv("Saudi_Apartments.csv")

df = load_data()

# Feature Engineering
df["apprtment_size"] = df["Area"] / df["total_rooms"]

# Dataset Overview
st.header("Dataset Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Rows", df.shape[0])

with col2:
    st.metric("Columns", df.shape[1])

with col3:
    st.metric("Cities", df["City"].nunique())

st.dataframe(df.head())

# Missing Values
st.header("Data Quality")

col1, col2 = st.columns(2)

with col1:
    st.write("Missing Values")
    st.dataframe(df.isnull().sum())

with col2:
    st.write("Duplicate Rows")
    st.write(df.duplicated().sum())

# Top 10 Cities by Average Price
st.header("Top 10 Cities by Average Price")

city_avg = (
    df.groupby("City")["Price"]
    .mean()
    .sort_values(ascending=False)
    .head(10)
    .reset_index()
)

fig, ax = plt.subplots(figsize=(10, 5))
sns.barplot(data=city_avg, y="City", x="Price", ax=ax)
ax.set_title("Top 10 Cities by Average Price")
st.pyplot(fig)

# Top Districts in Madinah
st.header("Top 10 Districts in Madinah")

madinah_df = df[df["City"] == "Madinah"]

top10_dis = (
    madinah_df.groupby("District")["Price"]
    .mean()
    .sort_values(ascending=False)
    .head(10)
    .reset_index()
)

fig, ax = plt.subplots(figsize=(10, 6))
sns.barplot(data=top10_dis, y="District", x="Price", ax=ax)
ax.set_title("Top 10 Districts in Madinah by Average Price")
st.pyplot(fig)

# Total Rooms vs Price
st.header("Total Rooms vs Average Price")

rooms_avg = (
    df.groupby("total_rooms")["Price"]
    .mean()
    .reset_index()
)

fig, ax = plt.subplots(figsize=(8, 5))
sns.barplot(data=rooms_avg, x="total_rooms", y="Price", ax=ax)
ax.set_title("Total Rooms vs Average Price")
st.pyplot(fig)

# Riyadh vs Jeddah
st.header("Riyadh vs Jeddah")

cop_city = df[df["City"].isin(["Riyadh", "Jeddah"])]

city_avg = (
    cop_city.groupby("City")["Price"]
    .mean()
    .reset_index()
)

fig, ax = plt.subplots(figsize=(6, 4))
sns.barplot(data=city_avg, x="City", y="Price", ax=ax)
ax.set_title("Average Price: Riyadh vs Jeddah")
st.pyplot(fig)

# Madinah vs Makkah
st.header("Madinah vs Makkah")

copp_city = df[df["City"].isin(["Madinah", "Makkah"])]

city_avgg = (
    copp_city.groupby("City")["Price"]
    .mean()
    .reset_index()
)

fig, ax = plt.subplots(figsize=(6, 4))
sns.barplot(data=city_avgg, x="City", y="Price", ax=ax)
ax.set_title("Average Price: Madinah vs Makkah")
st.pyplot(fig)

# Apartment Size Categories
st.header("Apartment Size Categories")

df["apprtment_size_category"] = pd.qcut(
    df["apprtment_size"],
    q=4,
    labels=["Small", "Medium", "Large", "Very Large"]
)

avg_price = (
    df.groupby("apprtment_size_category")["Price"]
    .mean()
    .reset_index()
)

fig, ax = plt.subplots(figsize=(8, 5))
sns.barplot(
    data=avg_price,
    x="apprtment_size_category",
    y="Price",
    ax=ax
)
ax.set_title("Average Price by Apartment Size")
st.pyplot(fig)

# Correlation Heatmap
st.header("Correlation Heatmap")

fig, ax = plt.subplots(figsize=(10, 6))
sns.heatmap(
    df[
        [
            "Area",
            "BedRoom",
            "Bathroom",
            "Price",
            "price_per_sqm",
            "total_rooms"
        ]
    ].corr(),
    annot=True,
    cmap="coolwarm",
    ax=ax
)

st.pyplot(fig)

# Insights
st.subheader("📌 Project Insights")

st.markdown("""
- Riyadh recorded the highest average apartment prices in the dataset.
- Apartment prices generally increase as the number of rooms increases.
- Larger apartment areas tend to have higher prices.
- Location is one of the strongest factors affecting apartment prices.
- Madinah contains districts with significant differences in apartment prices.
- Riyadh apartments are more expensive on average than Jeddah apartments.
- Makkah and Madinah show noticeable differences in average apartment prices.
- Area, bedrooms, bathrooms, and total rooms have a positive relationship with apartment prices.
- The dataset showed good quality with no missing values or duplicate records.
""")