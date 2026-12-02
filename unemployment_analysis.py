import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load Dataset
df = pd.read_csv("Unemployment in India.csv")

# Display first 5 rows
print(df.head())

# Dataset information
print("\nDataset shape:")
print(df.shape)

print("\nColumns Names:")
print(df.columns)

print("Dataset Information:")
print(df.info())

# check missing values
print("\nMissing Values:")
print(df.isnull().sum())

print("\nTotal Missing Values:")
print(df.isnull().sum().sum())

# Check completely empty rows
empty_rows = df[df.isnull().all(axis=1)]
print("\nCompletely Empty Rows")
print(len(empty_rows))

# Display Rows Containing Missing Values
print("\nRows with Missing Values:")
print(df[df.isnull().any(axis=1)].head(10))

# Remove Completely Empty Rows
df.dropna(how='all', inplace=True)

# Check Dataset After Cleaning
print("\nDataset Shape After Cleaning:")
print(df.shape)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum().sum())

# Clean Column Names
df.columns = df.columns.str.strip()

# Display Clean Column Names
print("\nClean Column Names:")
print(df.columns.tolist())

# Convert Date Column into DateTime
df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)

# Check Date Column
print("\nDate Column Data Type:")
print(df['Date'].dtype)

print("\nDate Range:")
print(df['Date'].min())
print(df['Date'].max())

# Check Duplicate Rows
print("\nTotal Duplicate Rows:")
print(df.duplicated().sum())

# Statistical Summary
print("\nStatistical Summary:")
print(df.describe())

# Average Unemployment Rate
average_unemployment = df['Estimated Unemployment Rate (%)'].mean()

print("\nAverage Unemployment Rate:")
print(round(average_unemployment, 2), "%")

# State-wise Average Unemployment Rate
state_unemployment = df.groupby('Region')['Estimated Unemployment Rate (%)'].mean()

# Sort Values in Descending Order
state_unemployment = state_unemployment.sort_values(ascending=False)

print("\nState-wise Average Unemployment Rate:")
print(state_unemployment.round(2))

# State-wise Unemployment Rate Visualization

plt.figure(figsize=(12, 7))

sns.barplot(
    x=state_unemployment.values,
    y=state_unemployment.index
)

plt.title("Average Unemployment Rate by State")
plt.xlabel("Unemployment Rate (%)")
plt.ylabel("States")

plt.tight_layout()
plt.show()

# COVID-19 Impact Analysis

df['Year'] = df['Date'].dt.year

yearly_unemployment = df.groupby('Year')['Estimated Unemployment Rate (%)'].mean()

print("\nYear-wise Average Unemployment Rate:")
print(yearly_unemployment.round(2))

# Pre-COVID vs COVID Period Analysis

pre_covid = df[df['Date'] < '2020-03-01']['Estimated Unemployment Rate (%)'].mean()

covid_period = df[df['Date'] >= '2020-03-01']['Estimated Unemployment Rate (%)'].mean()

print("\nPre-COVID Average Unemployment Rate:")
print(round(pre_covid, 2), "%")

print("\nCOVID Period Average Unemployment Rate:")
print(round(covid_period, 2), "%")

# Pre-COVID vs COVID Period Visualization

periods = ['Pre-COVID', 'COVID Period']
rates = [pre_covid, covid_period]

plt.figure(figsize=(8, 5))

sns.barplot(x=periods, y=rates)

plt.title('Unemployment Rate: Pre-COVID vs COVID')
plt.xlabel('Period')
plt.ylabel('Average Unemployment Rate (%)')

plt.tight_layout()
plt.show()

# Monthly Unemployment Trend Analysis

monthly_unemployment = df.groupby(
    df['Date'].dt.to_period('M')
)['Estimated Unemployment Rate (%)'].mean()

print("\nMonthly Average Unemployment Rate:")
print(monthly_unemployment.round(2))

# Monthly Unemployment Trend Visualization

plt.figure(figsize=(12, 6))

monthly_unemployment.index = monthly_unemployment.index.astype(str)

plt.plot(
    monthly_unemployment.index,
    monthly_unemployment.values,
    marker='o'
)

plt.title('Monthly Unemployment Rate Trend (2019-2020)')
plt.xlabel('Month')
plt.ylabel('Average Unemployment Rate (%)')

plt.xticks(rotation=45)
plt.grid(True)
plt.tight_layout()
plt.show()


# Create plots folder if it does not exist
os.makedirs("plots", exist_ok=True)

# 1. State-wise Unemployment Graph
plt.figure(figsize=(12, 7))
sns.barplot(x=state_unemployment.values, y=state_unemployment.index)
plt.title("Average Unemployment Rate by State")
plt.xlabel("Unemployment Rate (%)")
plt.ylabel("States")
plt.tight_layout()
plt.savefig("plots/state_unemployment.png")
plt.close()

# 2. Pre-COVID vs COVID Graph
plt.figure(figsize=(8, 5))
sns.barplot(x=periods, y=rates)
plt.title("Unemployment Rate: Pre-COVID vs COVID")
plt.xlabel("Period")
plt.ylabel("Average Unemployment Rate (%)")
plt.tight_layout()
plt.savefig("plots/covid_comparison.png")
plt.close()

# 3. Monthly Unemployment Trend Graph
plt.figure(figsize=(12, 6))
plt.plot(monthly_unemployment.index, monthly_unemployment.values, marker='o')
plt.title("Monthly Unemployment Rate Trend (2019-2020)")
plt.xlabel("Month")
plt.ylabel("Average Unemployment Rate (%)")
plt.xticks(rotation=45)
plt.grid(True)
plt.tight_layout()
plt.savefig("plots/monthly_unemployment_trend.png")
plt.close()

print("All graphs saved successfully!")

# Save Analysis Results

# 1. State-wise Unemployment Results
state_unemployment.to_csv("results/state_unemployment.csv")

# 2. Monthly Unemployment Results
monthly_unemployment.to_csv("results/monthly_unemployment.csv")

# 3. COVID Comparison Results
covid_results = pd.DataFrame({
    'Period': periods,
    'Average Unemployment Rate (%)': rates
})

covid_results.to_csv("results/covid_comparison.csv", index=False)

print("All analysis results saved successfully!")