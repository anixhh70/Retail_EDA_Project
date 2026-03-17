import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose

os.chdir(r"C:\Users\ANISH\OneDrive\Desktop")

df = pd.read_csv("retail_sales_dataset.csv")  # exact file name

print(df.head())

print(df.info())

print(df.describe())
print(df.isnull().sum())

df['Date'] = pd.to_datetime(df['Date'])

df['Total Amount_check'] = df['Quantity'] * df['Price per Unit']
diff = df['Total Amount'] - df['Total Amount_check']
print("Max difference in total amount:", diff.max())
print(df[['Age', 'Quantity', 'Price per Unit', 'Total Amount']].describe())
print(df['Gender'].value_counts())

print(df['Product Category'].value_counts())
print("Mean Total Amount:", df['Total Amount'].mean())
print("Median Total Amount:", df['Total Amount'].median())
print("Mode Total Amount:", df['Total Amount'].mode()[0])
df.set_index('Date', inplace=True)

monthly_sales = df['Total Amount'].resample('M').sum()

plt.figure(figsize=(12,6))
monthly_sales.plot()
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Total Sales")
plt.grid(True)
plt.show()

category_sales = df.groupby('Product Category')['Total Amount'].sum()
print("Sales by Product Category:")
print(category_sales)

category_sales.plot(kind='bar')
plt.ylabel('Total Sales')
plt.title('Total Sales by Product Category')
plt.show()

top_customers = df.groupby('Customer ID')['Total Amount'].sum().sort_values(ascending=False).head(10)
print("Top 10 Customers by Total Purchase:")
print(top_customers)

top_customers.plot(kind='bar', figsize=(12,6), title='Top 10 Customers by Total Purchase')
plt.ylabel('Total Amount')
plt.show()

gender_sales = df.groupby('Gender')['Total Amount'].sum()
print("\nTotal Sales by Gender:")
print(gender_sales)

gender_sales.plot(kind='bar', title='Sales by Gender', color=['skyblue','orange'])
plt.ylabel('Total Amount')
plt.show()
# Save Recommendations
with open("EDA_Recommendations.txt", "w") as f:
    f.write("Top-selling categories: Electronics & Clothing\n")
    f.write("Loyalty programs for top customers\n")
    f.write("Promotions to increase average transaction value\n")
    f.write("Marketing campaigns for both genders\n")
    f.write("Targeted campaigns for 30-50 age group\n")

print("Recommendations saved successfully!")