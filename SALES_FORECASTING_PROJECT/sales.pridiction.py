import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, confusion_matrix

# 1. Load and Clean
df = pd.read_csv("RoS_test.csv")
df = df.drop(columns=["Unnamed: 0"], errors="ignore")
df = df.dropna(how="all")

# 2. Standardize Column Names
df.columns = df.columns.str.strip().str.replace(" ", "_").str.lower()

# 3. Data Types (RoS_test ke hisab se)
df["month"] = df["month"].astype(int)
df["open"] = df["open"].astype(int)

# 4. Analysis: Monthly Open Stores 
# (Kyunki aapke data mein 'sales' nahi hai, hum 'open' status use kar rahe hain)
month_grp = df.groupby("month")["open"].sum()

# 5. Plotting
plt.figure(figsize=(15, 8))
plt.bar(month_grp.index, month_grp.values, color='skyblue')

# Labels sahi karein
plt.xticks(range(1, 13), ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"])
plt.title("Monthly Store Operational Status (Open Count)")
plt.xlabel("Month")
plt.ylabel("Total Stores Open")

plt.show()

# 6. City/Store Analysis (Agar aapke data mein 'store' column hai)
print("Top Stores in Data:")
print(df['store'].value_counts().head())