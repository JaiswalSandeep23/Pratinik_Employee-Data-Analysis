import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. Load CSV
df = pd.read_csv("employees.csv")

# 2. Basic info
print("First 5 rows:")
print(df.head())
print("\nData shape (rows, columns):", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nInfo:")
print(df.info())
print("\nDescribe:")
print(df.describe())

# 3. Data cleaning / type conversion
df["Start Date"] = pd.to_datetime(df["Start Date"])
df["Last Login Time"] = pd.to_datetime(df["Last Login Time"])
df["Senior Management"] = df["Senior Management"].astype(bool)

# 4. Handle missing values
df["Team"] = df["Team"].fillna("Unknown")
df = df.dropna(subset=["Salary", "Bonus %"])
df = df.drop_duplicates()

# 5. Feature engineering
df["Bonus Amount"] = df["Salary"] * df["Bonus %"] / 100
df["Total Compensation"] = df["Salary"] + df["Bonus Amount"]

today = pd.Timestamp.today()
df["Years In Company"] = (today - df["Start Date"]).dt.days / 365

# 6. NumPy statistics on Salary
salary = df["Salary"].to_numpy()

print("\nSalary Statistics (NumPy):")
print("Mean:", np.mean(salary))
print("Median:", np.median(salary))
print("Std Dev:", np.std(salary))
print("Min:", np.min(salary))
print("Max:", np.max(salary))
print("25th percentile:", np.percentile(salary, 25))
print("75th percentile:", np.percentile(salary, 75))

# 7. Groupby summaries
print("\nAverage salary by Gender:")
print(df.groupby("Gender")["Salary"].mean())

print("\nAverage salary by Team:")
print(df.groupby("Team")["Salary"].mean())

print("\nEmployee count by Team:")
print(df["Team"].value_counts())

print("\nAverage salary by Team and Gender:")
print(df.groupby(["Team", "Gender"])["Salary"].mean())

# 8. Visualizations (Matplotlib)

# Salary distribution
plt.figure()
plt.hist(df["Salary"], bins=20)
plt.title("Salary Distribution")
plt.xlabel("Salary")
plt.ylabel("Number of Employees")
plt.tight_layout()
plt.savefig("salary_distribution.png")

# Salary by Gender (boxplot)
plt.figure()
df.boxplot(column="Salary", by="Gender")
plt.title("Salary by Gender")
plt.suptitle("")
plt.xlabel("Gender")
plt.ylabel("Salary")
plt.tight_layout()
plt.savefig("salary_by_gender.png")

# Average salary by Team (bar chart)
avg_salary_team = df.groupby("Team")["Salary"].mean().sort_values()
plt.figure(figsize=(10, 5))
avg_salary_team.plot(kind="bar")
plt.title("Average Salary by Team")
plt.xlabel("Team")
plt.ylabel("Average Salary")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("avg_salary_by_team.png")

# Gender distribution (pie chart)
gender_counts = df["Gender"].value_counts()
plt.figure()
gender_counts.plot(kind="pie", autopct="%1.1f%%")
plt.title("Gender Distribution")
plt.ylabel("")
plt.tight_layout()
plt.savefig("gender_distribution.png")

# Employees joined per year (line chart)
df["Year"] = df["Start Date"].dt.year
year_counts = df["Year"].value_counts().sort_index()

plt.figure()
year_counts.plot(kind="line", marker="o")
plt.title("Employees Joined per Year")
plt.xlabel("Year")
plt.ylabel("Number of Employees")
plt.tight_layout()
plt.savefig("employees_joined_per_year.png")

print("\nAnalysis complete. Charts saved as PNG files in the current folder.")
