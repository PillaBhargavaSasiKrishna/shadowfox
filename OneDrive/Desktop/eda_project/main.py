import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create output directories
os.makedirs("output/graphs", exist_ok=True)
os.makedirs("output/reports", exist_ok=True)

# Load dataset
df = pd.read_csv("dataset/student.csv")

# Display first 5 records
print("First 5 Records:")
print(df.head())

# Dataset shape
print("\nDataset Shape:")
print(df.shape)

# Column information
print("\nDataset Information:")
df.info()

# Statistical summary
print("\nStatistical Summary:")
print(df.describe())

print("\nDataset loaded successfully!")






# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Total missing values
print("\nTotal Missing Values:")
print(df.isnull().sum().sum())

# Duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Unique values
print("\nUnique Values:")
print(df.nunique())

# Data types
print("\nData Types:")
print(df.dtypes)

# Save data quality report
quality_report = pd.DataFrame({
    "Column": df.columns,
    "Missing_Values": df.isnull().sum().values,
    "Unique_Values": df.nunique().values,
    "Data_Type": df.dtypes.astype(str).values
})

quality_report.to_csv(
    "output/reports/data_quality_report.csv",
    index=False
)

print("\nData quality analysis completed!")





plt.figure(figsize=(8, 5))

sns.histplot(
    df["cgpa"],
    bins=20,
    kde=True
)

plt.title("CGPA Distribution")
plt.xlabel("CGPA")
plt.ylabel("Number of Students")

plt.savefig("output/graphs/cgpa_distribution.png")
plt.close()





plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x="placement_status"
)

plt.title("Student Placement Distribution")
plt.xlabel("Placement Status")
plt.ylabel("Number of Students")

plt.savefig("output/graphs/placement_distribution.png")
plt.close()




plt.figure(figsize=(8, 5))

sns.histplot(
    df["study_hours_per_day"],
    bins=15,
    kde=True
)

plt.title("Daily Study Hours Distribution")
plt.xlabel("Study Hours Per Day")
plt.ylabel("Number of Students")

plt.savefig("output/graphs/study_hours_distribution.png")
plt.close()






plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="internships_count"
)

plt.title("Number of Internships")
plt.xlabel("Internships")
plt.ylabel("Number of Students")

plt.savefig("output/graphs/internships_distribution.png")
plt.close()






plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="placement_status",
    y="cgpa"
)

plt.title("CGPA vs Placement Status")
plt.xlabel("Placement Status")
plt.ylabel("CGPA")

plt.savefig("output/graphs/cgpa_vs_placement.png")
plt.close()





plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="placement_status",
    y="coding_skill_score"
)

plt.title("Coding Skills vs Placement")
plt.xlabel("Placement Status")
plt.ylabel("Coding Skill Score")

plt.savefig("output/graphs/coding_vs_placement.png")
plt.close()







plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="internships_count",
    hue="placement_status"
)

plt.title("Internships vs Placement")
plt.xlabel("Number of Internships")
plt.ylabel("Number of Students")

plt.savefig("output/graphs/internships_vs_placement.png")
plt.close()






plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="study_hours_per_day",
    y="cgpa",
    hue="placement_status",
    alpha=0.5
)

plt.title("Study Hours vs CGPA")
plt.xlabel("Study Hours Per Day")
plt.ylabel("CGPA")

plt.savefig("output/graphs/study_hours_vs_cgpa.png")
plt.close()













#correlattion analysis



# Select numerical columns
numeric_df = df.select_dtypes(include=np.number)

# Calculate correlation
correlation = numeric_df.corr()

# Display correlation
print("\nCorrelation Matrix:")
print(correlation)

# Create heatmap
plt.figure(figsize=(16, 12))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Student Dataset Correlation Heatmap")

plt.tight_layout()

plt.savefig(
    "output/graphs/correlation_heatmap.png"
)

plt.close()

# Save correlation matrix
correlation.to_csv(
    "output/reports/correlation_matrix.csv"
)

print("\nCorrelation analysis completed!")






#step 9:convert placement status to numerical values


# Convert placement status
placement_numeric = df["placement_status"].map({
    "Placed": 1,
    "Not Placed": 0
})

# Calculate correlation with placement
placement_corr = numeric_df.corrwith(
    placement_numeric
)

# Sort correlations
placement_corr = placement_corr.sort_values(
    ascending=False
)

print("\nFeatures Related to Placement:")
print(placement_corr)

# Save results
placement_corr.to_csv(
    "output/reports/placement_correlations.csv"
)

# Plot top 10 features
top_features = placement_corr.dropna().drop(
    "salary_package_lpa",
    errors="ignore"
).drop(
    "student_id",
    errors="ignore"
).sort_values().tail(10)

plt.figure(figsize=(10, 6))

top_features.plot(kind="barh")

plt.title("Top 10 Features Correlated with Placement")
plt.xlabel("Correlation")

plt.tight_layout()

plt.savefig(
    "output/graphs/top_placement_factors.png"
)

plt.close()




#generate eda report


with open(
    "output/reports/EDA_Report.txt",
    "w"
) as file:

    file.write("EXPLORATORY DATA ANALYSIS REPORT\n")
    file.write("=" * 50 + "\n\n")

    # Dataset information
    file.write("1. DATASET INFORMATION\n")
    file.write("-" * 30 + "\n")

    file.write(f"Total Rows: {df.shape[0]}\n")
    file.write(f"Total Columns: {df.shape[1]}\n")

    file.write(
        f"Missing Values: {df.isnull().sum().sum()}\n"
    )

    file.write(
        f"Duplicate Rows: {df.duplicated().sum()}\n\n"
    )

    # Statistical summary
    file.write("2. STATISTICAL SUMMARY\n")
    file.write("-" * 30 + "\n")

    file.write(
        df.describe().to_string()
    )

    file.write("\n\n3. PLACEMENT DISTRIBUTION\n")
    file.write("-" * 30 + "\n")

    file.write(
        df["placement_status"].value_counts().to_string()
    )

    file.write("\n\n4. TOP PLACEMENT CORRELATIONS\n")
    file.write("-" * 30 + "\n")

    file.write(
        placement_corr.dropna()
        .sort_values(ascending=False)
        .head(10)
        .to_string()
    )

    file.write("\n\n5. KEY OBSERVATIONS\n")
    file.write("-" * 30 + "\n")

    file.write(
        "Explore the generated graphs and correlation "
        "results to identify important student placement patterns.\n"
    )

print("\nEDA Report generated successfully!")
print("\nEDA Project Completed!")





