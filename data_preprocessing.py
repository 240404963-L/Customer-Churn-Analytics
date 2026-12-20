import pandas as pd
from sqlalchemy import create_engine, URL
from getpass import getpass

# Database connection
url = URL.create(
    drivername="postgresql+psycopg2",
    username="postgres",
    password=getpass("Database password: "),
    host="localhost",
    port=5432,
    database="customer_churn_db"
)

engine = create_engine(url)

# Load data from PostgreSQL
df = pd.read_sql_query("SELECT * FROM customers;", engine)

print("Original dataset shape:", df.shape)

# Convert total_charges to numeric
df["total_charges"] = pd.to_numeric(
    df["total_charges"], errors="coerce"
)

# Check missing values
print("\nMissing values before cleaning:")
print(df.isnull().sum())

# Remove rows with missing total_charges
df = df.dropna(subset=["total_charges"]).copy()

# Convert target variable to numeric
df["churn"] = df["churn"].map({"Yes": 1, "No": 0})

# Display cleaned dataset
print("\nCleaned dataset shape:", df.shape)

print("\nMissing values after cleaning:")
print(df.isnull().sum())

print("\nFirst 5 customers:")
print(df.head())

engine.dispose()