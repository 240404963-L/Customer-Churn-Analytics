import psycopg2
from getpass import getpass

try:
    connection = psycopg2.connect(
        host="localhost",
        database="customer_churn_db",
        user="postgres",
        password=getpass("Database password: "),
        port=5432
    )

    print("Database connection successful!")
    connection.close()

except Exception as error:
    print("Connection failed:", error)