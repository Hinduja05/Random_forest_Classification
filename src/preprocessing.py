import pandas as pd
import os

# ---------------------------------------------------
# CREATE PROCESSED FOLDER
# ---------------------------------------------------

os.makedirs(
    "../data/processed",
    exist_ok=True
)

# ---------------------------------------------------
# LOAD DATA
# ---------------------------------------------------

df = pd.read_csv(
    "../data/raw/car_price_dataset.csv"
)

# ---------------------------------------------------
# REMOVE NULL VALUES
# ---------------------------------------------------

df = df.dropna()

# ---------------------------------------------------
# REMOVE DUPLICATES
# ---------------------------------------------------

df = df.drop_duplicates()

# ---------------------------------------------------
# CREATE PRICE CATEGORY
# ---------------------------------------------------

def classify_price(price):

    if price < 7000:
        return 0

    elif price < 12000:
        return 1

    else:
        return 2

df["Price_Category"] = df["Price"].apply(
    classify_price
)

# ---------------------------------------------------
# SAVE CLEANED DATA
# ---------------------------------------------------

df.to_csv(
    "../data/processed/cleaned_car_price.csv",
    index=False
)

print("Data preprocessing completed")