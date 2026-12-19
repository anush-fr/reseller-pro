"""Data inspection and cleaning script matching Chapter 1, Section 8 of the report."""
import re
import pandas as pd

INPUT_CSV = "used_cars_dataset_v2.csv"
OUTPUT_CSV = "used_cars_cleaned.csv"


def to_numeric_clean(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .apply(lambda s: re.sub(r"[^0-9.]", "", s))
        .replace("", pd.NA)
        .astype(float)
    )


def main():
    df = pd.read_csv(INPUT_CSV)
    print(f"Raw shape: {df.shape}")

    # Strip whitespace from column names and string cells
    df.columns = df.columns.str.strip()
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip().replace({"nan": pd.NA, "": pd.NA})

    # Remove duplicates
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Duplicates removed: {before - len(df)}")
    print("\nMissing values before numeric parsing:")
    print(df.isnull().sum())

    # Convert numeric fields
    for col in ["Year", "Age", "kmDriven", "AskPrice"]:
        if col in df.columns:
            df[col] = to_numeric_clean(df[col])

    # Parse PostedDate and extract PostedYear / PostedMonth
    parsed = pd.to_datetime(df["PostedDate"], format="%b-%y", errors="coerce")
    mask = parsed.isna()
    if mask.any():
        parsed.loc[mask] = pd.to_datetime(df.loc[mask, "PostedDate"], errors="coerce")
    df["PostedYear"] = parsed.dt.year
    df["PostedMonth"] = parsed.dt.month

    # Drop rows missing target AskPrice
    df = df.dropna(subset=["AskPrice"]).reset_index(drop=True)

    # Drop PostedDate and AdditionInfo as specified in the report
    drop_cols = [c for c in ["PostedDate", "AdditionInfo"] if c in df.columns]
    df = df.drop(columns=drop_cols)

    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nCleaned shape: {df.shape}")
    print(f"Saved cleaned dataset to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
