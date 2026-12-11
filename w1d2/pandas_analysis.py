from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
SOURCE_CSV = PROJECT_DIR / "india_electricity_access.csv"
CLEANED_CSV = PROJECT_DIR / "india_electricity_access_cleaned.csv"
CLEANED_PARQUET = PROJECT_DIR / "india_electricity_access_cleaned.parquet"
FIRST_YEAR = 2000

INDICATOR_LABELS = pd.DataFrame(
    {
        "indicator_code": ["EG.ELC.ACCS.ZS", "EG.ELC.ACCS.RU.ZS", "EG.ELC.ACCS.UR.ZS"],
        "population_group": ["National", "Rural", "Urban"],
    }
)


def main():
    raw = pd.read_csv(SOURCE_CSV)
    print("Raw dataset shape:", raw.shape)
    print("\nColumn data types:")
    print(raw.dtypes.to_string())
    print("\nFirst 10 rows:")
    print(raw.head(10).to_string(index=False))

    # Filter for India from 2000 onward and keep valid percentages from 0 to 100.
    valid_rows = (
        raw["country_code"].eq("IND")
        & raw["year"].ge(FIRST_YEAR)
        & raw["access_percent"].between(0, 100)
    )
    filtered = raw.loc[valid_rows].drop_duplicates()
    if filtered.empty:
        raise ValueError("The CSV has no valid India electricity-access observations.")

    # Merge with the lookup so the indicator codes have readable population labels.
    cleaned = filtered.merge(
        INDICATOR_LABELS, on="indicator_code", how="left", validate="many_to_one"
    )
    if cleaned["population_group"].isna().any():
        raise ValueError("The CSV contains an electricity indicator without a label.")
    if cleaned.duplicated(["year", "population_group"]).any():
        raise ValueError("The CSV contains conflicting values for the same year and group.")
    cleaned = cleaned.sort_values(["year", "population_group"]).reset_index(drop=True)
    print("\nFiltered and labeled dataset shape:", cleaned.shape)

    # Group by population to count observations and calculate the mean annual percentage.
    group_summary = cleaned.groupby("population_group")["access_percent"].agg(
        observations="count", mean_access_percent="mean"
    )
    print("\nElectricity access by population group:")
    print(group_summary.round(2).to_string())

    # Pivot years into rows and population groups into side-by-side columns.
    access_by_year = cleaned.pivot_table(
        index="year", columns="population_group", values="access_percent", aggfunc="mean"
    )
    print("\nElectricity access by year (%), ten most recent years:")
    print(access_by_year.tail(10).round(2).to_string())

    cleaned.to_csv(CLEANED_CSV, index=False, lineterminator="\n")
    cleaned.to_parquet(CLEANED_PARQUET, index=False, engine="pyarrow", compression="snappy")
    csv_bytes = CLEANED_CSV.stat().st_size
    parquet_bytes = CLEANED_PARQUET.stat().st_size

    print("\nExport sizes:")
    print(f"{CLEANED_CSV.name} {csv_bytes:,} bytes")
    print(f"{CLEANED_PARQUET.name} {parquet_bytes:,} bytes")
    print(f"Parquet size / CSV size: {parquet_bytes / csv_bytes:.2f}x")


if __name__ == "__main__":
    main()
