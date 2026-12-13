import argparse
from pathlib import Path
from typing import TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph


FOLDER = Path(__file__).resolve().parent
INPUT_CSV = FOLDER.parent / "w1d2" / "india-electricity-access.csv"
OUTPUT_CSV = FOLDER / "clean data.csv"
KEY_COLUMNS = ["country_code", "indicator_code", "year"]
COLUMNS = [*KEY_COLUMNS, "access_percent"]


class CleaningState(TypedDict, total=False):
    source: Path
    output: Path
    raw: pd.DataFrame
    cleaned: pd.DataFrame


def load_and_inspect(state: CleaningState):
    # Read text first so invalid numeric cells can be counted during cleaning.
    raw = pd.read_csv(state["source"], dtype="string")
    missing = sorted(set(COLUMNS) - set(raw.columns))
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    raw = raw[COLUMNS]

    print("Input shape:", raw.shape)
    print("\nInput data types:")
    print(raw.dtypes.to_string())
    print("\nFirst five rows:")
    print(raw.head().to_string(index=False))
    print("\nMissing values before cleaning:")
    print(raw.isna().sum().to_string())
    return {"raw": raw}


def clean_rows(raw: pd.DataFrame):
    # Standardize codes and convert years and percentages to numbers.
    year = pd.to_numeric(raw["year"], errors="coerce").astype("float64")
    percent = pd.to_numeric(raw["access_percent"], errors="coerce").astype("float64")
    country = raw["country_code"].fillna("").str.strip().str.upper()
    indicator = raw["indicator_code"].fillna("").str.strip().str.upper()

    normalized = raw.assign(
        country_code=country, indicator_code=indicator, year=year, access_percent=percent
    )
    valid = (
        country.str.fullmatch(r"[A-Z]{3}")
        & indicator.ne("")
        & year.between(1900, 2100)
        & year.mod(1).eq(0)
        & percent.between(0, 100)
    )
    valid_rows = normalized.loc[valid]
    unique_rows = valid_rows.drop_duplicates()
    if unique_rows.empty:
        raise ValueError("No valid electricity access rows remain after cleaning.")
    if unique_rows.duplicated(KEY_COLUMNS).any():
        raise ValueError("Conflicting percentages for the same country, indicator, and year.")

    cleaned = (
        unique_rows.astype({"year": "int64", "access_percent": "float64"})
        .sort_values(KEY_COLUMNS)
        .reset_index(drop=True)
    )
    removed_invalid = len(raw) - len(valid_rows)
    removed_duplicates = len(valid_rows) - len(unique_rows)
    return cleaned, removed_invalid, removed_duplicates


def clean(state: CleaningState):
    cleaned, invalid_count, duplicate_count = clean_rows(state["raw"])
    print(f"\nRemoved invalid or incomplete rows: {invalid_count}")
    print(f"Removed exact duplicates: {duplicate_count}")
    print("Clean shape:", cleaned.shape)
    print("\nClean data types:")
    print(cleaned.dtypes.to_string())
    print("\nMissing values after cleaning:")
    print(cleaned.isna().sum().to_string())
    print("\nElectricity access (%) summary:")
    print(cleaned["access_percent"].describe().round(2).to_string())
    return {"cleaned": cleaned}


def export(state: CleaningState):
    state["cleaned"].to_csv(state["output"], index=False, lineterminator="\n")
    print(f"\nSaved: {state['output'].name}")
    return {"output": state["output"]}


def build_workflow():
    # LangGraph runs these local Pandas steps in order.
    graph = StateGraph(CleaningState)
    graph.add_node("load", load_and_inspect)
    graph.add_node("clean", clean)
    graph.add_node("export", export)
    graph.add_edge(START, "load")
    graph.add_edge("load", "clean")
    graph.add_edge("clean", "export")
    graph.add_edge("export", END)
    return graph.compile()


def main():
    parser = argparse.ArgumentParser(description="Inspect and clean electricity access data.")
    parser.add_argument("--input", type=Path, default=INPUT_CSV)
    parser.add_argument("--output", type=Path, default=OUTPUT_CSV)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Choose a different file for the cleaned output.")

    build_workflow().invoke({"source": args.input, "output": args.output})


if __name__ == "__main__":
    main()
