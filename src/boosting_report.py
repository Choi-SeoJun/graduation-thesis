"""Publish the five-day exploratory boosting accounts using the development metrics."""
from src.baselines import OUTPUT as BASELINES
from src.fetch_market import ROOT, SYMBOLS, write_csv
from src.news_schema import CONDITIONS
from src.report import read as read_csv
from src.server_train import RESULTS, YEARS
from src.validation_report import baseline_columns, validation_cell


def main():
    baselines = read_csv(BASELINES / "annual.csv")
    rows = []
    for symbol in SYMBOLS:
        for year in YEARS:
            year_dir = RESULTS / "boosting/paired-observed/h5" / symbol / str(year)
            common = baseline_columns(baselines, symbol, year)
            for condition in CONDITIONS:
                rows.append(validation_cell(year_dir, symbol, year, condition, "boosting", common))

    write_csv(ROOT / "research/development_boosting.csv", list(rows[0]), rows)
    print(f"{len(rows)} boosting validation rows")


if __name__ == "__main__":
    main()
