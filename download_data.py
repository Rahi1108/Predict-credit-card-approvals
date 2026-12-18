from pathlib import Path
from urllib.request import urlopen

import pandas as pd


URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/credit-screening/crx.data"
COLUMNS = [
    "Gender",
    "Age",
    "Debt",
    "Married",
    "BankCustomer",
    "EducationLevel",
    "Ethnicity",
    "YearsEmployed",
    "PriorDefault",
    "Employed",
    "CreditScore",
    "DriversLicense",
    "Citizen",
    "ZipCode",
    "Income",
    "approved",
]


def main() -> None:
    output = Path("data/crx.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(URL, timeout=30) as response:
        raw = response.read()
    output.write_bytes(raw)
    df = pd.read_csv(output, header=None, names=COLUMNS)
    df.to_csv(output, index=False)
    print(f"Saved {len(df)} records to {output}")


if __name__ == "__main__":
    main()
