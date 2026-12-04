"""
analysis_tasks.py
Reusable functions for the AI job market project.

Member 1 (data and structure): load_data, inspect_data, clean_data,
add_features, save_data.
Member 2 adds the OOP classes (AnalysisTask, ...) at the bottom of this file.
"""

import os
import pandas as pd

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# LIST: the columns the analysis cannot work without (order matters for display)
REQUIRED_COLUMNS = [
    "id", "title", "company", "category", "country_name", "currency",
    "salary_min", "salary_max", "salary_avg", "salary_is_predicted",
    "is_ai_related", "contract_type", "contract_time", "created_date",
]

# LIST: columns we drop because the analysis does not use them
UNUSED_COLUMNS = ["description", "created", "search_country"]

# DICTIONARY: currency -> fixed exchange rate to USD.
# ASSUMPTION: approximate rates, used only so salaries can be compared
# on one scale. They are not official rates for a specific day.
RATES_TO_USD = {"USD": 1.0, "GBP": 1.27, "INR": 0.012}

# DICTIONARY: currency -> smallest believable ANNUAL salary.
# Values below this are hourly or daily rates entered by mistake (e.g. 13 GBP).
MIN_ANNUAL_SALARY = {"USD": 5000, "GBP": 5000, "INR": 50000}


# ---------------------------------------------------------------------------
# 1. Load
# ---------------------------------------------------------------------------

def load_data(path, required_columns=REQUIRED_COLUMNS):
    """Read the CSV file and make sure the required columns exist.

    Returns a DataFrame. Raises a clear error if the file or a column is missing.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Data file not found: '{path}'. Put raw.csv inside the data/ folder."
        )

    df = pd.read_csv(path)

    # SET: set difference gives the missing columns in one step
    missing = set(required_columns) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    print(f"Loaded {len(df)} rows and {df.shape[1]} columns from {path}")
    return df


# ---------------------------------------------------------------------------
# 2. Inspect
# ---------------------------------------------------------------------------

def inspect_data(df):
    """Print shape, data types, missing values and duplicates.

    Returns a dictionary with the main numbers so they can be reported.
    """
    missing_per_column = df.isna().sum()
    missing_per_column = missing_per_column[missing_per_column > 0]

    report = {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "missing_values": missing_per_column.to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_ids": int(df["id"].duplicated().sum()),
    }

    print("Shape:", df.shape)
    print("\nData types:\n", df.dtypes)
    print("\nMissing values per column:\n", missing_per_column)
    print("\nFully duplicated rows:", report["duplicate_rows"])
    print("Duplicated job ids:", report["duplicate_ids"])
    print("\nCurrencies:", df["currency"].value_counts().to_dict())
    print("Salary range:", df["salary_avg"].min(), "to", df["salary_avg"].max())
    return report


# ---------------------------------------------------------------------------
# 3. Clean
# ---------------------------------------------------------------------------

def clean_data(df):
    """Apply the cleaning decisions and print how many rows each step removes.

    Returns (cleaned DataFrame, log) where log is a list of (step, rows_left).
    """
    df = df.copy()
    log = [("start", len(df))]

    # Step 1: drop columns the analysis does not use
    df = df.drop(columns=[c for c in UNUSED_COLUMNS if c in df.columns])

    # Step 2: tidy text columns (extra spaces)
    for col in ["title", "company", "category", "country_name", "currency"]:
        df[col] = df[col].astype("string").str.strip()

    # Step 3: remove exact duplicate rows and repeated job ids
    df = df.drop_duplicates()
    df = df.drop_duplicates(subset="id")
    log.append(("remove exact duplicates", len(df)))

    # Step 4: remove re-posted ads (same title, company, location and salary)
    df = df.drop_duplicates(subset=["title", "company", "location", "salary_avg"])
    log.append(("remove re-posted ads", len(df)))

    # Step 5: remove rows without a salary.
    # We do NOT fill them with 0: zero would mean "unpaid", which is false.
    df = df.dropna(subset=["salary_avg"])
    log.append(("remove missing salary", len(df)))

    # Step 6: remove invalid salaries (negative, min > max, or too small to be annual)
    df = df[df["salary_avg"] > 0]
    # salary_min = 0 means the employer gave no minimum, so the average
    # (min + max) / 2 would be only half the real salary
    df = df[df["salary_min"] > 0]
    df = df[df["salary_min"] <= df["salary_max"]]
    min_allowed = df["currency"].map(MIN_ANNUAL_SALARY)
    df = df[df["salary_avg"] >= min_allowed]
    log.append(("remove invalid salaries", len(df)))

    # Step 7: missing categories become "unknown" (a real label, not a guess)
    for col in ["contract_type", "contract_time", "company"]:
        df[col] = df[col].fillna("unknown")

    # Step 8: correct data types
    df["created_date"] = pd.to_datetime(df["created_date"], errors="coerce")
    df["is_ai_related"] = df["is_ai_related"].astype(bool)
    df["salary_is_predicted"] = df["salary_is_predicted"].astype(int)

    if df.empty:
        raise ValueError("Cleaning removed every row. Check the cleaning rules.")

    df = df.reset_index(drop=True)

    print("Rows after each cleaning step:")
    for step, rows in log:
        print(f"  {step:<28} {rows}")
    print(f"Removed {log[0][1] - len(df)} rows in total; {len(df)} rows remain.")
    return df, log


# ---------------------------------------------------------------------------
# 4. Derived attributes
# ---------------------------------------------------------------------------

def add_features(df, rates=RATES_TO_USD):
    """Add new columns computed from existing ones. Returns a new DataFrame."""
    df = df.copy()

    unknown = set(df["currency"].unique()) - set(rates)
    if unknown:
        raise ValueError(f"No exchange rate for currency: {sorted(unknown)}")

    # Salary on one scale (USD) so countries can be compared
    df["salary_usd"] = (df["salary_avg"] * df["currency"].map(rates)).round(2)

    # Width of the advertised salary range
    df["salary_range"] = df["salary_max"] - df["salary_min"]

    # Readable label for charts
    df["job_type"] = df["is_ai_related"].map({True: "AI", False: "Non-AI"})

    # Was the salary written by the employer or estimated by the website?
    df["salary_source"] = df["salary_is_predicted"].map({0: "Actual", 1: "Estimated"})

    # Year the job was posted
    df["posted_year"] = df["created_date"].dt.year

    return df


# ---------------------------------------------------------------------------
# 5. Save
# ---------------------------------------------------------------------------

def save_data(df, path="outputs/cleaned_data.csv"):
    """Save the cleaned data and return the path."""
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Saved {len(df)} rows to {path}")
    return path


# ---------------------------------------------------------------------------
# 6. Figure 1: salary distribution
# ---------------------------------------------------------------------------

def plot_salary_distribution(df, countries=("United States", "United Kingdom"),
                             path="outputs/figures/fig1_salary_distribution.png"):
    """Histogram of annual salary (USD) for the chosen countries.

    India is left out by default: only 17 jobs there have a salary.
    Saves the figure and returns its path.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    data = df[df["country_name"].isin(countries)]
    if data.empty:
        raise ValueError(f"No rows for countries: {countries}")

    median = data["salary_usd"].median()

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(data=data, x="salary_usd", bins=40, color="#4C72B0", ax=ax)
    ax.axvline(median, color="#C44E52", linestyle="--", linewidth=2,
               label=f"Median = ${median:,.0f}")

    ax.set_title("Distribution of advertised annual salaries (US and UK)")
    ax.set_xlabel("Annual salary (USD)")
    ax.set_ylabel("Number of jobs")
    ax.xaxis.set_major_formatter(lambda x, _: f"${x/1000:,.0f}k")
    ax.legend()
    fig.tight_layout()

    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.show()
    print(f"Saved figure to {path}")
    return path


# ---------------------------------------------------------------------------
# Member 2: OOP classes (AnalysisTask, GroupComparison, CategorySummary)
# ---------------------------------------------------------------------------

class AnalysisTask:
    def __init__(self, title):
        self.title = title

    def run(self, data):
        raise NotImplementedError("every title have his way in maltipication")


class GroupComparison(AnalysisTask):
    def __init__(self):
        # Inhert the title attribute
        super().__init__("Group Comparison")

    def run(self, data):
        # 1. Chack the input
        needed = {"country_name", "job_type", "salary_usd"}
        missing = needed - set(data.columns)
        if missing:
            raise ValueError(f"Missing columns : {missing}")
        if len(data) == 0:
            raise ValueError("No data to compare.")

            # 2. we calcu the mean , counts , medians per country , one colum per jop type
        counts = pd.crosstab(data["country_name"], data["job_type"])
        means = pd.pivot_table(data, values="salary_usd", index="country_name",
                               columns="job_type", aggfunc="mean")
        medians = pd.pivot_table(data, values="salary_usd", index="country_name",
                                 columns="job_type", aggfunc="median")

        # 3. Print a clear message when a country is missing one of the groups
        for country in counts.index:
            for group in ["AI", "Non-AI"]:
                if group not in counts.columns or counts.loc[country, group] == 0:
                    print(f"{country} has no {group} jobs, comparison skipped.")

        return {"count": counts, "mean": means, "median": medians}


class CategorySummary(AnalysisTask):
    """Average salary of every job category inside each country."""

    def __init__(self, min_jobs=5):
        # Inherit the title, and store the minimum group size
        super().__init__("Category Summary")
        self.min_jobs = min_jobs

    def run(self, data):
        # 1. Check the input
        needed = {"country_name", "category", "salary_usd"}
        missing = needed - set(data.columns)
        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")
        if len(data) == 0:
            raise ValueError("No data to summarize.")

        # 2. One row per (country, category): number of jobs, mean and median salary
        summary = data.groupby(["country_name", "category"])["salary_usd"].agg(
            ["count", "mean", "median"])
        summary = summary.reset_index()  # turn the keys back into normal columns

        # 3. Split the groups
        enough = summary[summary["count"] >= self.min_jobs]
        small = summary[summary["count"] < self.min_jobs]

        # 4. what was left out instead of hiding it
        if len(small) > 0:
            print(f"{len(small)} country-category groups have fewer than "
                  f"{self.min_jobs} jobs and were left out of the summary.")
        if len(enough) == 0:
            print(f"No group has at least {self.min_jobs} jobs.")

        # 5. sorted as Highest average salary first
        enough = enough.sort_values("mean", ascending=False)
        return {"summary": enough, "excluded": small}
