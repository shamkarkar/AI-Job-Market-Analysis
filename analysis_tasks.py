import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# LIST: the columns the analysis cannot work without
REQUIRED_COLUMNS = [
    "id", "title", "company", "category", "country_name", "currency",
    "salary_min", "salary_max", "salary_avg", "salary_is_predicted",
    "is_ai_related", "contract_type", "contract_time", "created_date",
]

# LIST: columns the analysis does not use
UNUSED_COLUMNS = ["description", "created", "search_country"]

# DICTIONARY: currency -> fixed exchange rate to USD.
# ASSUMPTION: approximate rates, used only to compare salaries on one scale.
RATES_TO_USD = {"USD": 1.0, "GBP": 1.27, "INR": 0.012}

# DICTIONARY: currency -> smallest believable ANNUAL salary.
# Smaller values are hourly or daily rates entered by mistake (e.g. 13 GBP).
MIN_ANNUAL_SALARY = {"USD": 5000, "GBP": 5000, "INR": 50000}


# ---------------------------------------------------------------------------
# 1. Load
# ---------------------------------------------------------------------------

def load_data(path, required_columns=REQUIRED_COLUMNS):
    """Read the CSV file and check that the required columns exist."""
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        raise FileNotFoundError(
            "Data file not found: " + path + ". Put raw.csv inside the data folder."
        )

    # SET: the set difference gives the missing columns in one step
    missing = set(required_columns) - set(df.columns)
    if len(missing) > 0:
        raise ValueError("Missing required columns: " + str(sorted(missing)))

    print("Loaded", df.shape[0], "rows and", df.shape[1], "columns from", path)
    return df


# ---------------------------------------------------------------------------
# 2. Inspect
# ---------------------------------------------------------------------------

def inspect_data(df):
    """Print shape, data types, missing values and duplicates.

    Returns a dictionary with the main numbers.
    """
    missing_per_column = df.isna().sum()
    missing_per_column = missing_per_column[missing_per_column > 0]

    report = {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "missing_values": missing_per_column,
        "duplicate_rows": df.duplicated().sum(),
        "duplicate_ids": df["id"].duplicated().sum(),
    }

    print("Shape:", df.shape)
    print("\nData types:\n", df.dtypes)
    print("\nMissing values per column:\n", missing_per_column)
    print("\nFully duplicated rows:", report["duplicate_rows"])
    print("Duplicated job ids:", report["duplicate_ids"])
    print("\nJobs per currency:\n", df["currency"].value_counts())
    print("\nSalary range:", df["salary_avg"].min(), "to", df["salary_avg"].max())
    return report


# ---------------------------------------------------------------------------
# 3. Clean
# ---------------------------------------------------------------------------

def clean_data(df):
    """Apply the cleaning decisions and report the rows left after each step.

    Rows with a missing salary are KEPT: they still count as job postings
    (needed for the share of AI jobs), and pandas skips NaN in mean() and
    median(), so they are left out of the salary analysis automatically.

    Returns (cleaned DataFrame, log) where log is a list of (step, rows_left).
    """
    df = df.copy()
    log = [("start", len(df))]

    # Step 1: drop columns the analysis does not use
    df = df.drop(columns=UNUSED_COLUMNS)

    # Step 2: remove extra spaces from text columns
    for col in ["title", "company", "category", "country_name", "currency"]:
        df[col] = df[col].str.strip()

    # Step 3: remove exact duplicate rows and repeated job ids
    df = df.drop_duplicates()
    df = df.drop_duplicates(subset=["id"])
    log.append(("remove exact duplicates", len(df)))

    # Step 4: remove re-posted ads (same title, company, location and salary)
    df = df.drop_duplicates(subset=["title", "company", "location", "salary_avg"])
    log.append(("remove re-posted ads", len(df)))

    # Step 5: remove INVALID salaries, but keep rows with NO salary.
    #  - salary_min = 0 means no minimum was given, so the average is half the real salary
    #  - salary_min > salary_max is impossible
    #  - values below a believable annual salary are hourly or daily rates
    no_salary = df["salary_avg"].isna()
    min_allowed = df["currency"].map(MIN_ANNUAL_SALARY)
    valid_salary = ((df["salary_min"] > 0)
                    & (df["salary_min"] <= df["salary_max"])
                    & (df["salary_avg"] >= min_allowed))
    df = df[no_salary | valid_salary]
    log.append(("remove invalid salaries", len(df)))

    # Step 6: missing categories become "unknown" (a real label, not a guess).
    # Missing salaries stay NaN: we do NOT fill them with 0, because 0 would mean "unpaid".
    df = df.fillna({"contract_type": "unknown", "contract_time": "unknown",
                    "company": "unknown"})

    # Step 7: correct data types
    df["created_date"] = pd.to_datetime(df["created_date"])
    df["is_ai_related"] = df["is_ai_related"].astype(bool)

    if len(df) == 0:
        raise ValueError("Cleaning removed every row. Check the cleaning rules.")

    df = df.reset_index(drop=True)

    print("Rows after each cleaning step:")
    for step, rows in log:
        print("  ", step, ":", rows)
    print("Removed", log[0][1] - len(df), "rows in total;", len(df), "rows remain.")
    print("Rows without a salary (kept, skipped in salary analysis):",
          df["salary_avg"].isna().sum())
    return df, log


# ---------------------------------------------------------------------------
# 4. Derived attributes
# ---------------------------------------------------------------------------

def add_features(df, rates=RATES_TO_USD):
    """Add new columns computed from existing ones. Returns a new DataFrame."""
    df = df.copy()

    unknown = set(df["currency"].unique()) - set(rates)
    if len(unknown) > 0:
        raise ValueError("No exchange rate for currency: " + str(sorted(unknown)))

    # Salary on one scale (USD) so countries can be compared (NaN stays NaN)
    df["salary_usd"] = (df["salary_avg"] * df["currency"].map(rates)).round(2)

    # Width of the advertised salary range
    df["salary_range"] = df["salary_max"] - df["salary_min"]

    # Readable label for charts
    df["job_type"] = df["is_ai_related"].map({True: "AI", False: "Non-AI"})

    # Was the salary written by the employer or estimated by the website?
    df["salary_source"] = df["salary_is_predicted"].map({0: "Actual", 1: "Estimated"})
    df.loc[df["salary_avg"].isna(), "salary_source"] = "No salary"

    # Year the job was posted
    df["posted_year"] = df["created_date"].dt.year

    return df


# ---------------------------------------------------------------------------
# 5. Save
# ---------------------------------------------------------------------------

def save_data(df, path="outputs/cleaned_data.csv"):
    """Save the cleaned data without the row index and return the path."""
    df.to_csv(path, index=False)
    print("Saved", len(df), "rows to", path)
    return path


# ---------------------------------------------------------------------------
# 6. Figure 1: salary distribution (one panel per country)
# ---------------------------------------------------------------------------

def plot_salary_distribution(df, countries=["United Kingdom", "United States"],
                             path="outputs/figures/fig1_salary_distribution.png"):
    """Histogram of annual salary (USD), one panel per country.

    India is left out by default: only 17 jobs there have a salary.
    Saves the figure and returns its path.
    """
    data = df[df["country_name"].isin(countries)]
    data = data.dropna(subset=["salary_usd"])
    if len(data) == 0:
        raise ValueError("No salaries for countries: " + str(countries))

    fig, axes = plt.subplots(1, len(countries), figsize=(11, 4))

    for ax, country in zip(axes, countries):
        country_data = data[data["country_name"] == country]
        median = country_data["salary_usd"].median()
        sns.histplot(data=country_data, x="salary_usd", bins=30, ax=ax)
        ax.set(title=country + " (median: " + str(round(median)) + " USD)",
               xlabel="Annual salary (USD)",
               ylabel="Number of jobs")

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    print("Saved figure to", path)
    return path


# ---------------------------------------------------------------------------
# OOP classes (AnalysisTask, GroupComparison, CategorySummary)
# ---------------------------------------------------------------------------

class AnalysisTask:
    """Base class: every analysis task has a title and a run() method."""

    def __init__(self, title):
        self.title = title

    def run(self, data):
        # each child class must write its own run()
        raise NotImplementedError("Each analysis task must write its own run() method.")


class GroupComparison(AnalysisTask):
    def __init__(self):
        # Inherit the title attribute
        super().__init__("Group Comparison")

    def run(self, data):
        """Compare salaries of AI vs Non-AI jobs inside each country."""
        # 1. Check the input
        needed = {"country_name", "job_type", "salary_usd"}
        missing = needed - set(data.columns)
        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")
        if len(data) == 0:
            raise ValueError("No data to compare.")

        data = data.dropna(subset=["salary_usd"])  # keep only jobs that have a salary
        if len(data) == 0:
            raise ValueError("No jobs with a salary to compare.")

        # 2. Count, mean and median for each country, one column for each job type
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

        data = data.dropna(subset=["salary_usd"])  # keep only jobs that have a salary
        if len(data) == 0:
            raise ValueError("No jobs with a salary to summarize.")

        # 2. One row per (country, category): number of jobs, mean and median salary
        summary = data.groupby(["country_name", "category"])["salary_usd"].agg(
            ["count", "mean", "median"])
        summary = summary.reset_index()  # turn the keys back into normal columns

        # 3. Split the groups
        enough = summary[summary["count"] >= self.min_jobs]
        small = summary[summary["count"] < self.min_jobs]

        # 4. Say what was left out instead of hiding it
        if len(small) > 0:
            print(f"{len(small)} country-category groups have fewer than "
                  f"{self.min_jobs} jobs and were left out of the summary.")
        if len(enough) == 0:
            print(f"No group has at least {self.min_jobs} jobs.")

        # 5. Sort so the highest average salary is first
        enough = enough.sort_values("mean", ascending=False)
        return {"summary": enough, "excluded": small}


# ---------------------------------------------------------------------------
# Figures 2 and 4
# ---------------------------------------------------------------------------
def plot_category_salary(summary, countries=("United Kingdom", "United States"),
                         top_n=8, path="outputs/figures/category_salary.png"):
    """Figure 2: average salary by job category, one colour per country."""
    # keep only the countries we compare
    summary = summary[summary["country_name"].isin(countries)]

    # keep the categories with the most jobs so the chart stays readable
    totals = summary.groupby("category")["count"].sum()
    top_categories = totals.sort_values(ascending=False).head(top_n).index
    shown = summary[summary["category"].isin(top_categories)]

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=shown, x="mean", y="category", hue="country_name", ax=ax)
    ax.set(title="Average salary by job category and country",
           xlabel="Average annual salary (USD)",
           ylabel="Job category")
    ax.legend(title="Country")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()


# ---------------------------------------------------------------------------
# Figure 3: share of AI jobs
# ---------------------------------------------------------------------------

def plot_ai_share_heatmap(df, path="outputs/figures/fig3_ai_share_heatmap.png"):
    """Figure 3: share of AI-related postings by category (rows) and country (columns)."""
    share = df.pivot_table(values="is_ai_related", index="category",
                           columns="country_name", aggfunc="mean") * 100
    fig, ax = plt.subplots(figsize=(7, 8))
    sns.heatmap(share, annot=True, fmt=".0f", cmap="YlGnBu", ax=ax,
                cbar_kws={"label": "Share of AI-related postings (%)"})
    ax.set_title("Share of AI-related job postings by category and country")
    ax.set_xlabel("Country")
    ax.set_ylabel("Job category")
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    return share

def plot_ai_vs_nonai(medians, path="outputs/figures/ai_vs_nonai.png"):
    """Figure 4: median salary of AI and Non-AI jobs in each country.

    medians is the "median" table returned by GroupComparison
    (one row per country, one column per job type).
    """
    # a country without one of the two job types cannot be compared
    medians = medians.dropna()

    fig, ax = plt.subplots(figsize=(7, 5))
    medians.plot.bar(rot=0, ax=ax)
    ax.set(title="Median salary: AI vs Non-AI jobs",
           xlabel="Country",
           ylabel="Median annual salary (USD)")
    ax.legend(title="Job type")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()


# ---------------------------------------------------------------------------
# NumPy calculations
# ---------------------------------------------------------------------------
def build_salary_array(df):
    """2D array X with shape (n_jobs, 2).
    Axis 0 = one job posting, axis 1 = [salary_min, salary_max]."""
    needed = {"salary_min", "salary_max"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if len(df) == 0:
        raise ValueError("No data to convert to an array.")

    X = df[["salary_min", "salary_max"]].to_numpy(dtype=float)
    if np.isnan(X).any():
        raise ValueError("NaN values found in salary columns; check cleaning.")
    return X


def salary_range_calculations(X):
    """Two vectorized calculations.
    Returns (salary_range, relative_range_percent)"""
    salary_range = X[:, 1] - X[:, 0]                     # max - min
    midpoint = (X[:, 0] + X[:, 1]) / 2
    # zero midpoint would divide by zero -> NaN instead of crashing
    relative = np.divide(salary_range, midpoint,
                         out=np.full_like(salary_range, np.nan),
                         where=midpoint > 0) * 100
    return salary_range, relative


def category_gap_matrix(df, country, value_col="salary_usd", min_jobs=5):
    """Matrix operation for ONE country.
    M has shape (n_categories, 2): columns = [AI, Non-AI] average salary.
    w = [1, -1].  M @ w gives AI minus Non-AI for each category, shape (n_categories,).
    """
    sub = df[df["country_name"] == country]
    if len(sub) == 0:
        raise ValueError(f"No rows for country: {country}")

    table = sub.pivot_table(values=value_col, index="category",
                            columns="job_type", aggfunc="mean")
    for group in ["AI", "Non-AI"]:
        if group not in table.columns:
            raise ValueError(f"{country} has no {group} jobs, cannot compare.")

    table = table[["AI", "Non-AI"]]
    counts = pd.crosstab(sub["category"], sub["job_type"],
                         values=sub[value_col], aggfunc="count").fillna(0)
    enough = counts.index[(counts[["AI", "Non-AI"]] >= min_jobs).all(axis=1)]
    complete = table[table.index.isin(enough)]
    dropped = len(table) - len(complete)
    if dropped:
        print(f"{country}: {dropped} categories skipped ((fewer than {min_jobs} AI or Non-AI jobs with a salary).).")

    M = complete.to_numpy()                        # shape (n_categories, 2)
    w = np.array([1, -1])                          # shape (2,)
    gap = M @ w                                    # shape (n_categories,)

    out = complete.copy()
    out["gap_AI_minus_NonAI"] = gap
    return M, w, out.sort_values("gap_AI_minus_NonAI", ascending=False)



def gaps_for_all_countries(df):
    """Run the matrix operation for every country."""
    results = {}

    for country in sorted(df["country_name"].unique()):
        try:
            results[country] = category_gap_matrix(df, country)[2]
        except ValueError as e:
            print(f"Skipping {country}: {e}")

    return results
