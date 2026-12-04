# From Data to Insight: AI Job Market Analysis

**CSC 216 | Programming with Python | Course Project**

## Purpose
We analyze real job postings from the United Kingdom and the United States to compare
salaries for AI-related and non-AI-related jobs.

**Main question:**
How do salaries for AI-related jobs compare with non-AI-related jobs in the United Kingdom
and the United States?

**Supporting questions:**
1. Which job categories offer the highest average salaries in each country?
2. What share of job postings are AI-related in each country?

**Intended audience (decision-maker):**
Students and career advisors choosing a career path. The findings can help them decide
which skills and job categories to focus on.

## Dataset
- **Title:** AI Job Market 2026: Automation vs Traditional Role
- **Publisher:** Maria Aqdas (Kaggle)
- **Source:** https://www.kaggle.com/datasets/mariaaqdas/ai-job-market-2026-automation-vs-traditional-role
- **License:** CC BY-NC-SA 4.0
- **Downloaded:** 15 November 2026
- **One row = one job posting.** 1,696 rows and 19 columns in the downloaded file.

Full details, column descriptions and reuse terms are in `data/source_and_license.md`.

## Project structure
```
team_project/
    README.md                  this file
    analysis.ipynb             main notebook: runs and explains the analysis
    analysis_tasks.py          reusable functions and classes
    requirements.txt           Python packages needed
    data/
        source_and_license.md  data source, license and column descriptions
        raw.csv                original dataset
    outputs/
        cleaned_data.csv       cleaned dataset (created by the notebook)
        summary_results.csv    summary tables
        figures/               saved figures
    report.pdf
    contribution_and_ai_log.md
```

## How to run
1. Install Python 3.10 or newer.
2. Install the packages:
   ```
   pip install -r requirements.txt
   ```
3. Open `analysis.ipynb` in Jupyter or VS Code.
4. Run all cells from top to bottom (**Restart** then **Run All**).

The notebook reads `data/raw.csv`, cleans it, saves `outputs/cleaned_data.csv`
and saves the figures in `outputs/figures/`.

## Main processing steps
1. **Load** the raw data and check that the file and required columns exist.
2. **Inspect** shape, data types, missing values, duplicates and unusual salaries.
3. **Clean** the data (1,696 rows to 1,659 rows):
   - remove re-posted ads (19 rows),
   - remove invalid salaries such as hourly rates or `salary_min = 0` (18 rows),
   - keep the 170 rows with no salary (mostly India): they count as job postings,
     and pandas skips them automatically in salary means and medians,
   - fill missing contract information with `"unknown"`.
4. **Add derived attributes:** `salary_usd` (salary in US dollars), `job_type` (AI / Non-AI),
   `salary_range`, `salary_source` and `posted_year`.
5. **Analyze** with object-oriented analysis tasks (`GroupComparison`, `CategorySummary`).
6. **Compute** numerical results with NumPy.
7. **Visualize** the results with Matplotlib and Seaborn.

## Important assumptions and limitations
- Salaries are converted to USD with fixed approximate exchange rates
  (1 GBP = 1.27 USD, 1 INR = 0.012 USD). These are assumptions, not official daily rates.
- India is excluded from salary comparisons because only 16 of its 186 jobs have a salary.
- About 68% of salaries are estimated by the job website, not written by the employer.
- The AI / Non-AI label comes from keyword matching, so some jobs may be labeled incorrectly.
- Job postings show advertised salaries; they do not show what people are actually paid.

## Team
| Member | Responsibility |
|---|---|
| [Hadeel mohammed] | Data loading, cleaning, derived attributes, Figure 1, documentation |
| [Sham Ahmed Karkar] | Object-oriented design and analysis, Figures 2 and 4 |
| [cerine Hanane Cheddad] | NumPy calculations, Figure 3, findings and recommendations |
