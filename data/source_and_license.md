# Data source and license

## Source
| Item | Details |
|---|---|
| Dataset title | AI Job Market 2026: Automation vs Traditional Role |
| Publisher | Maria Aqdas (Kaggle user `mariaaqdas`) |
| Original source | Job postings collected through the Adzuna Jobs API in August 2026 |
| Platform | Kaggle |
| URL | https://www.kaggle.com/datasets/mariaaqdas/ai-job-market-2026-automation-vs-traditional-role |
| File used | `ai_job_market_dataset.csv` (saved in this project as `data/raw.csv`) |
| File version | File dated 18 August 2026 inside the downloaded archive |
| Access / download date | 15 November 2026 |
| License | CC BY-NC-SA 4.0 (Attribution, NonCommercial, ShareAlike) |

## What the data contains
- **One row = one job posting.**
- 1,696 rows and 19 columns in the downloaded file.
  (The Kaggle description mentions 2,222 postings; the file we downloaded has 1,696.)
- Countries: United States (750), United Kingdom (746), India (200).
- Salaries are in the local currency of each country: USD, GBP and INR.
- `is_ai_related` marks whether a posting is related to AI. According to the publisher, this label comes from
  keyword matching in the job title and description (e.g. artificial intelligence, automation, machine learning,
  ChatGPT, LLM, robotics, generative AI), so some postings may be labeled incorrectly.
- `salary_is_predicted = 1` means the salary was estimated rather than written by the employer
  (about 68% of rows).

## Main attributes used
| Column | Type | Meaning | Unit |
|---|---|---|---|
| `title` | text | Job title | – |
| `category` | categorical | Job category (e.g. IT Jobs, Admin Jobs) | – |
| `country_name` | categorical | Country of the posting | – |
| `currency` | categorical | Currency of the salary | – |
| `salary_min`, `salary_max` | numerical | Advertised salary range | yearly, local currency |
| `salary_avg` | numerical | Average of min and max salary | yearly, local currency |
| `salary_is_predicted` | 0 / 1 | 1 = estimated salary | – |
| `is_ai_related` | True / False | AI-related job | – |
| `created_date` | date | Date the job was posted | – |

## Reuse and redistribution
The license **CC BY-NC-SA 4.0** allows sharing and adapting the data if we:
- **give credit** to the publisher and link to the source (done above),
- use it for **non-commercial** purposes only (this is a university course project),
- share any adapted version (our `outputs/cleaned_data.csv`) under the **same license**.

Because redistribution is permitted under these conditions, the raw file is included as `data/raw.csv`.
Running `analysis.ipynb` recreates `outputs/cleaned_data.csv` from it.

## Personal data
The data contains company names and job details only. It has no names or contact details of people.
