# Unemployment Analysis with Python

## Project Overview
This project analyzes unemployment trends in India using Python. It focuses on state-wise unemployment rates, monthly trends, and the impact observed during the COVID-19 period.

## Objectives
- Analyze unemployment rates across different Indian states.
- Study monthly unemployment trends from 2019 to 2020.
- Compare unemployment rates before and during the COVID-19 period.
- Visualize important patterns using graphs.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn

## Dataset
The project uses the Unemployment in India dataset.

Original dataset shape: 768 rows and 7 columns.

After removing completely empty rows: 740 rows and 7 columns.

## Key Findings
- Overall average unemployment rate: 11.79%.
- Highest state-wise average: Tripura (28.35%).
- Pre-COVID average unemployment rate: 9.51%.
- COVID-period average unemployment rate: 17.77%.
- Highest monthly average unemployment rate: May 2020 (24.88%).

## Project Structure

```text
CodeAlpha_Unemployment_Analysis/
│
├── plots/
│   ├── state_unemployment.png
│   ├── covid_comparison.png
│   └── monthly_unemployment_trend.png
│
├── results/
│   ├── state_unemployment.csv
│   ├── monthly_unemployment.csv
│   └── covid_comparison.csv
│
├── Unemployment in India.csv
├── unemployment_analysis.py
└── README.md
```

## How to Run

1. Clone or download this repository.
2. Install the required libraries:

```bash
pip install -r requirements.txt
```

3. Run the Python file:

```bash
python unemployment_analysis.py
```

## Conclusion
The analysis shows a noticeable increase in unemployment rates during the COVID-19 period. Monthly trends indicate that May 2020 recorded the highest average unemployment rate in the dataset.