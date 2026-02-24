# Netflix Data Visualization & Insights

## Overview
An end-to-end exploratory data analysis project on Netflix's Movies and TV Shows dataset,
uncovering content distribution patterns, growth trends, country-wise production, ratings
classification, and genre popularity through 6 publication-quality visualizations and
data-driven insights — built with Python, Pandas, Matplotlib, and Seaborn.

## Technologies Used
- Python 3.x
- Pandas
- NumPy
- Matplotlib
- Seaborn

## Features
- Complete data cleaning: null handling, datetime conversion, duplicate removal
- Chart 1: Movies vs TV Shows — pie and bar combo with Netflix brand colors
- Chart 2: Content growth over years — grouped bar + line chart with peak annotation
- Chart 3: Top 10 countries — horizontal bar chart with mean reference line
- Chart 4: Ratings distribution — bar and pie combo with audience insight
- Chart 5: Top 10 genres — horizontal bar chart with percentage labels
- Chart 6 (Bonus): Monthly content addition heatmap by year and month
- Data-driven insights printed after every chart (3 observations each)
- Full analysis summary block at the end

## How to Run
1. Clone the repo
2. Install requirements: `pip install -r requirements.txt`
3. Run script: `python main.py`
4. OR open notebook: `jupyter notebook netflix_analysis.ipynb`

## Results
[6 chart screenshots available in /screenshots folder]
[Full insight observations printed to console / visible in notebook]

## Future Improvements
- Build an interactive dashboard using Plotly Dash or Streamlit
- Add NLP-based analysis on movie descriptions
- Add time-series forecasting for future content addition trends
- Integrate with TMDB API for ratings and audience scores
