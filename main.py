import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os

# SECTION 1 — DATA COLLECTION & LOADING
print("SECTION 1 — DATA COLLECTION & LOADING")
warnings.filterwarnings('ignore')

# Set matplotlib style
try:
    plt.style.use('seaborn-v0_8-darkgrid')
except:
    plt.style.use('ggplot')

# Load dataset
file_path = 'data/netflix_titles.csv'
df = pd.read_csv(file_path)

# Print labeled output
print("-" * 30)
print("First 5 rows:")
print(df.head())
print(f"\nDataset contains {df.shape[0]} rows and {df.shape[1]} columns")
print("\nAll column names:")
print(df.columns.tolist())
print("-" * 30)

# SECTION 2 — DATA UNDERSTANDING
print("\nSECTION 2 — DATA UNDERSTANDING")
print("-" * 30)
print("Column Data Types:")
print(df.dtypes)

categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()

print(f"\nCategorical columns: {categorical_cols}")
print(f"Numerical columns: {numerical_cols}")

print("\n--- df.info() ---")
df.info()

print("\n--- df.describe(include='all') ---")
print(df.describe(include='all'))

print("\nUnique value counts:")
print(f"Type: {df['type'].nunique()}")
print(f"Rating: {df['rating'].nunique()}")
print("\nTop 15 Countries:")
print(df['country'].value_counts().head(15))
print("\nTop 15 Listed In (Genres):")
print(df['listed_in'].value_counts().head(15))
print("-" * 30)

# SECTION 3 — DATA CLEANING
print("\nSECTION 3 — DATA CLEANING")
print("-" * 30)

# Missing value report before cleaning
def missing_report(data):
    missing_count = data.isnull().sum()
    missing_pct = (missing_count / len(data)) * 100
    report = pd.DataFrame({'Missing Count': missing_count, 'Percentage (%)': missing_pct})
    print(report)

print("Missing values before cleaning:")
missing_report(df)

# Handle missing values
df['director'] = df['director'].fillna("Unknown Director")
print("\n- Filled director with 'Unknown Director'")

df['cast'] = df['cast'].fillna("Unknown Cast")
print("- Filled cast with 'Unknown Cast'")

df['country'] = df['country'].fillna("Unknown Country")
print("- Filled country with 'Unknown Country'")

rows_before_date = len(df)
df = df.dropna(subset=['date_added'])
rows_dropped_date = rows_before_date - len(df)
print(f"- Dropped {rows_dropped_date} rows where date_added was null")

df['rating'] = df['rating'].fillna("Not Rated")
print("- Filled rating with 'Not Rated'")

rows_before_duration = len(df)
df = df.dropna(subset=['duration'])
rows_dropped_duration = rows_before_duration - len(df)
print(f"- Dropped {rows_dropped_duration} rows where duration was null")

# Convert date_added to datetime
df['date_added'] = pd.to_datetime(df['date_added'].str.strip(), errors='coerce')
df['year_added'] = df['date_added'].dt.year.astype('Int64')
df['month_added'] = df['date_added'].dt.month.astype('Int64')

# Remove duplicate rows
duplicate_count = df.duplicated().sum()
df = df.drop_duplicates()
if duplicate_count > 0:
    print(f"- {duplicate_count} duplicate rows removed")
else:
    print("- No duplicates found")

print("\nMissing values after cleaning:")
missing_report(df)

print(f"\nFinal cleaned dataset shape: {df.shape}")
print("-" * 30)

# Create screenshots directory if not exists
if not os.path.exists('screenshots'):
    os.makedirs('screenshots')

# SECTION 4 — FIVE CHARTS (+ Heatmap)

# Chart 1 — Movies vs TV Shows
print("\nGenerating Chart 1: Movies vs TV Shows...")
plt.figure(figsize=(14, 6), dpi=150)

content_counts = df['type'].value_counts()
colors = ['#E50914', '#221F1F']

# Left: Pie chart
plt.subplot(1, 2, 1)
plt.pie(content_counts, labels=content_counts.index, autopct='%1.1f%%', 
        colors=colors, explode=[0.1, 0], startangle=140, textprops={'color':"black"})
plt.title("Netflix Content Distribution: Movies vs TV Shows", fontweight='bold')

# Right: Bar chart
plt.subplot(1, 2, 2)
ax = sns.barplot(x=content_counts.index, y=content_counts.values, palette=colors)
plt.title("Exact Counts of Content Types", fontweight='bold')
plt.ylabel("Number of Titles")
for p in ax.patches:
    ax.annotate(f'{int(p.get_height())}', (p.get_x() + p.get_width() / 2., p.get_height()),
                ha = 'center', va = 'center', xytext = (0, 9), textcoords = 'offset points')

plt.tight_layout()
plt.savefig('screenshots/chart1_content_distribution.png', bbox_inches='tight', dpi=150)
plt.close()

movie_pct = (content_counts['Movie'] / len(df)) * 100
tv_pct = (content_counts['TV Show'] / len(df)) * 100
dom_type = "Movies" if movie_pct > tv_pct else "TV Shows"
diff = abs(content_counts['Movie'] - content_counts['TV Show'])

print(f"📌 INSIGHT 1.1: {movie_pct:.1f}% of Netflix content is Movies vs {tv_pct:.1f}% TV Shows")
print(f"📌 INSIGHT 1.2: {dom_type} dominate the platform by {diff} titles")
print(f"📌 INSIGHT 1.3: This suggests Netflix's primary focus is {dom_type} in terms of volume")

# Chart 2 — Content Added Over Years
print("\nGenerating Chart 2: Content Growth Over Years...")

growth_df = df[df['year_added'] >= 2008].copy()
# Exclude incomplete current year (if any) - assuming current year might be incomplete if it's the max year
max_year = growth_df['year_added'].max()
growth_df = growth_df[growth_df['year_added'] < max_year]

growth_data = growth_df.groupby(['year_added', 'type']).size().unstack(fill_value=0)
total_growth = growth_df.groupby('year_added').size()

plt.figure(figsize=(12, 10), dpi=150)

# Top: Grouped bar chart
plt.subplot(2, 1, 1)
growth_data.plot(kind='bar', ax=plt.gca(), color=['#E50914', '#221F1F'], width=0.8)
plt.title("Netflix Content Added per Year (Movies vs TV Shows)", fontweight='bold')
plt.xlabel("Year")
plt.ylabel("Number of Titles")
plt.legend(title='Type')

# Bottom: Line chart
plt.subplot(2, 1, 2)
plt.plot(total_growth.index, total_growth.values, marker='o', color='#E50914', linewidth=2, markersize=8)
plt.title("Total Netflix Content Growth Over the Years", fontweight='bold')
plt.xlabel("Year")
plt.ylabel("Total Titles Added")

# Annotate peak
peak_year = total_growth.idxmax()
peak_val = total_growth.max()
plt.annotate(f'Peak: {peak_year} ({peak_val} titles)', 
             xy=(peak_year, peak_val), xytext=(peak_year-2, peak_val+200),
             arrowprops=dict(facecolor='black', shrink=0.05),
             fontsize=10, fontweight='bold')

for x, y in zip(total_growth.index, total_growth.values):
    plt.text(x, y + 50, str(y), ha='center', va='bottom', fontsize=8)

plt.tight_layout()
plt.savefig('screenshots/chart2_content_growth.png', bbox_inches='tight', dpi=150)
plt.close()

earliest_year = total_growth.index.min()
earliest_val = total_growth.values[0]
growth_fold = peak_val / earliest_val if earliest_val > 0 else 0
growth_trend = "slowed down" if total_growth.tail(3).mean() < peak_val else "remained strong"

print(f"📌 INSIGHT 2.1: Netflix added maximum content in {peak_year} with {peak_val} titles")
print(f"📌 INSIGHT 2.2: Content addition grew {growth_fold:.1f}x from {earliest_year} to {peak_year}")
print(f"📌 INSIGHT 2.3: Growth trend has {growth_trend} in recent years based on the data")

# Chart 3 — Top 10 Countries
print("\nGenerating Chart 3: Top 10 Countries...")

countries = df[df['country'] != "Unknown Country"]['country'].str.split(', ')
exploded_countries = countries.explode().str.strip()
country_counts = exploded_countries.value_counts().head(10)

plt.figure(figsize=(12, 8), dpi=150)
sns.barplot(x=country_counts.values, y=country_counts.index, palette="Reds_r")

# Vertical mean line
mean_val = country_counts.mean()
plt.axvline(mean_val, color='black', linestyle='--', label=f'Mean: {mean_val:.1f}')

# Labels
for i, v in enumerate(country_counts.values):
    plt.text(v + 5, i, str(v), color='black', va='center', fontweight='bold')

plt.title("Top 10 Countries by Netflix Content Production", fontweight='bold')
plt.xlabel("Number of Titles")
plt.ylabel("Country")
plt.legend()

plt.savefig('screenshots/chart3_top_countries.png', bbox_inches='tight', dpi=150)
plt.close()

top_country = country_counts.index[0]
top_val = country_counts.values[0]
top_pct = (top_val / exploded_countries.count()) * 100
top3_pct = (country_counts.head(3).sum() / exploded_countries.count()) * 100

print(f"📌 INSIGHT 3.1: {top_country} dominates Netflix content with {top_val} titles, representing {top_pct:.1f}% of total individual country tags")
print(f"📌 INSIGHT 3.2: The top 3 countries combined account for {top3_pct:.1f}% of all country tags")
print(f"📌 INSIGHT 3.3: The dominance of the US followed by India and the UK highlights a strong English-language market presence")

# Chart 4 — Ratings Distribution
print("\nGenerating Chart 4: Ratings Distribution...")

ratings = df[df['rating'] != "Not Rated"]['rating'].value_counts()
top6_ratings = ratings.head(6)
others_val = ratings.iloc[6:].sum()
pie_data = pd.concat([top6_ratings, pd.Series({'Others': others_val})])

plt.figure(figsize=(14, 6), dpi=150)

# Left: Bar chart
plt.subplot(1, 2, 1)
sns.barplot(x=ratings.index, y=ratings.values, palette="rocket")
plt.xticks(rotation=45)
plt.title("Netflix Content Ratings Distribution", fontweight='bold')
plt.ylabel("Count")

# Right: Pie chart
plt.subplot(1, 2, 2)
plt.pie(pie_data, labels=pie_data.index, autopct='%1.1f%%', colors=sns.color_palette("rocket_r", 7), startangle=140)
plt.title("Top Ratings Split", fontweight='bold')

plt.tight_layout()
plt.savefig('screenshots/chart4_ratings_distribution.png', bbox_inches='tight', dpi=150)
plt.close()

top_rating = ratings.index[0]
top_rating_count = ratings.values[0]
top_rating_pct = (top_rating_count / len(df)) * 100
mature_content = df[df['rating'].isin(['TV-MA', 'R'])]
mature_pct = (len(mature_content) / len(df)) * 100

print(f"📌 INSIGHT 4.1: {top_rating} is the most common rating with {top_rating_count} titles ({top_rating_pct:.1f}% of all content)")
print(f"📌 INSIGHT 4.2: Mature-rated content (TV-MA + R) accounts for {mature_pct:.1f}% of all content, indicating a heavy adult focus")
print(f"📌 INSIGHT 4.3: The high prevalence of TV-MA and TV-14 suggests the platform targets young adults and mature audiences")

# Chart 5 — Top 10 Genres
print("\nGenerating Chart 5: Top 10 Genres...")

genres = df['listed_in'].str.split(', ').explode().str.strip()
genre_counts = genres.value_counts().head(10)

plt.figure(figsize=(12, 8), dpi=150)
sns.barplot(x=genre_counts.values, y=genre_counts.index, palette="viridis")

unique_genre_total = genres.count()
for i, v in enumerate(genre_counts.values):
    pct = (v / unique_genre_total) * 100
    plt.text(v + 5, i, f'{v} ({pct:.1f}%)', color='black', va='center', fontweight='bold')

plt.title("Top 10 Most Popular Genres on Netflix", fontweight='bold')
plt.xlabel("Number of Titles")
plt.ylabel("Genre")

plt.savefig('screenshots/chart5_top_genres.png', bbox_inches='tight', dpi=150)
plt.close()

top_genre = genre_counts.index[0]
top_genre_count = genre_counts.values[0]
print(f"📌 INSIGHT 5.1: {top_genre} is the most popular genre with {top_genre_count} tags")
print(f"📌 INSIGHT 5.2: International Movies and Dramas dominate the list, suggesting high demand for global and storytelling-driven content")
print(f"📌 INSIGHT 5.3: Documentaries also appear in the top list, highlighting their importance in Netflix's content strategy")

# Chart 6 — Monthly Content Addition Heatmap
print("\nGenerating Chart 6: Monthly Content Addition Heatmap...")

# Prepare pivot table
heatmap_df = df[df['date_added'].notnull()].copy()
heatmap_df['month_name'] = heatmap_df['date_added'].dt.strftime('%b')
month_order = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
heatmap_df['month_name'] = pd.Categorical(heatmap_df['month_name'], categories=month_order, ordered=True)

pivot_table = heatmap_df.pivot_table(index='year_added', columns='month_name', values='show_id', aggfunc='count', fill_value=0)
# Filter years to show only from 2014 to avoid very sparse rows
pivot_table = pivot_table[pivot_table.index >= 2014]

plt.figure(figsize=(14, 10), dpi=150)
sns.heatmap(pivot_table, annot=True, fmt="d", cmap="YlOrRd", linewidths=.5)
plt.title("Netflix Content Addition Heatmap by Month and Year", fontweight='bold', fontsize=16)
plt.xlabel("Month")
plt.ylabel("Year Added")

plt.savefig('screenshots/chart6_monthly_heatmap.png', bbox_inches='tight', dpi=150)
plt.close()

month_sums = pivot_table.sum()
top_month = month_sums.idxmax()
top_spike_year = pivot_table.max(axis=1).idxmax()
top_spike_month = pivot_table.loc[top_spike_year].idxmax()
top_spike_val = pivot_table.loc[top_spike_year, top_spike_month]

print(f"📌 INSIGHT 6.1: {top_month} historically sees the most content additions across all years")
print(f"📌 INSIGHT 6.2: {top_spike_month} {top_spike_year} had the single highest addition spike with {top_spike_val} items")
print(f"📌 INSIGHT 6.3: A trend of significantly higher additions is visible starting from mid-2016 onwards")

# SECTION 5 — FINAL SUMMARY
print("\n")
print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
print("         NETFLIX DATASET — ANALYSIS SUMMARY")
print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
print(f"Total Titles Analyzed  : {len(df)}")
print(f"Movies                 : {content_counts['Movie']} ({movie_pct:.1f}%)")
print(f"TV Shows               : {content_counts['TV Show']} ({tv_pct:.1f}%)")
print(f"Date Range             : {int(df['year_added'].min())} to {int(df['year_added'].max())}")
print(f"Top Country            : {country_counts.index[0]}")
print(f"Top Genre              : {genre_counts.index[0]}")
print(f"Most Common Rating     : {ratings.index[0]}")
print(f"Peak Year of Addition  : {peak_year}")
print("All charts saved to    : /screenshots")
print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
