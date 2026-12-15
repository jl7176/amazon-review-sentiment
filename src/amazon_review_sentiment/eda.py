import matplotlib.pyplot as plt
from pathlib import Path
import amazon_review_sentiment.connect as conn

REPORT_DIR = Path("reports")
FIGURE_DIR = REPORT_DIR / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

### Different summaries

def save_table(name, sql):
    df = conn.query(sql)
    df.to_csv(
        REPORT_DIR / f"{name}.csv",
        index=False
    )
    print(f"\n{name}\n", df.head(20))
    return df

summary = save_table(
    "dataset_summary",
    f"""
    SELECT
        COUNT(*) AS n_reviews,
        APPROX_DISTINCT(review_id)
            AS n_unique_reviews,
        APPROX_DISTINCT(customer_id)
            AS n_customers,
        APPROX_DISTINCT(product_id)
            AS n_products,
        APPROX_DISTINCT(product_parent)
            AS n_product_families,
        COUNT(DISTINCT product_category)
            AS n_categories,
        MIN(review_date) AS first_date,
        MAX(review_date) AS last_date
    FROM {conn.TABLE}
    """
)

cardinality = save_table(
    "cardinality_comparison",
    f"""
    SELECT
        product_category,
        COUNT(DISTINCT customer_id) AS exact_count,
        APPROX_DISTINCT(customer_id)
            AS approximate_count
    FROM {conn.TABLE}
    GROUP BY product_category
    """
)

cardinality["relative_error"] = (
    cardinality["approximate_count"]
    - cardinality["exact_count"]
) / cardinality["exact_count"]


### data_quality

ratings = save_table(
    "rating_distribution",
    f"""
    SELECT
        star_rating,
        COUNT(*) AS n
    FROM {conn.TABLE}
    WHERE star_rating BETWEEN 1 AND 5
    GROUP BY star_rating
    ORDER BY star_rating
    """
)

ratings["proportion"] = (
    ratings["n"] / ratings["n"].sum()
)

plt.bar(
    ratings["star_rating"],
    ratings["proportion"]
)

plt.xlabel("Star rating")
plt.ylabel("Proportion")
plt.title("Distribution of Amazon review ratings")
plt.xticks(range(1, 6))
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "rating_distribution.png",
    dpi=150
)

plt.close()

category_ratings = save_table(
    "category_ratings",
    f"""
    SELECT
        product_category,
        COUNT(*) AS n_reviews,
        AVG(star_rating) AS mean_rating,
        STDDEV(star_rating) AS sd_rating,
        AVG(
            CASE WHEN star_rating <= 2
            THEN 1.0 ELSE 0.0 END
        ) AS negative_rate,
        AVG(
            CASE WHEN star_rating = 3
            THEN 1.0 ELSE 0.0 END
        ) AS neutral_rate
    FROM {conn.TABLE}
    WHERE star_rating BETWEEN 1 AND 5
    GROUP BY product_category
    ORDER BY n_reviews DESC
    """
)

lengths = save_table(
    "review_lengths",
    f"""
    SELECT
        star_rating,
        AVG(LENGTH(review_body)) AS mean_length,
        APPROX_PERCENTILE(
            LENGTH(review_body), 0.25
        ) AS q25,
        APPROX_PERCENTILE(
            LENGTH(review_body), 0.50
        ) AS median_length,
        APPROX_PERCENTILE(
            LENGTH(review_body), 0.75
        ) AS q75,
        APPROX_PERCENTILE(
            LENGTH(review_body), 0.95
        ) AS q95
    FROM {conn.TABLE}
    WHERE review_body IS NOT NULL
    GROUP BY star_rating
    ORDER BY star_rating
    """
)

monthly = save_table(
    "monthly_trends",
    f"""
    SELECT
        DATE_TRUNC('month', review_date) AS month,
        COUNT(*) AS n_reviews,
        AVG(star_rating) AS mean_rating,
        AVG(
            CASE WHEN star_rating <= 2
            THEN 1.0 ELSE 0.0 END
        ) AS negative_rate
    FROM {conn.TABLE}
    WHERE review_date IS NOT NULL
      AND star_rating BETWEEN 1 AND 5
    GROUP BY 1
    ORDER BY 1
    """
)

plt.plot(
    monthly["month"],
    monthly["mean_rating"]
)

plt.xlabel("Month")
plt.ylabel("Average rating")
plt.title("Temporal changes in average rating")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "monthly_ratings.png",
    dpi=150
)

plt.close()

### Additional EDA

# Save calculated statistics
cardinality.to_csv(
    REPORT_DIR / "cardinality_comparison.csv",
    index=False
)

ratings.to_csv(
    REPORT_DIR / "rating_distribution.csv",
    index=False
)

# Duplicate reviews
duplicates = save_table(
    "duplicate_reviews",
    f"""
    SELECT
        COUNT(*) AS duplicated_review_ids,
        COALESCE(SUM(n - 1), 0) AS duplicate_rows
    FROM (
        SELECT review_id, COUNT(*) AS n
        FROM {conn.TABLE}
        WHERE review_id IS NOT NULL
          AND TRIM(review_id) <> ''
        GROUP BY review_id
        HAVING COUNT(*) > 1
    ) AS duplicated
    """
)

# Missing data
missing = save_table(
    "missing_data",
    f"""
    SELECT
        COUNT(*) AS total_reviews,
        COUNT_IF(
            review_id IS NULL OR TRIM(review_id) = ''
        ) AS missing_review_id,
        COUNT_IF(
            customer_id IS NULL OR TRIM(customer_id) = ''
        ) AS missing_customer_id,
        COUNT_IF(
            product_id IS NULL OR TRIM(product_id) = ''
        ) AS missing_product_id,
        COUNT_IF(
            review_headline IS NULL
            OR TRIM(review_headline) = ''
        ) AS missing_headline,
        COUNT_IF(
            review_body IS NULL OR TRIM(review_body) = ''
        ) AS missing_body,
        COUNT_IF(
            star_rating IS NULL
            OR star_rating NOT BETWEEN 1 AND 5
        ) AS invalid_rating,
        COUNT_IF(review_date IS NULL) AS missing_date
    FROM {conn.TABLE}
    """
)

# Three-class sentiment distribution
sentiment = ratings.assign(
    sentiment=ratings["star_rating"].map({
        1: "Negative",
        2: "Negative",
        3: "Neutral",
        4: "Positive",
        5: "Positive"
    })
).groupby("sentiment")["n"].sum().reindex(
    ["Negative", "Neutral", "Positive"]
).reset_index()

sentiment["proportion"] = (
    sentiment["n"] / sentiment["n"].sum()
)

sentiment.to_csv(
    REPORT_DIR / "sentiment_distribution.csv",
    index=False
)

print("\nSentiment distribution\n", sentiment)

plt.bar(
    sentiment["sentiment"],
    sentiment["proportion"],
    color=["indianred", "orange", "seagreen"]
)

plt.xlabel("Sentiment")
plt.ylabel("Proportion")
plt.title("Distribution of Amazon Review Sentiments")
plt.ylim(0, 1)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "sentiment_distribution.png",
    dpi=150
)

plt.close()

