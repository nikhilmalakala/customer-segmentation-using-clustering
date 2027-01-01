# Customer Segmentation Analytics Using Clustering

A Streamlit web application that segments customers with K-Means clustering. It works on arbitrary business datasets — upload a CSV or Excel file (or pick a bundled sample), and the app inspects data quality, helps you choose features, suggests a cluster count with the elbow method, and visualizes and exports the resulting segments. No column names are hardcoded, so the same app adapts to retail, showroom, e-commerce, and similar customer data.

## Features

- **Flexible dataset input** — upload `.csv`, `.xlsx`, or `.xls`, or explore one of the three bundled sample datasets (retail mall, bike showroom, e-commerce) plus an Excel version of the retail data.
- **Dataset inspection** — KPI cards for total records, attributes, numerical/categorical column counts, missing values, and duplicate rows, plus a preview and a per-column quality table (data type, non-null count, missing %, unique values, detected role).
- **Identifier detection** — columns that look like IDs (name patterns such as `CustomerID`/`Order_ID`, sequential integer indices, or near-unique strings) are flagged and excluded from the default clustering features so they don't distort the segments.
- **Feature selection** — numerical features are chosen from the actual columns in your file; low-cardinality categorical columns (≤ 15 unique values) can optionally be one-hot encoded into the feature matrix.
- **Preprocessing pipeline** — duplicate rows are dropped, missing numerical values are filled with the column median, and features are standardized with `StandardScaler` before clustering.
- **Elbow method** — inertia is computed for k = 2…10 (capped by dataset size) and an elbow is suggested using the geometric point-to-line distance; you can override k with a slider.
- **K-Means clustering** — `KMeans(n_clusters=k, random_state=42, n_init=10)` assigns a cluster label to every record in the cleaned dataset.
- **Visualizations** — elbow curve, cluster distribution bar chart with counts/percentages, and a 2D scatter plot (direct feature plot for exactly two numerical features, otherwise a PCA projection showing variance explained), with cluster centroids marked.
- **Cluster profiles** — per-cluster customer count, percentage, and average value of each selected numerical feature.
- **Export** — download the cleaned dataset with its assigned `Cluster` column as `segmented_customer_dataset.csv`.

## Tech Stack

| Area | Technology |
| --- | --- |
| Language | Python 3.10+ |
| Web UI | Streamlit |
| Data handling | pandas, NumPy, openpyxl (`.xlsx`), xlrd (`.xls`) |
| Machine learning | scikit-learn (`KMeans`, `StandardScaler`, `PCA`) |
| Charts | Matplotlib, Seaborn |

## How It Works

1. **Load** — the uploaded/sample file is read into a pandas DataFrame and validated as non-empty.
2. **Inspect** — column types, missing values, duplicates, and identifier-like columns are detected and summarized.
3. **Select features** — numerical columns (identifiers excluded by default) and optionally one-hot encoded categorical columns form the feature matrix; at least two features are required.
4. **Preprocess** — duplicates are removed, missing numerical values are median-imputed, and features are standardized so no single large-scale column dominates the distance calculation.
5. **Choose k** — the elbow method over k = 2…10 suggests a cluster count; the user can adjust it.
6. **Cluster & visualize** — K-Means labels each record; results are shown as a distribution chart, a 2D scatter/PCA plot, and a cluster-profile table.
7. **Export** — the segmented dataset is downloadable as CSV.

## Project Structure

```text
├── app.py                            # Main Streamlit application (UI + clustering pipeline)
├── requirements.txt                  # Python dependencies
├── README.md                         # Project documentation
└── sample_data/
    ├── sample_customers.csv          # Retail mall customers (Age, AnnualIncome, SpendingScore)
    ├── sample_customers.xlsx         # Retail mall customers (Excel format)
    ├── sample_bike_showroom.csv      # Bike showroom (Bike_Model, Bike_Price, Service_Count, Purchase_Value, Visit_Count)
    └── sample_ecommerce_store.csv    # E-commerce (Orders, TotalAmount, AverageOrder, WebsiteVisits, DaysSinceLastPurchase)
```

## Getting Started

### Prerequisites

- Python 3.10 or newer

### Installation

```bash
git clone https://github.com/nikhilmalakala/customer-segmentation-using-clustering.git
cd customer-segmentation-using-clustering

python -m venv .venv
# Windows:
.\.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### Running the Application

```bash
streamlit run app.py
```

Then open <http://localhost:8501> in your browser (Streamlit usually opens it automatically). Upload your own CSV/Excel dataset or choose a sample dataset from the dropdown to see the full pipeline immediately.

## Screenshots / Demo

<!-- TODO: add screenshots here, e.g. docs/dashboard.png showing the KPI cards,
     elbow curve, and PCA scatter plot using the Retail Mall sample dataset. -->
_Screenshots to be added. To try the demo now, run the app and select a sample dataset from the dropdown._

## Limitations & Future Improvements

- K-Means assumes roughly spherical, similarly sized clusters; other algorithms (DBSCAN, Gaussian mixtures, hierarchical clustering) could suit non-spherical segments better.
- The elbow suggestion is a heuristic — it is shown as guidance, and the final k is left to the user.
- A numerical column that is entirely missing cannot be median-imputed; such columns should be dropped before upload.
- Possible next steps: silhouette score for validating k, named segment personas generated from cluster profiles, and tests around the identifier-detection heuristics.

## Key Learnings

- Why feature scaling matters before distance-based clustering, and how unscaled income/price columns can dominate segments.
- Handling messy real-world inputs generically: identifier columns, missing values, duplicates, and categorical features.
- Using the elbow method and PCA to make clustering results interpretable in a dashboard.
- Building an interactive data app end to end with Streamlit.

## Author

**Nikhil Malakala** — CSE student
GitHub: [@nikhilmalakala](https://github.com/nikhilmalakala)
