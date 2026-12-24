# Unsupervised Player Role Classification Pipeline (CS2 Esports)

An end-to-end **Python data science and machine learning pipeline** that collects competitive Counter-Strike 2 (CS2) match statistics, engineers domain-specific performance metrics, and applies **unsupervised K-Means clustering** to autonomously classify player roles across major international tournaments (*IEM Katowice* & *Budapest Major*).

---

## Key Features
- **Automated Data Collection:** Scrapes player-level tournament statistics using Selenium (`undetected-chromedriver`) and BeautifulSoup4, exporting clean tabular datasets (`.csv`).
- **Domain-Driven Feature Engineering:** Derives three composite behavioral metrics from raw match statistics (`Rating`, `K/D`, `Assists_per_round`, `Support_rounds`):
  - `Impact_Score = Rating * K/D`
  - `Sacrifice_Index = Assists_per_round * Support_rounds`
  - `Star_Factor = Rating / (Support_rounds + 0.1)`
- **Deterministic Unsupervised Clustering:** Standardizes features with `StandardScaler`, partitions players via `KMeans(n_clusters=3)`, and maps cluster centroids deterministically into three tactical archetypes:
  1. **Star Rifler** *(highest Impact Score centroid)*
  2. **IGL / Support** *(highest Sacrifice Index among remaining clusters)*
  3. **Entry / Rifler** *(remaining frontline cluster)*
- **Cross-Tournament Comparative Analysis:** Compares role consistency and performance shifts for overlapping and tournament-unique players across two separate events, with scatter-plot visualizations and a standalone interactive HTML report.

---

## Tech Stack
- **Language:** Python 3
- **Data Processing & ML:** `pandas`, `numpy`, `scikit-learn` (`KMeans`, `StandardScaler`)
- **Visualization:** `matplotlib`, `seaborn`
- **Web Scraping:** `selenium`, `undetected-chromedriver`, `beautifulsoup4`

---

## Project Structure

```text
CS2-Esports-Role-Classification/
├── scraper.py / screaper2.py                     # Automated HLTV tournament stat scrapers
├── cs2_deep_stats.csv                            # Raw scraped dataset (Tournament 1)
├── cs2_deep_stats_turnuva2.csv                   # Raw scraped dataset (Tournament 2)
├── main.py                                       # Feature engineering & K-Means clustering (Tournament 1)
├── main2.py                                      # Feature engineering & K-Means clustering (Tournament 2)
├── karsilastirma.py                              # Side-by-side cross-tournament visual comparison
├── cs2_final_roles_advanced.csv                  # Clustered output with predicted roles (Tournament 1)
├── cs2_final_roles_advanced_turnuva2.csv         # Clustered output with predicted roles (Tournament 2)
├── CS2 Rol Sınıflandırması (standalone).html     # Standalone visual analysis report
└── requirements.txt                              # Python dependencies
```

---

## Getting Started

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Clustering & Visualization
Using the included CSV datasets (no scraping required):
```bash
python main.py
python main2.py
python karsilastirma.py
```

### 3. (Optional) Collect Fresh Tournament Data
```bash
python scraper.py
```

---

## Author
**Buğra Bülbül** — Computer Engineering Undergraduate, Ankara University  
GitHub: [@Bugraull](https://github.com/Bugraull)
