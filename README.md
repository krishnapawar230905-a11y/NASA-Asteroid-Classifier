# NASA Potentially Hazardous Asteroid Classifier

A machine learning classification pipeline built using real Near-Earth Object (NEO) orbital and close-approach telemetry fetched from the [NASA NeoWs (Near Earth Object Web Service) API](https://api.nasa.gov/). The project predicts whether an asteroid is classified as potentially hazardous (`is_potentially_hazardous_asteroid`) without relying on deterministic definition shortcuts.

## Dataset & Feature Engineering

The dataset consists of **6,000 Near-Earth Objects** retrieved via paginated API requests (`300 pages × 20 objects`) with local JSON caching.

### Data Leakage Prevention
In astronomical definitions, Potentially Hazardous Asteroids (PHAs) are strictly defined by Minimum Orbit Intersection Distance ($\text{MOID} \le 0.05\text{ AU}$) and Absolute Magnitude ($H \le 22.0$). To ensure the models learn genuine orbital dynamics rather than trivially memorizing threshold rules, the following leaky features and identifiers are explicitly dropped prior to training:
* **Dropped Leaky Features:** `moid`, `absolute_magnitude_h`, `diameter_min_km`, `diameter_max_km`
* **Dropped Identifiers:** `id`, `name`

### Features Used (8 Orbital & Kinematic Predictors)
* `closest_miss_au`: Minimum recorded close-approach miss distance (in Astronomical Units)
* `fastest_vel_kms`: Maximum recorded relative velocity during close approaches ($\text{km/s}$)
* `eccentricity`: Orbital eccentricity
* `inclination`: Orbital inclination (degrees)
* `semi_major_axis`: Semi-major axis of the orbit (AU)
* `perihelion_distance`: Closest approach to the Sun (AU)
* `aphelion_distance`: Farthest distance from the Sun (AU)
* `orbital_period`: Sidereal orbital period (days)

### Preprocessing Pipeline
1. **Stratified Split:** 80/20 train-test split (`4,800` train / `1,200` test) preserving class distribution (`random_state=42`).
2. **Leak-Free Imputation:** Missing values in `closest_miss_au` and `fastest_vel_kms` (324 records) are imputed using `SimpleImputer(strategy='median')` fit strictly on `X_train` before transforming `X_test`.

---

## Modeling & Results

Two tree-based models are trained and evaluated on the leak-free feature set:

### 1. Cost-Complexity Pruned Decision Tree
* **Class Imbalance Handling:** Configured with `class_weight='balanced'` to prioritize recall on the minority hazardous class (`223` positive instances in the test set).
* **Hyperparameter Tuning:** 5-fold `StratifiedKFold` cross-validation across `ccp_alpha` candidates from the minimal cost-complexity pruning path, optimizing for F1-score (`best_alpha = 0.002349`, CV F1 = `0.5089`).

### 2. Random Forest Classifier
* **Configuration:** Ensemble of 203 decision trees (`n_estimators=203`) with Out-of-Bag validation (`oob_score=True`).
* **Performance:** Significantly reduces variance over a single decision tree, boosting overall test accuracy by nearly **11 percentage points**.

### Benchmark Comparison

| Model | Validation Metric | Test Accuracy | Notes |
| :--- | :--- | :--- | :--- |
| **Decision Tree (Pruned)** | 5-Fold CV F1: `0.5089` | `72.17%` | High minority recall (**87%**), precision **39%**, F1 **0.54** |
| **Random Forest (203 Trees)** | OOB Score: `82.65%` | **`83.00%`** | Strong overall generalization across orbital features |

---

## Project Structure

```text
├── Asteroid_Classifier_NASA.ipynb   # Data ingestion, preprocessing, Decision Tree & Random Forest models
├── asteroids.csv                    # Processed dataset of 6,000 Near-Earth Objects
├── cache/                           # Cached raw JSON responses from NASA NeoWs API
└── README.md                        # Project documentation