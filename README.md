# NASA Potentially Hazardous Asteroid Classifier

End-to-end machine learning pipeline predicting whether Near-Earth Objects (NEOs) are potentially hazardous using orbital and close-approach data from the NASA NeoWs API.

## Key Highlights
- **Data Collection:** Automated pagination and caching from the NASA NEO Browse API (`6,000` asteroid records).
- **Data Leakage Prevention:** Removed deterministic/leaky features (`moid`, `absolute_magnitude_h`, `diameter_min_km`, `diameter_max_km`) prior to splitting.
- **Modeling & Tuning:** Cost-complexity pruning (`ccp_alpha`) with 5-fold `StratifiedKFold` cross-validation and `class_weight='balanced'` to handle class imbalance (`0.87` recall on hazardous asteroids).