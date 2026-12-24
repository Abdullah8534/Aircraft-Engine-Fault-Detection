Classifies NASA C-MAPSS (FD001) engine records as Fault (30 cycles or fewer remaining) or No Fault, comparing four models.

To run: put train_FD001.txt in the dataset folder, then run predictive_maintenance.py.
Needs pandas, numpy, scikit-learn, xgboost and matplotlib.

Limitations: C-MAPSS is simulated data, so performance on real-world engines may differ.
