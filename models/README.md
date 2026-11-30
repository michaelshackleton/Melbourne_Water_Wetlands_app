# models/

`wetland_cover_models.npz` holds the seven random forests (1000 trees each)
from "final models nested CV 2026.rds" (2026 model update, script 3: bare_50,
dryVeg_20, dryVegBare_40, greenVeg_50, openwater_40, veg_40, water_50),
exported with R's getTree() (scripts/export_trees.R) and packed by
scripts/build_model_npz.py. Predictors, in order: wetness, brightness,
greenness, mean_TCW, mean_TCB, mean_TCG, Q10W, Q90W, Q10B, Q90B, Q10G, Q90G.
Checked against R's predict(type = "prob"): identical on the 1,186 training
records and 3,000 perturbed records (Nov 2026).
