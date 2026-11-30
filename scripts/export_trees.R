# Exports the seven binomial cover models' trees so the Python app can use
# them without R. Only needed if the models are retrained - the app already
# ships with models/wetland_cover_models.npz built from
# "final models nested CV 2026.rds" (2026 model update, script 3: unbalanced
# models selected by nested site-grouped cross-validation, refit on all sites).
#
# 1. Edit MODEL_PATH / OUT_DIR below and run this script in R
#    (needs the randomForest package).
# 2. Then, from the app folder with its Python environment active:
#      python scripts/build_model_npz.py "<OUT_DIR>"
#    which writes models/wetland_cover_models.npz.
# 3. Copy the thresholds into config/thresholds.csv ("CV maxSensSpec thresholds
#    for final models nested CV 2026.csv" from the same run). The app takes its
#    model names from that file, so no code changes are needed when the
#    selected extents change.
# 4. If the cover description rules changed, rebuild config/cover_combinations.csv
#    (columns cmix, cover_description; see README "Updating the models").
#
# getTree() is randomForest's own documented way of reading a tree back out,
# so the Python side never has to guess at randomForest's internal storage.
# The script also writes r_validation.csv (R's own predictions for the
# training data) so the port can be checked - see README "Model check".

library(randomForest)

MODEL_PATH <- "D:/Wetland inundation modelling/model update 2026/Hind cast case studies/final models nested CV 2026.rds"
OUT_DIR    <- "exported_trees"
MODELS     <- c("bare_50", "dryVeg_20", "dryVegBare_40", "greenVeg_50", "openwater_40", "veg_40", "water_50")
PREDICTORS <- c("wetness", "brightness", "greenness", "mean_TCW", "mean_TCB", "mean_TCG",
                "Q10W", "Q90W", "Q10B", "Q90B", "Q10G", "Q90G")

m <- readRDS(MODEL_PATH)      # named list of caret train objects
dir.create(OUT_DIR, showWarnings = FALSE)

for (k in MODELS) {
  fm <- m[[k]]$finalModel     # caret train object -> randomForest
  stopifnot(inherits(fm, "randomForest"))
  if (!identical(sort(rownames(fm$importance)), sort(PREDICTORS)))
    stop(k, ": predictors differ from the expected 12 - update PREDICTORS here and in build_model_npz.py")
  out <- vector("list", fm$ntree)
  for (t in seq_len(fm$ntree)) {
    d <- getTree(fm, k = t, labelVar = TRUE)
    d$tree <- t
    d$node <- seq_len(nrow(d))
    out[[t]] <- d
  }
  write.csv(do.call(rbind, out), file.path(OUT_DIR, paste0(k, ".csv")), row.names = FALSE)
  cat("Exported", k, "(", fm$ntree, "trees )\n")
}

X <- m[[MODELS[1]]]$trainingData[, PREDICTORS]
P <- sapply(MODELS, function(k) predict(m[[k]], X, type = "prob")[, "Presence"])
write.csv(cbind(X, P), file.path(OUT_DIR, "r_validation.csv"), row.names = FALSE)
cat("Wrote", file.path(OUT_DIR, "r_validation.csv"), "\n")
