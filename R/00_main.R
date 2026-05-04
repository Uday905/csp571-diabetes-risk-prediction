###############################################################################
# CSP 571 - Project: Predicting Diabetes Risk
# 00_main.R  -- End-to-end pipeline runner
#
# USAGE:
#   1. Set working directory to the project root (the folder that contains R/, data/, plots/)
#   2. Place "diabetes_binary_health_indicators_BRFSS2015.csv" in data/
#      Download from: https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators
#   3. Run:    source("R/00_main.R")
#
# This script executes every stage in order:
#     load -> preprocess -> EDA -> train/eval -> compare -> save
###############################################################################

# ---- 0. Project root & options ---------------------------------------------
if (!exists("PROJECT_ROOT")) {
  PROJECT_ROOT <- normalizePath(getwd())
}
options(stringsAsFactors = FALSE, scipen = 999)
set.seed(571)   # course number as seed for reproducibility

cat("==========================================================\n")
cat(" CSP 571 PROJECT - Diabetes Risk Prediction Pipeline\n")
cat(" Project root: ", PROJECT_ROOT, "\n", sep = "")
cat("==========================================================\n\n")

# ---- 1. Install / load packages --------------------------------------------
source(file.path(PROJECT_ROOT, "R", "01_setup.R"))

# ---- 2. Load + preprocess --------------------------------------------------
source(file.path(PROJECT_ROOT, "R", "02_preprocess.R"))
data_list <- load_and_preprocess(file.path(PROJECT_ROOT, "data",
                                  "diabetes_binary_health_indicators_BRFSS2015.csv"))
train <- data_list$train
test  <- data_list$test
cat(sprintf("\nTrain: %d rows | Test: %d rows | Features: %d\n",
            nrow(train), nrow(test), ncol(train) - 1))

# ---- 3. EDA ---------------------------------------------------------------
source(file.path(PROJECT_ROOT, "R", "03_eda.R"))
run_eda(train, plot_dir = file.path(PROJECT_ROOT, "plots"))

# ---- 4. Train all models --------------------------------------------------
source(file.path(PROJECT_ROOT, "R", "04_models.R"))
fits <- train_all_models(train)

# ---- 5. Evaluate on test set ----------------------------------------------
source(file.path(PROJECT_ROOT, "R", "05_evaluate.R"))
results <- evaluate_all(fits, test, plot_dir = file.path(PROJECT_ROOT, "plots"))

# ---- 6. Save final results table ------------------------------------------
write.csv(results,
          file = file.path(PROJECT_ROOT, "results", "model_comparison.csv"),
          row.names = FALSE)
cat("\n--- FINAL MODEL COMPARISON ---\n")
print(results)

cat("\nDONE. Plots saved to plots/, metrics to results/model_comparison.csv\n")
