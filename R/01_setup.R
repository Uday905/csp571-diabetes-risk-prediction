###############################################################################
# 01_setup.R -- Install and load all required packages
###############################################################################

required_pkgs <- c(
  "data.table",   # fast CSV read
  "dplyr",        # data wrangling
  "ggplot2",      # plotting
  "tidyr",        # reshape
  "caret",        # train/test split, CV utilities
  "glmnet",       # Lasso / Ridge logistic regression
  "randomForest", # bagging / random forest
  "gbm",          # gradient boosting
  "e1071",        # SVM
  "nnet",         # single-hidden-layer neural network
  "pROC",         # ROC / AUC
  "corrplot"      # correlation heatmap
)

install_if_missing <- function(pkgs) {
  miss <- pkgs[!vapply(pkgs, requireNamespace, logical(1), quietly = TRUE)]
  if (length(miss)) {
    cat("Installing missing packages:", paste(miss, collapse = ", "), "\n")
    install.packages(miss, repos = "https://cloud.r-project.org")
  }
}

install_if_missing(required_pkgs)
invisible(lapply(required_pkgs, function(p) {
  suppressPackageStartupMessages(library(p, character.only = TRUE))
}))

cat("[setup] All packages loaded.\n")
