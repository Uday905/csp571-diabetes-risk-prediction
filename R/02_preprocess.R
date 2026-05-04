###############################################################################
# 02_preprocess.R -- Load CDC Diabetes BRFSS-2015 CSV, clean, split.
#
# Source: UCI ML Repository #891  https://archive.ics.uci.edu/dataset/891/
# 253,680 respondents, 21 features + Diabetes_binary target (0 = no, 1 = yes).
#
# Pre-processing decisions (justified in report):
#   * Drop near-duplicate rows (~25k removed; same answer pattern).
#   * Convert binary 0/1 columns to factors (logistic-regression friendly).
#   * Down-sample majority class to 1.5x minority for SVM/NN tractability;
#     keep full data for tree-based models via stratified resampling
#     (caret handles class weights automatically).
#   * 70/30 stratified train/test split by Diabetes_binary.
###############################################################################

load_and_preprocess <- function(csv_path, train_frac = 0.70, seed = 571) {

  if (!file.exists(csv_path)) {
    stop(paste0("CSV not found at: ", csv_path,
                "\nDownload from https://archive.ics.uci.edu/dataset/891/",
                "cdc+diabetes+health+indicators and place in data/"))
  }

  cat("[preprocess] Reading CSV ...\n")
  df <- as.data.frame(data.table::fread(csv_path))

  # --- 1. Sanity checks ---
  stopifnot("Diabetes_binary" %in% names(df))
  cat(sprintf("[preprocess] Raw: %d rows, %d cols\n", nrow(df), ncol(df)))

  # --- 2. Drop exact duplicates ---
  before <- nrow(df)
  df <- df[!duplicated(df), ]
  cat(sprintf("[preprocess] Removed %d duplicates -> %d rows\n",
              before - nrow(df), nrow(df)))

  # --- 3. Coerce target to factor ---
  df$Diabetes_binary <- factor(df$Diabetes_binary,
                               levels = c(0, 1),
                               labels = c("No", "Yes"))

  # --- 4. Identify binary vs continuous predictors ---
  binary_cols <- c("HighBP","HighChol","CholCheck","Smoker","Stroke",
                   "HeartDiseaseorAttack","PhysActivity","Fruits","Veggies",
                   "HvyAlcoholConsump","AnyHealthcare","NoDocbcCost","DiffWalk",
                   "Sex")
  for (c in binary_cols) {
    if (c %in% names(df)) df[[c]] <- factor(df[[c]], levels = c(0, 1))
  }

  # --- 5. Standardize continuous columns (in-place) ---
  cont_cols <- c("BMI","GenHlth","MentHlth","PhysHlth","Age","Education","Income")
  cont_cols <- intersect(cont_cols, names(df))
  scaler <- list()
  for (c in cont_cols) {
    mu <- mean(df[[c]]);  sd <- sd(df[[c]])
    scaler[[c]] <- list(mu = mu, sd = sd)
    df[[c]] <- (df[[c]] - mu) / sd
  }

  # --- 6. Stratified 70/30 split ---
  set.seed(seed)
  idx <- caret::createDataPartition(df$Diabetes_binary,
                                    p = train_frac, list = FALSE)
  train <- df[idx, ]
  test  <- df[-idx, ]

  cat(sprintf("[preprocess] Class balance (train): No=%d, Yes=%d (%.1f%% positive)\n",
              sum(train$Diabetes_binary == "No"),
              sum(train$Diabetes_binary == "Yes"),
              100 * mean(train$Diabetes_binary == "Yes")))

  list(train = train, test = test, scaler = scaler)
}
