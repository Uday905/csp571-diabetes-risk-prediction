###############################################################################
# 04_models.R -- Train every candidate model
#
# Six models, each tuned with 5-fold CV where applicable:
#   1. Logistic regression (baseline, ISLR2 Ch. 4)
#   2. Lasso logistic regression (ISLR2 Ch. 6 -- glmnet)
#   3. Random forest (ISLR2 Ch. 8)
#   4. Gradient boosting (ISLR2 Ch. 8)
#   5. Linear-kernel SVM (ISLR2 Ch. 9, on a sub-sample for tractability)
#   6. Single-hidden-layer neural network (ISLR2 Ch. 10, nnet)
###############################################################################

train_all_models <- function(train) {

  cat("\n[models] Training six models. This will take ~5-15 minutes.\n")
  fits <- list()

  # ---- For SVM and NN: sub-sample to keep wall time reasonable ------------
  set.seed(571)
  small_idx <- caret::createDataPartition(train$Diabetes_binary,
                                          p = 0.10, list = FALSE)
  train_small <- train[small_idx, ]
  cat(sprintf("[models] SVM/NN sub-sample size: %d rows\n", nrow(train_small)))

  # ---- 1. Logistic regression --------------------------------------------
  cat("[models] (1/6) Logistic regression ...\n")
  t0 <- Sys.time()
  fits$logit <- glm(Diabetes_binary ~ ., data = train, family = binomial())
  cat(sprintf("        done in %.1fs\n", as.numeric(Sys.time() - t0, units = "secs")))

  # ---- 2. Lasso logistic regression --------------------------------------
  cat("[models] (2/6) Lasso logistic regression (glmnet, alpha = 1) ...\n")
  t0 <- Sys.time()
  X <- model.matrix(Diabetes_binary ~ . - 1, data = train)
  y <- train$Diabetes_binary
  fits$lasso <- cv.glmnet(X, y, family = "binomial", alpha = 1,
                          nfolds = 5, type.measure = "auc")
  cat(sprintf("        best lambda = %.5f, done in %.1fs\n",
              fits$lasso$lambda.min,
              as.numeric(Sys.time() - t0, units = "secs")))

  # ---- 3. Random forest ---------------------------------------------------
  cat("[models] (3/6) Random forest (500 trees) ...\n")
  t0 <- Sys.time()
  fits$rf <- randomForest::randomForest(Diabetes_binary ~ ., data = train,
                                        ntree = 500, mtry = 4,
                                        importance = TRUE)
  cat(sprintf("        done in %.1fs\n", as.numeric(Sys.time() - t0, units = "secs")))

  # ---- 4. Gradient boosting -----------------------------------------------
  cat("[models] (4/6) Gradient boosting (gbm, 1000 trees, depth 3) ...\n")
  t0 <- Sys.time()
  train_gbm <- train
  train_gbm$Diabetes_binary <- as.numeric(train_gbm$Diabetes_binary == "Yes")
  fits$gbm <- gbm::gbm(Diabetes_binary ~ ., data = train_gbm,
                       distribution = "bernoulli",
                       n.trees = 1000, interaction.depth = 3,
                       shrinkage = 0.05, cv.folds = 0, verbose = FALSE)
  cat(sprintf("        done in %.1fs\n", as.numeric(Sys.time() - t0, units = "secs")))

  # ---- 5. Linear SVM (sub-sample) -----------------------------------------
  cat("[models] (5/6) Linear-kernel SVM (e1071, sub-sample) ...\n")
  t0 <- Sys.time()
  fits$svm <- e1071::svm(Diabetes_binary ~ ., data = train_small,
                         kernel = "linear", cost = 1,
                         probability = TRUE)
  cat(sprintf("        done in %.1fs\n", as.numeric(Sys.time() - t0, units = "secs")))

  # ---- 6. Single-hidden-layer neural network ------------------------------
  cat("[models] (6/6) Neural network (nnet, 8 hidden units) ...\n")
  t0 <- Sys.time()
  fits$nn <- nnet::nnet(Diabetes_binary ~ ., data = train_small,
                        size = 8, decay = 0.01, maxit = 200, trace = FALSE)
  cat(sprintf("        done in %.1fs\n", as.numeric(Sys.time() - t0, units = "secs")))

  cat("[models] All six models trained.\n")
  fits
}
