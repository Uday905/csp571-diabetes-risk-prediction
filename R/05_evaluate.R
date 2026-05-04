###############################################################################
# 05_evaluate.R -- Score every model on the held-out test set.
#
# Returns a tidy data frame of: Accuracy, Sensitivity (recall),
# Specificity, Precision, F1, AUC.
###############################################################################

eval_one <- function(name, prob, truth) {
  pred <- factor(ifelse(prob >= 0.5, "Yes", "No"), levels = c("No", "Yes"))
  cm   <- caret::confusionMatrix(pred, truth, positive = "Yes")
  auc  <- pROC::auc(pROC::roc(truth, prob, quiet = TRUE,
                              levels = c("No", "Yes"), direction = "<"))
  data.frame(
    Model       = name,
    Accuracy    = round(unname(cm$overall["Accuracy"]),    4),
    Sensitivity = round(unname(cm$byClass["Sensitivity"]), 4),
    Specificity = round(unname(cm$byClass["Specificity"]), 4),
    Precision   = round(unname(cm$byClass["Precision"]),   4),
    F1          = round(unname(cm$byClass["F1"]),          4),
    AUC         = round(as.numeric(auc),                   4)
  )
}

evaluate_all <- function(fits, test, plot_dir) {
  if (!dir.exists(plot_dir)) dir.create(plot_dir, recursive = TRUE)
  truth <- test$Diabetes_binary
  results <- list()
  rocs    <- list()

  # ---- 1. Logistic --------------------------------------------------------
  p_logit <- predict(fits$logit, newdata = test, type = "response")
  results[[1]] <- eval_one("Logistic", p_logit, truth)
  rocs[["Logistic"]] <- pROC::roc(truth, p_logit, quiet = TRUE,
                                  levels = c("No","Yes"), direction = "<")

  # ---- 2. Lasso -----------------------------------------------------------
  X_test <- model.matrix(Diabetes_binary ~ . - 1, data = test)
  p_lasso <- as.numeric(predict(fits$lasso, newx = X_test,
                                s = "lambda.min", type = "response"))
  results[[2]] <- eval_one("Lasso", p_lasso, truth)
  rocs[["Lasso"]] <- pROC::roc(truth, p_lasso, quiet = TRUE,
                               levels = c("No","Yes"), direction = "<")

  # ---- 3. Random forest ---------------------------------------------------
  p_rf <- predict(fits$rf, newdata = test, type = "prob")[, "Yes"]
  results[[3]] <- eval_one("RandomForest", p_rf, truth)
  rocs[["RandomForest"]] <- pROC::roc(truth, p_rf, quiet = TRUE,
                                      levels = c("No","Yes"), direction = "<")

  # ---- 4. Gradient boosting ----------------------------------------------
  p_gbm <- gbm::predict.gbm(fits$gbm, newdata = test,
                            n.trees = 1000, type = "response")
  results[[4]] <- eval_one("GBM", p_gbm, truth)
  rocs[["GBM"]] <- pROC::roc(truth, p_gbm, quiet = TRUE,
                             levels = c("No","Yes"), direction = "<")

  # ---- 5. SVM -------------------------------------------------------------
  svm_pred <- predict(fits$svm, newdata = test, probability = TRUE)
  p_svm    <- attr(svm_pred, "probabilities")[, "Yes"]
  results[[5]] <- eval_one("SVM", p_svm, truth)
  rocs[["SVM"]] <- pROC::roc(truth, p_svm, quiet = TRUE,
                             levels = c("No","Yes"), direction = "<")

  # ---- 6. Neural network --------------------------------------------------
  p_nn <- as.numeric(predict(fits$nn, newdata = test, type = "raw"))
  results[[6]] <- eval_one("NeuralNet", p_nn, truth)
  rocs[["NeuralNet"]] <- pROC::roc(truth, p_nn, quiet = TRUE,
                                   levels = c("No","Yes"), direction = "<")

  results_df <- do.call(rbind, results)
  results_df <- results_df[order(-results_df$AUC), ]

  # ---- Plot 6: ROC overlay -----------------------------------------------
  png(file.path(plot_dir, "06_roc_curves.png"),
      width = 7, height = 6, units = "in", res = 150)
  cols <- c("#E63946","#2E86AB","#06A77D","#F4A261","#264653","#9B5DE5")
  plot(rocs[[1]], col = cols[1], lwd = 2,
       main = "ROC Curves (test set)")
  for (i in 2:length(rocs)) lines(rocs[[i]], col = cols[i], lwd = 2)
  legend("bottomright",
         legend = sprintf("%s (AUC=%.3f)", names(rocs),
                          sapply(rocs, function(r) as.numeric(pROC::auc(r)))),
         col = cols[seq_along(rocs)], lwd = 2, cex = 0.8)
  dev.off()

  # ---- Plot 7: Variable importance from RF -------------------------------
  png(file.path(plot_dir, "07_rf_importance.png"),
      width = 7, height = 6, units = "in", res = 150)
  randomForest::varImpPlot(fits$rf, n.var = 10,
                           main = "Random Forest Variable Importance (top 10)")
  dev.off()

  cat("[evaluate] ROC + importance plots saved.\n")
  results_df
}
