###############################################################################
# 03_eda.R -- Exploratory Data Analysis & visualization
#
# Saves PNG plots to plots/. These plots are referenced in the report PDF
# and presentation slides, so RUN THIS BEFORE BUILDING THE REPORT.
###############################################################################

run_eda <- function(train, plot_dir) {
  if (!dir.exists(plot_dir)) dir.create(plot_dir, recursive = TRUE)

  # ---- 1. Class balance bar chart -----------------------------------------
  p1 <- ggplot(train, aes(x = Diabetes_binary, fill = Diabetes_binary)) +
    geom_bar() +
    geom_text(stat = "count", aes(label = scales::comma(..count..)),
              vjust = -0.4, size = 4) +
    scale_fill_manual(values = c("No" = "#2E86AB", "Yes" = "#E63946")) +
    labs(title = "Class Imbalance: Diabetes (binary)",
         x = "Diabetes status", y = "Count") +
    theme_minimal(base_size = 12) + theme(legend.position = "none")
  ggsave(file.path(plot_dir, "01_class_balance.png"), p1,
         width = 6, height = 4, dpi = 150)

  # ---- 2. BMI distribution by class --------------------------------------
  p2 <- ggplot(train, aes(x = BMI, fill = Diabetes_binary)) +
    geom_density(alpha = 0.55) +
    scale_fill_manual(values = c("No" = "#2E86AB", "Yes" = "#E63946")) +
    labs(title = "Standardized BMI by Diabetes Status",
         x = "BMI (z-score)", y = "Density", fill = "Diabetes") +
    theme_minimal(base_size = 12)
  ggsave(file.path(plot_dir, "02_bmi_density.png"), p2,
         width = 6, height = 4, dpi = 150)

  # ---- 3. Diabetes rate by Age bucket -------------------------------------
  age_summary <- train %>%
    mutate(Age_bin = cut(Age, breaks = 8)) %>%
    group_by(Age_bin) %>%
    summarise(rate = mean(Diabetes_binary == "Yes"), n = n(), .groups = "drop")

  p3 <- ggplot(age_summary, aes(x = Age_bin, y = rate)) +
    geom_col(fill = "#E63946") +
    geom_text(aes(label = sprintf("%.1f%%", 100 * rate)), vjust = -0.4, size = 3) +
    labs(title = "Diabetes Rate by Age Bucket",
         x = "Age (z-score, binned)", y = "Diabetes prevalence") +
    theme_minimal(base_size = 11) +
    theme(axis.text.x = element_text(angle = 45, hjust = 1))
  ggsave(file.path(plot_dir, "03_age_diabetes_rate.png"), p3,
         width = 7, height = 4, dpi = 150)

  # ---- 4. Correlation heatmap (continuous + recoded binary) --------------
  num_df <- train
  num_df$Diabetes_binary <- as.numeric(num_df$Diabetes_binary == "Yes")
  for (c in names(num_df)) {
    if (is.factor(num_df[[c]])) num_df[[c]] <- as.numeric(as.character(num_df[[c]]))
  }
  corr <- cor(num_df, use = "pairwise.complete.obs")
  png(file.path(plot_dir, "04_correlation.png"),
      width = 8, height = 8, units = "in", res = 150)
  corrplot::corrplot(corr, method = "color", type = "lower",
                     tl.col = "black", tl.cex = 0.7, tl.srt = 45,
                     col = colorRampPalette(c("#2E86AB", "white", "#E63946"))(100),
                     title = "Feature Correlation Matrix",
                     mar = c(0, 0, 1, 0))
  dev.off()

  # ---- 5. General-Health rating vs diabetes prevalence -------------------
  gh_summary <- train %>%
    group_by(GenHlth_bin = round(GenHlth, 1)) %>%
    summarise(rate = mean(Diabetes_binary == "Yes"), n = n(), .groups = "drop") %>%
    filter(n >= 50)

  p5 <- ggplot(gh_summary, aes(x = GenHlth_bin, y = rate)) +
    geom_point(aes(size = n), color = "#E63946", alpha = 0.7) +
    geom_smooth(method = "loess", se = TRUE, color = "#2E86AB") +
    labs(title = "Self-Reported General Health vs Diabetes Rate",
         x = "General Health (z-score, lower = better)",
         y = "Diabetes prevalence", size = "n") +
    theme_minimal(base_size = 12)
  ggsave(file.path(plot_dir, "05_genhealth_vs_diabetes.png"), p5,
         width = 7, height = 4, dpi = 150)

  cat("[eda] Five EDA plots saved to ", plot_dir, "\n", sep = "")
  invisible(TRUE)
}
