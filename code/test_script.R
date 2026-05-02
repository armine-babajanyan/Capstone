library(tidyverse)

df_model <- read_csv("../data/processed_data/df_model.csv", show_col_types = FALSE)
df_model <- df_model %>%
  mutate(crisis_lbl = factor(crisis,
                             levels = c(0, 1),
                             labels = c("Non-crisis", "Crisis")))

feature_names <- c(
  "assets" = "ssets",
  "equity" = "Equity",
  "ln_tot_gross" = "Loans",
  "deposits" = "Deposits",
  "liab_tot" = "Liabilities",
  "cash" = "Cash",
  "securities" = "Securities",
  "llres" = "Loan Loss Reserves",
  "fixed_ass" = "Fixed Assets",
  "oreo" = "Other Real Estate Owned",
  "othbor_liab" = "Other Borrowed Liabilities",
  "subdebt" = "Subordinated Debt"
)

log_features <- names(feature_names)[ names(feature_names) != "ln_tot_gross" ]
discrim <- tibble(feature = log_features, abs_d = 0.5)

plot_density <- function(feats, title, log_x = FALSE) {
  sig_feats <- discrim %>% filter(feature %in% feats, abs_d >= 0.2) %>% pull(feature)
  
  d <- df_model %>%
    select(crisis_lbl, all_of(feats)) %>%
    pivot_longer(-crisis_lbl, names_to = "feature", values_to = "value") %>%
    filter(!is.na(value) & is.finite(value)) %>%
    mutate(feature_label = factor(feature_names[feature], levels = feature_names[feats]))
    
  sig_df <- tibble(
    feature_label = factor(feature_names[sig_feats], levels = feature_names[feats])
  )
  
  if (log_x) {
    d <- d %>% 
      filter(value > 0) %>%
      mutate(value = log10(value))
    xlab <- "log10(value)"
  } else {
    xlab <- "Value"
  }
  
  p <- ggplot(d, aes(x = value, fill = crisis_lbl, colour = crisis_lbl)) +
    geom_rect(data = sig_df, aes(xmin = -Inf, xmax = Inf, ymin = -Inf, ymax = Inf), 
              fill = "ivory", inherit.aes = FALSE) +
    geom_density(alpha = 0.35, linewidth = 0.4) +
    facet_wrap(~ feature_label, scales = "free", ncol = 3)
  return(p)
}

p <- plot_density(log_features, "Test", log_x=TRUE)
b <- ggplot_build(p)
lapply(b$layout$panel_scales_x, function(s) s$get_limits())
