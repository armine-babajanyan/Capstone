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

feats <- c("assets", "equity", "deposits", "liab_tot", "cash", "securities", "llres", "fixed_ass", "oreo", "othbor_liab", "subdebt")
sig_feats <- c("assets", "equity")

  d <- df_model %>%
    select(crisis_lbl, all_of(feats)) %>%
    pivot_longer(-crisis_lbl, names_to = "feature", values_to = "value") %>%
    filter(!is.na(value) & is.finite(value)) %>%
    mutate(feature_label = factor(feature_names[feature], levels = feature_names[feats]))
    
  sig_df <- tibble(
    feature_label = factor(feature_names[sig_feats], levels = feature_names[feats])
  )
  
  d <- d %>% 
      filter(value > 0) %>%
      mutate(value = log10(value))
      
  p <- ggplot(d, aes(x = value, fill = crisis_lbl, colour = crisis_lbl)) +
    geom_rect(data = sig_df, aes(xmin = -Inf, xmax = Inf, ymin = -Inf, ymax = Inf), 
              fill = "ivory", inherit.aes = FALSE) +
    geom_density(alpha = 0.35, linewidth = 0.4) +
    facet_wrap(~ feature_label, scales = "free", ncol = 3)
    
  b <- ggplot_build(p)
  # Check if geom_density layer has data for all panels
  cat("Density layer data rows per panel:\n")
  print(table(b$data[[2]]$PANEL))
