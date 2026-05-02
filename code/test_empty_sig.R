library(ggplot2)
d <- data.frame(
  feature_label = factor(rep(c("A", "B"), each=100)), 
  value = c(rnorm(100), rnorm(100, 5)), 
  crisis_lbl = rep(c("0", "1"), 100)
)
# sig_df is EMPTY
sig_df <- data.frame(feature_label = factor(character(0), levels=c("A", "B")))

p <- ggplot(d, aes(x = value, fill = crisis_lbl, colour = crisis_lbl)) +
    geom_rect(data = sig_df, aes(xmin = -Inf, xmax = Inf, ymin = -Inf, ymax = Inf), 
              fill = "ivory", inherit.aes = FALSE) +
    geom_density(alpha = 0.35, linewidth = 0.4) +
    facet_wrap(~ feature_label, scales = "free", ncol = 2)

ggplot_build(p)
