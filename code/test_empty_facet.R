library(ggplot2)
d <- data.frame(
  feature_label = factor(rep(c("A", "B"), each=100)), 
  value = c(rnorm(100), rnorm(100, 5)), 
  crisis_lbl = rep(c("0", "1"), 100)
)
# ONLY "A" is in sig_df
sig_df <- data.frame(feature_label = factor("A", levels=c("A", "B")))

p <- ggplot(d, aes(x = value, fill = crisis_lbl, colour = crisis_lbl)) +
    geom_rect(data = sig_df, aes(xmin = -Inf, xmax = Inf, ymin = -Inf, ymax = Inf), 
              fill = "ivory", inherit.aes = FALSE) +
    geom_density(alpha = 0.35, linewidth = 0.4) +
    facet_wrap(~ feature_label, scales = "free", ncol = 2)

b <- ggplot_build(p)
print(lapply(b$layout$panel_scales_y, function(s) s$get_limits()))
