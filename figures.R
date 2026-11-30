# Figures 1 and 2
# Curves: quadratic binomial GLM (logit) on session-level counts.
# Bands: 95% percentile intervals from 1,000 bootstrap resamples of sessions.

library(dplyr)
library(tidyr)
library(ggplot2)

set.seed(2026)
dir.create("figures", showWarnings = FALSE)

kids <- read.csv("data/children_tokens.csv", fileEncoding = "UTF-8-BOM")

# fitted curve and band for one line; d has one row per session (age_months, k, n)
fit_curve <- function(d, B = 1000) {
  ages <- data.frame(age_months = seq(min(d$age_months), max(d$age_months), length.out = 100))
  fit <- function(data) {
    # glm warns when fitted values reach 0 or 100%, which happens for shares near ceiling
    model <- suppressWarnings(glm(cbind(k, n - k) ~ poly(age_months, 2, raw = TRUE),
                                  family = binomial, data = data))
    100 * predict(model, ages, type = "response")
  }
  boot <- replicate(B, fit(d[sample(nrow(d), replace = TRUE), ]))
  ages %>% mutate(percent = fit(d),
                  low = apply(boot, 1, quantile, .025),
                  high = apply(boot, 1, quantile, .975))
}

theme_set(theme_bw(base_size = 9) +
            theme(panel.grid.minor = element_blank(), legend.position = "bottom",
                  strip.background = element_blank(), strip.text = element_text(face = "bold", size = 10)))


# ---- Figure 1: 个 share of overt-noun tokens ----------------------------------------------------

overt <- kids %>%
  filter(noun_status == "overt") %>%
  mutate(ge = as.integer(classifier_type == "general"))

lines1 <- bind_rows(overt %>% filter(construction %in% c("DEM+CL", "NUM+CL")),
                    overt %>% mutate(construction = "Overall")) %>%
  group_by(speaker, construction, session, age_months) %>%
  summarise(k = sum(ge), n = n(), .groups = "drop")

curves1 <- lines1 %>%
  group_by(speaker, construction) %>%
  group_modify(~ {
    # no band when 3 or fewer sessions fall below 100%: the model is not identified
    curve <- fit_curve(.x)
    if (sum(.x$k < .x$n) <= 3) curve <- mutate(curve, low = NA, high = NA)
    curve
  }) %>%
  ungroup()

# monthly points, months with at least 5 tokens
points1 <- lines1 %>%
  filter(construction != "Overall") %>%
  group_by(speaker, construction, age_months) %>%
  summarise(k = sum(k), n = sum(n), .groups = "drop") %>%
  filter(n >= 5)

colours1 <- c("DEM+CL" = "#4c78a8", "NUM+CL" = "#f58518", "Overall" = "#333333")

fig1 <- ggplot(curves1, aes(age_months, percent, colour = construction, fill = construction)) +
  geom_ribbon(aes(ymin = low, ymax = high), data = filter(curves1, !is.na(low)), alpha = .13, colour = NA) +
  geom_line(aes(linetype = construction)) +
  geom_point(aes(y = 100 * k / n, size = n), data = points1, alpha = .65) +
  facet_wrap(~ speaker, ncol = 1, axes = "all_x") +
  scale_colour_manual(values = colours1, aesthetics = c("colour", "fill")) +
  scale_linetype_manual(values = c("solid", "solid", "dashed")) +
  scale_size_area(max_size = 3.5, guide = "none") +
  scale_x_continuous(breaks = c(24, 36, 48, 60), limits = c(18, 61)) +
  coord_cartesian(ylim = c(30, 101)) +
  labs(x = "Age (months)", y = "Share of overt-noun tokens that are 个 gè (%)",
       colour = NULL, fill = NULL, linetype = NULL)

print(fig1)

#ggsave("figures/figure1.png", fig1, width = 4.5, height = 7.4, dpi = 600)


# ---- Figure 2: construction mix -----------------------------------------------------------------

constructions <- c("DEM+CL", "NUM+CL", "CL+N", "DEM+NUM+CL")

# k = tokens of each construction in each session (0 if it does not occur), n = all tokens in the session
lines2 <- kids %>%
  count(speaker, session, age_months, construction, name = "k") %>%
  group_by(speaker, session) %>%
  mutate(n = sum(k)) %>%
  ungroup() %>%
  complete(nesting(speaker, session, age_months, n), construction = constructions, fill = list(k = 0)) %>%
  filter(construction %in% constructions) %>%
  mutate(construction = factor(construction, levels = constructions))

curves2 <- lines2 %>%
  group_by(speaker, construction) %>%
  group_modify(~ fit_curve(.x)) %>%
  ungroup()

# monthly points, months with at least 10 tokens
points2 <- lines2 %>%
  group_by(speaker, construction, age_months) %>%
  summarise(k = sum(k), n = sum(n), .groups = "drop") %>%
  filter(n >= 10)

colours2 <- c("DEM+CL" = "#4c78a8", "NUM+CL" = "#f58518", "CL+N" = "#54a24b", "DEM+NUM+CL" = "#9d755d")

fig2 <- ggplot(curves2, aes(age_months, percent, colour = construction, fill = construction)) +
  geom_ribbon(aes(ymin = low, ymax = high), alpha = .15, colour = NA) +
  geom_line() +
  geom_point(aes(y = 100 * k / n, size = n), data = points2, alpha = .65) +
  facet_wrap(~ speaker, ncol = 1, axes = "all_x") +
  scale_colour_manual(values = colours2, aesthetics = c("colour", "fill")) +
  scale_size_area(max_size = 3.5, guide = "none") +
  scale_x_continuous(breaks = c(24, 36, 48, 60), limits = c(18, 61)) +
  coord_cartesian(ylim = c(-2, 100)) +
  labs(x = "Age (months)", y = "Share of classifier tokens (%)", colour = NULL, fill = NULL)

print(fig2)

#ggsave("figures/figure2.png", fig2, width = 4.5, height = 7.4, dpi = 600)
