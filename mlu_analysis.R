# MLU and MLU-matched comparisons (Section 4.8, Table 4)
# MLU is in morphemes (CLAN MLU command on the %mor tier), one value per child per month.

library(dplyr)

options(pillar.sigfig = 4, pillar.print_max = 100, width = 120)
set.seed(2026)

kids <- read.csv("data/children_tokens.csv", fileEncoding = "UTF-8-BOM")
mlu <- read.csv("data/mlu_by_month.csv", fileEncoding = "UTF-8-BOM") %>%
  rename(speaker = child, MLU = mlu_morphemes)

# mean MLU by year of age (Avia's MLU is blank at 45 months, a month with no classifier tokens)
mlu %>%
  filter(!is.na(MLU)) %>%
  group_by(speaker, year = age_months %/% 12) %>%
  summarise(mean_MLU = mean(MLU), months = n(), .groups = "drop")

# overt-noun tokens, each with the MLU of the month it was produced in
overt <- kids %>%
  left_join(mlu, by = c("speaker", "age_months")) %>%
  mutate(ge = as.integer(classifier_type == "general"),
         band = cut(MLU, c(0, 3, 4, Inf), right = FALSE, labels = c("below 3", "3-3.99", "4 or more"))) %>%
  filter(noun_status == "overt")

stopifnot(!anyNA(overt$MLU))


# ---- 个 share by MLU band -----------------------------------------------------------------------

# 95% interval from resampling whole sessions
boot_share <- function(d, B = 3000) {
  s <- d %>% group_by(session) %>% summarise(k = sum(ge), n = n())
  boot <- replicate(B, {
    i <- sample(nrow(s), replace = TRUE)
    100 * sum(s$k[i]) / sum(s$n[i])
  })
  tibble(n = sum(s$n), sessions = nrow(s), percent = 100 * sum(s$k) / sum(s$n),
         low = quantile(boot, .025), high = quantile(boot, .975))
}

# bands with fewer than 20 tokens are not reported
overt %>% count(speaker, band)

overt %>%
  group_by(speaker, band) %>%
  filter(n() >= 20) %>%
  group_modify(~ boot_share(.x))


# ---- Differences between children in MLU-matched months -----------------------------------------

boot_diff <- function(d, a, b, B = 3000) {
  sa <- d %>% filter(speaker == a) %>% group_by(session) %>% summarise(k = sum(ge), n = n())
  sb <- d %>% filter(speaker == b) %>% group_by(session) %>% summarise(k = sum(ge), n = n())
  boot <- replicate(B, {
    i <- sample(nrow(sa), replace = TRUE)
    j <- sample(nrow(sb), replace = TRUE)
    100 * (sum(sa$k[i]) / sum(sa$n[i]) - sum(sb$k[j]) / sum(sb$n[j]))
  })
  tibble(contrast = paste(a, "-", b), n_a = sum(sa$n), n_b = sum(sb$n),
         difference = 100 * (sum(sa$k) / sum(sa$n) - sum(sb$k) / sum(sb$n)),
         low = quantile(boot, .025), high = quantile(boot, .975))
}

# main range 3.0-4.5, then a wider and a narrower range as checks
for (range in list(c(3.0, 4.5), c(2.8, 4.8), c(3.2, 4.2))) {
  cat("\nMLU", range[1], "to", range[2], "\n")
  matched <- overt %>% filter(MLU >= range[1], MLU <= range[2])
  matched_num <- matched %>% filter(construction == "NUM+CL")

  cat("All overt-noun tokens\n")
  print(bind_rows(boot_diff(matched, "Avia", "XueXue"),
                  boot_diff(matched, "Luna", "XueXue"),
                  boot_diff(matched, "Avia", "Luna")))

  cat("NUM+CL only\n")
  print(bind_rows(boot_diff(matched_num, "Avia", "XueXue"),
                  boot_diff(matched_num, "Luna", "XueXue")))
}
