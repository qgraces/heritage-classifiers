# Classifier use in Avia, Luna (heritage), XueXue (monolingual) and their mothers
# Tables 1-3 and the other numbers in the text. Section numbers are given in the headings.

library(dplyr)
library(tidyr)
library(stringr)

options(pillar.sigfig = 4, pillar.print_max = 100, width = 120)
set.seed(2026)

kids <- read.csv("data/children_tokens.csv", fileEncoding = "UTF-8-BOM", na.strings = "")
moms <- read.csv("data/mothers_tokens.csv", fileEncoding = "UTF-8-BOM", na.strings = "")
nouns <- read.csv("data/nouns_in_paper.csv", fileEncoding = "UTF-8-BOM")

add_vars <- function(d) {
  d %>% mutate(ge = as.integer(classifier_type == "general"),
               year = age_months %/% 12,
               age = paste0(year, ";", age_months %% 12),
               misselected = misselection %in% "yes")
}
kids <- add_vars(kids)
moms <- add_vars(moms)

# shared window: 2;0-3;11, the ages at which all three children were recorded
shared <- kids %>% filter(between(age_months, 24, 47))


# 个 share with a 95% interval.
# Children: bootstrap over whole sessions, because tokens within a session are not independent.
boot_share <- function(d, B = 5000) {
  s <- d %>% group_by(session) %>% summarise(k = sum(ge), n = n())
  boot <- replicate(B, {
    i <- sample(nrow(s), replace = TRUE)
    100 * sum(s$k[i]) / sum(s$n[i])
  })
  tibble(k = sum(s$k), n = sum(s$n), percent = 100 * k / n,
         low = quantile(boot, .025), high = quantile(boot, .975))
}

# Mothers: exact (Clopper-Pearson) binomial interval. Too narrow (ignores sessions), so descriptive only.
exact_share <- function(d) {
  ci <- 100 * binom.test(sum(d$ge), nrow(d))$conf.int
  tibble(k = sum(d$ge), n = nrow(d), percent = 100 * k / n, low = ci[1], high = ci[2])
}

kid_shares <- function(d) d %>% group_by(speaker) %>% group_modify(~ boot_share(.x))
mom_shares <- function(d) d %>% group_by(speaker) %>% group_modify(~ exact_share(.x))


# ---- Sample (Tables 1 and 2, panel A; Section 3) ------------------------------------------------

bind_rows(kids, moms) %>%
  group_by(speaker) %>%
  summarise(sessions = n_distinct(session), tokens = n(),
            first_age = age[which.min(age_months)], last_age = age[which.max(age_months)])

nrow(kids)
nrow(moms)

# ages of the sampled maternal sessions, and the gaps between them in months
moms %>%
  distinct(speaker, session, age_months, age) %>%
  arrange(speaker, age_months) %>%
  group_by(speaker) %>%
  summarise(ages = paste(age, collapse = ", "),
            gaps = paste(diff(age_months), collapse = ", "))


# ---- 个 share (Tables 1 and 2, panels B and C; Sections 4.1, 4.5, 4.6) ---------------------------

# shared window
kid_shares(shared)

# by year of age
kids %>% group_by(speaker, year) %>% group_modify(~ boot_share(.x))
moms %>% group_by(speaker, year) %>% group_modify(~ exact_share(.x))

# all recorded months
kid_shares(kids)
mom_shares(moms)

# overt vs omitted noun, all months
kids %>% group_by(speaker, noun_status) %>% group_modify(~ boot_share(.x))
moms %>% group_by(speaker, noun_status) %>% group_modify(~ exact_share(.x))

# overt vs omitted noun, shared window
shared %>% group_by(speaker, noun_status) %>% group_modify(~ boot_share(.x))

# overt noun by year of age
kids %>%
  filter(noun_status == "overt") %>%
  group_by(speaker, year) %>%
  summarise(k = sum(ge), n = n(), percent = 100 * mean(ge), .groups = "drop")

# the two heritage children pooled, shared window
shared %>%
  filter(speaker != "XueXue") %>%
  summarise(k = sum(ge), n = n(), percent = 100 * mean(ge),
            overt_k = sum(ge[noun_status == "overt"]), overt_n = sum(noun_status == "overt"),
            overt_percent = 100 * overt_k / overt_n)

# variability between sessions (sessions with at least 5 tokens)
bind_rows(kids, moms) %>%
  group_by(speaker, session) %>%
  summarise(n = n(), percent = 100 * mean(ge), .groups = "drop") %>%
  filter(n >= 5) %>%
  group_by(speaker) %>%
  summarise(sessions = n(), median = median(percent), min = min(percent), max = max(percent),
            sd = sd(percent))


# ---- Specific classifiers (Tables 1 and 2, panel D; Section 4.4) --------------------------------
# Misselections are left out of the diversity counts.

specific <- bind_rows(kids, moms) %>% filter(ge == 0, !misselected)

# all months
specific %>% group_by(speaker) %>% summarise(tokens = n(), types = n_distinct(classifier))
sum(specific$speaker %in% c("Avia", "Luna", "XueXue"))

# shared window
specific_shared <- shared %>% filter(ge == 0, !misselected)
specific_shared %>% group_by(speaker) %>% summarise(tokens = n(), types = n_distinct(classifier))
specific_shared %>% count(speaker, classifier) %>% arrange(speaker, desc(n))

# Rarefaction (Hurlbert, 1971): expected number of types in a random draw of m tokens.
# m = 13, the number of tokens from the child with the fewest (Luna).
m <- min(table(specific_shared$speaker))
specific_shared %>%
  count(speaker, classifier) %>%
  group_by(speaker) %>%
  summarise(expected_types = sum(1 - choose(sum(n) - n, m) / choose(sum(n), m)))

# spread across 10,000 random draws of m tokens
for (child in c("Avia", "Luna", "XueXue")) {
  x <- specific_shared$classifier[specific_shared$speaker == child]
  types <- replicate(10000, n_distinct(sample(x, m)))
  cat(child, ": mean", round(mean(types), 1), " SD", round(sd(types), 2),
      " 95% of draws", quantile(types, c(.025, .975)), "\n")
}

# number of types if misselections are counted too
shared %>% filter(ge == 0) %>% group_by(speaker) %>% summarise(types = n_distinct(classifier))

# nouns Avia used with the specific classifiers 只, 本 and 条
nouns %>%
  filter(use == "specific_classifier_pairing") %>%
  group_by(classifier) %>%
  summarise(n_nouns = n_distinct(noun), nouns = paste(noun, collapse = ", "))

# nouns used with both 个 and a specific classifier
nouns %>%
  filter(use == "alternation") %>%
  group_by(speaker) %>%
  summarise(nouns = n(), within_one_session = sum(within_one_session == "yes"))

# self-correction
kids %>% filter(str_detect(note, "self-correction")) %>% select(speaker, age, utterance, classifier)


# ---- Constructions (Tables 1 and 2, panels E and F; Section 4.2) --------------------------------

# construction mix: n and % of each speaker's tokens
bind_rows(kids, moms) %>%
  count(speaker, construction) %>%
  group_by(speaker) %>%
  mutate(percent = 100 * n / sum(n)) %>%
  ungroup()

# construction mix by year of age
kids %>%
  count(speaker, year, construction) %>%
  group_by(speaker, year) %>%
  mutate(percent = 100 * n / sum(n)) %>%
  ungroup() %>%
  select(-n) %>%
  pivot_wider(names_from = construction, values_from = percent, values_fill = 0)

# 个 share within each construction
bind_rows(kids, moms) %>%
  group_by(speaker, construction) %>%
  summarise(k = sum(ge), n = n(), percent = 100 * mean(ge), specific = sum(ge == 0), .groups = "drop")

# heritage children pooled, NUM+CL
kids %>%
  filter(speaker != "XueXue", construction == "NUM+CL") %>%
  summarise(k = sum(ge), n = n(), percent = 100 * mean(ge))

# where the correctly selected specific classifiers occur
specific %>%
  filter(speaker %in% c("Avia", "Luna", "XueXue")) %>%
  count(construction) %>%
  mutate(percent = 100 * n / sum(n))

# first age at which each construction occurs
kids %>%
  filter(construction != "Other") %>%
  group_by(speaker, construction) %>%
  slice_min(age_months, n = 1, with_ties = FALSE) %>%
  ungroup() %>%
  select(speaker, construction, age) %>%
  pivot_wider(names_from = construction, values_from = age)

# Different numerals (NUM+CL) and demonstratives (DEM+CL) used before the classifier.
# The pattern takes the character right before the classifier, allowing for CHAT brackets,
# and covers fused forms such as 这个.
before_classifier <- function(utterance, classifier, characters) {
  pattern <- paste0("(?:^|\\s)[<\\[(]*([", characters, "])(?:[>\\])]*\\s+[<\\[(]*)?",
                    classifier, "[>\\])]*(?=\\s|$)")
  str_match(utterance, pattern)[, 2]
}

kids %>%
  filter(construction %in% c("NUM+CL", "DEM+CL")) %>%
  mutate(word = ifelse(construction == "NUM+CL",
                       before_classifier(utterance, classifier, "一二两三四五六七八九十"),
                       before_classifier(utterance, classifier, "这那"))) %>%
  group_by(speaker, construction) %>%
  summarise(different_words = n_distinct(word, na.rm = TRUE), unidentified = sum(is.na(word)),
            .groups = "drop")


# ---- Misselections (Section 4.3) -------------------------------

bind_rows(kids, moms) %>% filter(misselected) %>% select(speaker, age, classifier, note, utterance)

# specific-classifier tokens, including misselections
kids %>%
  filter(ge == 0) %>%
  group_by(speaker) %>%
  summarise(specific = n(), misselected = sum(misselected))


# ---- Differences between children, shared window (Table 3, Section 4.7) -------------------------

# difference in 个 share (a minus b, percentage points), resampling each child's sessions
boot_diff <- function(d, a, b, B = 5000) {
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

shared_overt <- shared %>% filter(noun_status == "overt")
bind_rows(boot_diff(shared_overt, "Avia", "XueXue"),
          boot_diff(shared_overt, "Luna", "XueXue"),
          boot_diff(shared_overt, "Avia", "Luna"))

shared_num <- shared %>% filter(construction == "NUM+CL")
bind_rows(boot_diff(shared_num, "Avia", "XueXue"),
          boot_diff(shared_num, "Luna", "XueXue"),
          boot_diff(shared_num, "Avia", "Luna"))


# ---- Sensitivity: drop each child's two largest sessions (overt noun, shared window) ------------

largest <- shared_overt %>%
  count(speaker, session) %>%
  group_by(speaker) %>%
  slice_max(n, n = 2, with_ties = FALSE)
largest

shared_overt %>%
  anti_join(largest, by = c("speaker", "session")) %>%
  group_by(speaker) %>%
  summarise(k = sum(ge), n = n(), percent = 100 * mean(ge))
