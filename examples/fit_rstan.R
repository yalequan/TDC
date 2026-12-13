# examples/fit_rstan.R
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Fit the multiple-group 2PL model with TDC's Stan constraint matrices in rstan.
#
# Data: the simulated responses behind the quick-start example (three groups,
# N = 250, 20% DIF, replication 1), with the TDC constraints for that
# replication in examples/tdc_output/. See examples/README.md.
#
# Run from the repository folder:
#   Rscript examples/fit_rstan.R
#
# Needs the R package rstan (version 2.26 or later) and a C++ toolchain; see
# https://github.com/stan-dev/rstan/wiki. The sampler settings and priors are
# those used for the manuscript's Bayesian results; with 4 cores this takes a
# few minutes.

library(rstan)
rstan_options(auto_write = TRUE)

stan_file  <- "examples/tdc_partial_invariance.stan"
a_file     <- "examples/tdc_output/Estimated_Stan_a_constraints_example.csv"
b_file     <- "examples/tdc_output/Estimated_Stan_b_constraints_example.csv"
data_file  <- "examples/data/responses_Three_250_20_Replication1.csv"
truth_file <- "examples/data/true_parameters_Three_250_20_Replication1.csv"
means_file <- "examples/data/true_group_means_Three_250_20_Replication1.csv"

# ---- Data -------------------------------------------------------------------
# One row per person: group (1, ..., S; group 1 is the reference group) and the
# 0/1 responses (NA allowed), items in the same order as the rows of the
# probability file given to TDC.
dat       <- read.csv(data_file)
group     <- as.integer(dat$group)
responses <- as.matrix(dat[, grepl("^Item", names(dat))])
N <- nrow(responses)
J <- ncol(responses)

# ---- TDC constraint matrices ------------------------------------------------
# J x S matrices, one row per item and one column per group. Within an item,
# groups with the same positive number share one parameter; 0 means the group
# has its own parameter for that item.
a_con <- as.matrix(read.csv(a_file, row.names = 1))
b_con <- as.matrix(read.csv(b_file, row.names = 1))
S <- ncol(a_con)
stopifnot(nrow(a_con) == J, identical(dim(a_con), dim(b_con)), max(group) == S)
cat("Slope constraints:\n");     print(a_con)
cat("\nIntercept constraints:\n"); print(b_con)

# Map each item-group cell to a Stan parameter. Cells are numbered column-major
# over the J x S matrix: cell (g - 1) * J + j is item j in group g. Cells of the
# same item with the same positive number get one parameter; every other cell
# gets its own.
constraint_map <- function(m) {
  item <- rep(seq_len(nrow(m)), times = ncol(m))
  ids  <- as.vector(m)
  key  <- ifelse(ids > 0, paste0("item", item, ":id", ids), paste0("free:", seq_along(ids)))
  unique_keys <- unique(key)
  list(map = match(key, unique_keys), K = length(unique_keys))
}
a_map <- constraint_map(a_con)
b_map <- constraint_map(b_con)
cat(sprintf("\n%d distinct slopes and %d distinct intercepts for %d item-group cells\n",
            a_map$K, b_map$K, J * S))

# ---- Stan data (long format: one row per observed response) -------------------
obs    <- which(!is.na(responses), arr.ind = TRUE)
person <- as.integer(obs[, 1])
item   <- as.integer(obs[, 2])
stan_data <- list(
  N_obs        = nrow(obs),
  N_persons    = N,
  J            = J,
  G            = S,
  person       = person,
  cell         = (group[person] - 1L) * J + item,
  y            = as.integer(responses[obs]),
  person_group = group,                  # group 1 = reference: mean 0, SD 1
  K_a          = a_map$K,
  K_b          = b_map$K,
  a_map        = a_map$map,
  b_map        = b_map$map,
  compute_gq   = 0L,                     # 1 also stores y_rep and log_lik
  # Priors used for the manuscript: a ~ LogNormal(0, 0.5), b ~ Normal(0, 2),
  # mu[2:S] ~ Normal(0, 5)
  a_meanlog = 0, a_sdlog = 0.5,
  b_mean    = 0, b_sd    = 2,
  mu_sd     = 5
)

# ---- Sample (manuscript settings) ---------------------------------------------
fit <- stan(
  file    = stan_file,
  data    = stan_data,
  pars    = c("a", "b", "mu", "theta"),
  chains  = 4,
  iter    = 7000,
  warmup  = 2000,
  cores   = min(4L, parallel::detectCores()),
  seed    = 123,
  control = list(adapt_delta = 0.95, max_treedepth = 12),
  refresh = 1000
)

# ---- Convergence ----------------------------------------------------------------
s <- summary(fit, pars = c("a", "b", "mu"))$summary
s <- s[rownames(s) != "mu[1]", ]            # group 1 mean is fixed at 0
cat(sprintf("\nmax R-hat %.3f, min effective sample size %.0f, divergent transitions %d\n",
            max(s[, "Rhat"]), min(s[, "n_eff"]), get_num_divergent(fit)))
if (max(s[, "Rhat"]) > 1.01 || get_num_divergent(fit) > 0)
  warning("Check convergence: R-hat above 1.01 or divergent transitions.")

# ---- Posterior means ------------------------------------------------------------
draws  <- extract(fit, pars = c("a", "b", "mu", "theta"))
a_post <- apply(draws$a, c(2, 3), mean)      # J x S
b_post <- apply(draws$b, c(2, 3), mean)      # logit P = a * theta - b (mirt: d = -b)
mu_post <- colMeans(draws$mu)
dimnames(a_post) <- dimnames(b_post) <- list(paste0("Item", seq_len(J)), paste0("Group", seq_len(S)))
names(mu_post) <- paste0("Group", seq_len(S))

cat("\nSlopes a, posterior means (equal values in a row are shared):\n")
print(round(a_post, 3))
cat("\nIntercepts b, posterior means:\n")
print(round(b_post, 3))
cat("\nGroup means, posterior means (Group 1 fixed at 0):\n")
print(round(mu_post, 3))

# ---- Recovery of the generating values ------------------------------------------
truth <- read.csv(truth_file)
true_means <- read.csv(means_file)
a_true <- matrix(truth$a[order(truth$group, truth$item)], J, S)
b_true <- matrix(truth$b[order(truth$group, truth$item)], J, S)
rmse <- function(x, y) sqrt(mean((x - y)^2))
cat(sprintf("\nRecovery: RMSE(a) = %.3f, RMSE(b) = %.3f\n", rmse(a_post, a_true), rmse(b_post, b_true)))
true_mu <- true_means$theta_mean[order(true_means$group)]
cat("Group means, posterior vs true (both relative to group 1):\n")
print(round(rbind(posterior = mu_post, true = true_mu - true_mu[1]), 3))

theta_post <- colMeans(draws$theta)
cat(sprintf("\nPerson scores (posterior means): first five %s\n",
            paste(round(theta_post[1:5], 3), collapse = ", ")))
