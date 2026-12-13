# examples/fit_mirt.R
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Fit the multiple-group 2PL model implied by TDC's mirt syntax.
#
# Data: the simulated responses behind the quick-start example (three groups,
# N = 250, 20% DIF, replication 1), with the TDC constraints for that
# replication in examples/tdc_output/. See examples/README.md.
#
# Run from the repository folder:
#   Rscript examples/fit_mirt.R
#
# Needs the R package mirt (install.packages("mirt")).

library(mirt)

syntax_file <- "examples/tdc_output/Estimated_MIRT_constraints_example.txt"
data_file   <- "examples/data/responses_Three_250_20_Replication1.csv"
truth_file  <- "examples/data/true_parameters_Three_250_20_Replication1.csv"
means_file  <- "examples/data/true_group_means_Three_250_20_Replication1.csv"

# ---- Data -------------------------------------------------------------------
# One row per person: group (1, ..., S; group 1 is the reference group) and the
# 0/1 responses, with items in the same order as the rows of the probability
# file given to TDC.
dat       <- read.csv(data_file)
group     <- dat$group
responses <- dat[, grepl("^Item", names(dat))]
S <- max(group)
J <- ncol(responses)
cat(sprintf("%d persons, %d items, %d groups (sizes %s)\n\n", nrow(responses), J, S,
            paste(table(group), collapse = ", ")))

# ---- Model syntax from TDC --------------------------------------------------
syntax <- paste(readLines(syntax_file), collapse = "\n")
cat("TDC mirt syntax:\n", syntax, "\n\n", sep = "")
model <- mirt.model(syntax)

# ---- Fit --------------------------------------------------------------------
# The group numbers in the syntax (CONSTRAINB[1, 2, 3], FREE [2, 3]) must match
# the levels of the group factor exactly; mirt silently ignores names it does
# not recognise. All constraints and the latent scale come from the syntax, so
# do not also pass an 'invariance' argument. mirt's default limit is 500 EM
# cycles; 2,000 matches the difnet R package.
fit <- multipleGroup(responses, model = model,
                     group = factor(group, levels = seq_len(S)),
                     technical = list(NCYCLES = 2000), verbose = FALSE)

if (!extract.mirt(fit, "converged"))
  warning("mirt did not converge; raise NCYCLES and refit.")
cat(sprintf("Converged: %s (%d EM cycles); log-likelihood %.3f\n\n",
            extract.mirt(fit, "converged"), extract.mirt(fit, "iterations"),
            extract.mirt(fit, "logLik")))

# ---- Item parameters by group -----------------------------------------------
# mirt uses logit P = a1 * theta + d. The manuscript and the Stan example use
# logit P = a * theta - b, so b = -d.
co <- coef(fit, simplify = TRUE)
groups <- as.character(seq_len(S))
a_hat <- sapply(groups, function(g) co[[g]]$items[, "a1"])   # J x S
b_hat <- sapply(groups, function(g) -co[[g]]$items[, "d"])   # J x S
dimnames(a_hat) <- dimnames(b_hat) <- list(paste0("Item", seq_len(J)), paste0("Group", seq_len(S)))

cat("Slopes a (equal values in a row are shared by TDC's constraints):\n")
print(round(a_hat, 3))
cat("\nIntercepts b (logit P = a * theta - b):\n")
print(round(b_hat, 3))

# ---- Latent scale -----------------------------------------------------------
# Group 1 is fixed at mean 0 and variance 1; the other means are estimated and
# their variances are fixed at 1.
mu_hat <- sapply(groups, function(g) unname(co[[g]]$means[1]))
names(mu_hat) <- paste0("Group", seq_len(S))
cat("\nGroup means (Group 1 fixed at 0):\n")
print(round(mu_hat, 3))

# ---- Recovery of the generating values --------------------------------------
truth <- read.csv(truth_file)            # item, group, a, b (logit P = a*theta - b)
true_means <- read.csv(means_file)       # group, theta_mean (mean of true thetas)
a_true <- matrix(truth$a[order(truth$group, truth$item)], J, S)
b_true <- matrix(truth$b[order(truth$group, truth$item)], J, S)
rmse <- function(x, y) sqrt(mean((x - y)^2))
cat(sprintf("\nRecovery: RMSE(a) = %.3f, RMSE(b) = %.3f\n", rmse(a_hat, a_true), rmse(b_hat, b_true)))
# The data were generated with group means 0, 1, -1 and SD 1. Compare the
# estimated means with the true thetas' group means, shifted so group 1 is 0.
true_mu <- true_means$theta_mean[order(true_means$group)]
cat("Group means, estimated vs true (both relative to group 1):\n")
print(round(rbind(estimated = mu_hat, true = true_mu - true_mu[1]), 3))

# ---- Person scores ------------------------------------------------------------
theta_hat <- fscores(fit, method = "EAP")
cat(sprintf("\nEAP scores: %d persons; first five: %s\n", nrow(theta_hat),
            paste(round(theta_hat[1:5, 1], 3), collapse = ", ")))
