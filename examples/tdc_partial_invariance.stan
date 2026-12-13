// partial_invariance.stan
//
// Multiple-group 2PL IRT model under partial measurement invariance, as in
// Quan & Wang (2026, Psychological Methods, Eq. 1 and Eqs. 6-7):
//
//   logit P(y_ij = 1) = a[j, g] * theta_i - b[j, g],   g = group of person i
//
// a is the slope and b the intercept. Item-group cells that TDC places in the
// same invariant cluster share one parameter; all other cells are free.
//
// Latent scale: theta_i = mu[g] + theta_raw_i with theta_raw ~ N(0, 1), so
// every group SD is fixed at 1. Group 1 is the reference group (mu[1] = 0);
// fit_irt() relabels groups so the requested reference group is group 1.
//
// Prior hyperparameters are data. fit_irt() defaults to the priors of the
// model used for the published Bayesian results:
//   a ~ LogNormal(0, 0.5), b ~ Normal(0, 2), mu[2:G] ~ Normal(0, 5).
//
// Data are in long format (one row per observed response), so missing
// responses are simply absent.

data {
  int<lower=1> N_obs;                                      // observed responses
  int<lower=1> N_persons;
  int<lower=1> J;                                          // items
  int<lower=2> G;                                          // groups
  array[N_obs] int<lower=1, upper=N_persons> person;       // person of response n
  array[N_obs] int<lower=1, upper=J * G> cell;             // (g - 1) * J + j
  array[N_obs] int<lower=0, upper=1> y;
  array[N_persons] int<lower=1, upper=G> person_group;     // group 1 = reference

  int<lower=1> K_a;                                        // distinct slope parameters
  int<lower=1> K_b;                                        // distinct intercept parameters
  array[J * G] int<lower=1, upper=K_a> a_map;              // cell -> slope parameter
  array[J * G] int<lower=1, upper=K_b> b_map;              // cell -> intercept parameter

  int<lower=0, upper=1> compute_gq;                        // 1 = store y_rep and log_lik

  // Prior hyperparameters
  real a_meanlog;                                          // a ~ LogNormal(a_meanlog, a_sdlog)
  real<lower=0> a_sdlog;
  real b_mean;                                             // b ~ Normal(b_mean, b_sd)
  real<lower=0> b_sd;
  real<lower=0> mu_sd;                                     // mu[2:G] ~ Normal(0, mu_sd)
}

parameters {
  vector<lower=0>[K_a] a_par;
  vector[K_b] b_par;
  vector[G - 1] mu_free;
  vector[N_persons] theta_raw;
}

transformed parameters {
  vector[G] mu = append_row(0, mu_free);
}

model {
  vector[J * G] a_cell = a_par[a_map];
  vector[J * G] b_cell = b_par[b_map];
  vector[N_persons] theta = mu[person_group] + theta_raw;

  a_par ~ lognormal(a_meanlog, a_sdlog);
  b_par ~ normal(b_mean, b_sd);
  mu_free ~ normal(0, mu_sd);
  theta_raw ~ std_normal();

  y ~ bernoulli_logit(a_cell[cell] .* theta[person] - b_cell[cell]);
}

generated quantities {
  matrix[J, G] a = to_matrix(a_par[a_map], J, G);
  matrix[J, G] b = to_matrix(b_par[b_map], J, G);
  vector[N_persons] theta = mu[person_group] + theta_raw;

  array[compute_gq ? N_obs : 0] int y_rep;
  vector[compute_gq ? N_obs : 0] log_lik;

  if (compute_gq) {
    vector[N_obs] eta = to_vector(a)[cell] .* theta[person] - to_vector(b)[cell];
    for (n in 1:N_obs) {
      y_rep[n]   = bernoulli_logit_rng(eta[n]);
      log_lik[n] = bernoulli_logit_lpmf(y[n] | eta[n]);
    }
  }
}
