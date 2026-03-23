
#!/bin/bash
#SBATCH --nodes=1 [1]
#SBATCH --cpus-per-task=1 [1]
#SBATCH --mem-per-cpu=1G [256M]
#SBATCH --time=3:00:00 [1:00:00]
#SBATCH --account=def-detal9



# Package

# remotes::install_github("tlverse/sl3")
#install.packages("ranger")
#install.packages("nnls")
#install.packages("data.table")
#install.packages("truncnorm")

library(sl3)
library(ranger)
library(nnls)
library(data.table)
library(truncnorm)

fit_sl3 = function(X, Y, family) {
  X = as.data.frame(X)
  task = make_sl3_Task(
    data = data.table(X, Y = Y),
    covariates = colnames(X),
    outcome = "Y",
    outcome_type = family
  )
  
  Lr_mean = Lrnr_mean$new()
  Lr_glm  = Lrnr_glm$new()
  Lr_gam  = Lrnr_gam$new()
  Lr_rf   = Lrnr_ranger$new()
  
  stack = Stack$new(Lr_mean, Lr_glm, Lr_gam, Lr_rf)
  metalearner = Lrnr_nnls$new()
  sl = Lrnr_sl$new(learners = stack, metalearner = metalearner)
  
  sl$train(task)
}

predict_sl3 = function(model, newX) {
  task = make_sl3_Task(data.table(newX), covariates = colnames(newX))
  as.numeric(model$predict(task))
}

run_obj3_OneTime = function(nrep,
                               folds,
                               sample_sizes,
                               output_dir,
                               psi,
                               binary_outcome,
                               seed,
                               scenarios) {
  
  expit = plogis
  V = folds
  
  if (!dir.exists(output_dir)) dir.create(output_dir, recursive = TRUE)
  
  for (scenario in scenarios) {
    for (n in sample_sizes) {
      
      est.DRATS = est.dWols = est.RQL = matrix(NA, nrep, 2)
      var.DRATS = array(NA, dim = c(2, 2, nrep))
      cover.DRATS = matrix(NA, nrep, 2)
      
      for (j in 1:nrep) {
        
        set.seed(seed)
        
        # Génération des variables
        Z1 = rtruncnorm(n, a = -2, b = 2)
        Z2 = rtruncnorm(n, a = -2, b = 2)
        Z3 = rtruncnorm(n, a = -2, b = 2)
        Z4 = rtruncnorm(n, a = -2, b = 2)
        
        # Transformation
        X1 = exp(Z1 / 2)
        X2 = (Z2 + 3) / (Z1 + 3)
        X3 = (Z3 + 3)^3 / 16
        X4 = log(Z4 + 2)
        
        X1 = (X1 - mean(X1)) / sd(X1)
        X2 = (X2 - mean(X2)) / sd(X2)
        X3 = (X3 - mean(X3)) / sd(X3)
        X4 = (X4 - mean(X4)) / sd(X4)
        
        # Génération de A et Y selon scénario
        if (scenario == "both_models_correct") {
          pi = expit(-1 + log(1.75)*Z1 + log(1.75)*Z2 + log(1.75)*Z3 + log(1.75)*Z4)
          A = rbinom(n, 1, pi)
          mu = 120 + 6*A + 3*Z1 + 3*Z2 + 3*Z3 + 3*Z4 - 3*A*Z1
          
        } else if (scenario == "treatment_complex") {
          pi = expit(-1 + log(1.75)*X1 + log(1.75)*X2 + log(1.75)*X3 + log(1.75)*X4)
          A = rbinom(n, 1, pi)
          mu = 120 + 6*A + 3*Z1 + 3*Z2 + 3*Z3 + 3*Z4 - 3*A*Z1
          
        } else if (scenario == "outcome_complex") {
          pi = expit(-1 + log(1.75)*Z1 + log(1.75)*Z2 + log(1.75)*Z3 + log(1.75)*Z4)
          A = rbinom(n, 1, pi)
          mu = 120 + 6*A + 3*X1 + 3*X2 + 3*X3 + 3*X4 - 3*A*Z1
          
        } else if (scenario == "both_models_complex") {
          pi = expit(-1 + log(1.75)*X1 + log(1.75)*X2 + log(1.75)*X3 + log(1.75)*X4)
          A = rbinom(n, 1, pi)
          mu = 120 + 6*A + 3*X1 + 3*X2 + 3*X3 + 3*X4 - 3*A*Z1
        }
        
        Y = if (binary_outcome) {
          rbinom(n, 1, expit((mu - 300) / 100))
        } else {
          mu + rnorm(n, 0, sd = 6)
        }
        
        H = data.frame(Z1 = Z1, Z2 = Z2, Z3 = Z3, Z4 = Z4)
        dat = data.frame(Y = Y, A = A, Z1 = Z1, Z2 = Z2, Z3 = Z3, Z4 = Z4)
        
        
        # V-fold cross-fitting
        
        s = sample(rep(1:V, length.out = n))
        
        # P(A=1|H)
        ps = rep(NA, n)
        
        for (v in 1:V) {
          train_idx = which( s != v)
          valid_idx = which( s == v)
          
          psmod = fit_sl3(
            X = H[train_idx, , drop = FALSE],
            Y = A[train_idx],
            family = "binomial"
          )
          
          ps[valid_idx] = predict_sl3(psmod, H[valid_idx, , drop = FALSE])
        }
        
        lambda = ps * (1 - ps)
        
        # E[Y|A,H]
        family_outcome = if (binary_outcome) "binomial" else "continuous"
        m1 = rep(NA, n)
        m0 = rep(NA, n)
        
        for (v in 1:V) {
          train_idx = which( s != v)
          valid_idx = which( s == v)
          
          my = fit_sl3(
            X = data.frame(A = A[train_idx], H[train_idx, , drop = FALSE]),
            Y = Y[train_idx],
            family = family_outcome
          )
          
          m1[valid_idx] = predict_sl3(my, data.frame(A = 1, H[valid_idx, , drop = FALSE]))
          m0[valid_idx] = predict_sl3(my, data.frame(A = 0, H[valid_idx, , drop = FALSE]))
        }
        
        
        # DRATS
        
        t1 = matrix(0, 2, 2)
        t2 = matrix(0, 2, n)
        Z = cbind(1, Z1)
        
        for (i in 1:n) {
          t1 = t1 + 1^2*t(Z[i,, drop = FALSE])%*%Z[i,, drop = FALSE]*lambda[i]/n;
          t2[,i] = (1*t(Z[i,,drop = FALSE])*lambda[i]*(A[i]/ps[i]*(Y[i] - m1[i]) + m1[i])
                    - (1*t(Z[i,,drop = FALSE])*lambda[i]*((1 - A[i])/(1 - ps[i])*(Y[i] - m0[i]) + m0[i])))
        }
        
        est_fold = matrix(NA, nrow = 2, ncol = V)
        
        for (v in 1:V) {
          I_v = which( s == v)
          est_fold[, v] = solve(t1) %*% rowMeans(t2[, I_v, drop = FALSE])
        }
        
        est.DRATS[j, ] = as.numeric(rowMeans(est_fold))
        
        var.ee = var(t(solve(t1) %*% t2)) / n
        var.DRATS[, , j] = var.ee
        
        for (k in 1:2) {
          cover.DRATS[j, k] =
            est.DRATS[j, k] - 1.96 * sqrt(var.ee[k, k]) < psi[k] &&
            est.DRATS[j, k] + 1.96 * sqrt(var.ee[k, k]) > psi[k]
        }
        
        
        # dWOLS
        
        w.SL3 = abs(A - ps)
        lm.SL3 = lm(Y ~ Z1 + Z2 + Z3 + Z4 + A + A:Z1,
                    weights = w.SL3, data = dat)
        est.dWols[j, ] = lm.SL3$coef[c("A", "Z1:A")]
        
        
        # RQL
        
        mu.y.h = rep(NA, n)
        
        for (v in 1:V) {
          train_idx = which( s != v)
          valid_idx = which( s == v)
          
          myH = fit_sl3(
            X = H[train_idx, , drop = FALSE],
            Y = Y[train_idx],
            family = family_outcome
          )
          
          mu.y.h[valid_idx] = predict_sl3(myH, H[valid_idx, , drop = FALSE])
        }
        
        Y.tilde = Y - mu.y.h
        A.tilde = A - ps
        Z1.tilde = as.numeric(Z1) * as.numeric(A.tilde)
        
        lm.RQL = lm(Y.tilde ~ A.tilde + Z1.tilde)
        est.RQL[j, ] = lm.RQL$coef[c("A.tilde", "Z1.tilde")]
        
        if (j %% 50 == 0 || j == nrep) {
          print(data.frame(
            scenario = scenario,
            n = n,
            rep = j,
            perc = j / nrep * 100,
            time = Sys.time()
          ))
          
          current_rep = j
          
          
          file.name = file.path(
            output_dir,
            paste0(
              "Obj3_OneTime_", scenario, "_n", n,
              if (binary_outcome) "_binary" else "_continuous",
              ".RData"
            )
          )
          
          save(est.DRATS, var.DRATS, cover.DRATS,
               est.dWols, est.RQL, current_rep,
               file = file.name)
        }
 
       
      }

    }
  }
}

# Run
output_dir = "C:/Users/kossi/Dropbox/RS_hormonotherapie/Objectif2/Rcodes_Objectif2/DML_estimation_ATS/DML_Github/OneTime/Obj3"

run_obj3_OneTime(
  nrep = 1000,
  folds = 5,
  sample_sizes = c(500, 1000, 5000),
  scenarios = c("both_models_correct", "treatment_complex", "outcome_complex", "both_models_complex"),
  output_dir = output_dir,
  binary_outcome = FALSE,
  psi = c(6, -3),
  seed = 9224235
)