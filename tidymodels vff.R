# Load packages
pacman::p_load(
  tidyverse, tidymodels, themis, broom, GGally, PerformanceAnalytics,
  car, caret, skimr, discrim, glmnet, kknn, naivebayes, kernlab,
  xgboost, gridExtra, rpart, future, ranger
)

# Load data
vff <- readRDS("data/vff_hjemmekampe.RDS") |> 
  select(-c(akk_egnemål, akk_point, hold01, ugedag, sommerferie,
            vinterferie, efterårsferie, år, helligdag_dummy)) |> 
  mutate_if(is.character, as.factor)

glimpse(vff)

# Train/test split (NO strata because regression)
set.seed(2026)

vff_split <- initial_split(vff, prop = 0.8)

vff_train <- training(vff_split)
vff_test  <- testing(vff_split)

# Cross validation
vff_folds <- vfold_cv(vff_train, v = 10)

# Recipe (predict tilskuere)
vff_recipe <-
  recipe(tilskuere ~ ., data = vff_train) |> 
  step_novel(all_nominal_predictors()) |> 
  step_dummy(all_nominal_predictors(), one_hot = TRUE) |> 
  step_zv(all_predictors()) |> 
  step_normalize(all_numeric_predictors())

# Models (REGRESSION)

decision_tree_spec <- 
  decision_tree(tree_depth = tune(),
                min_n = tune(),
                cost_complexity = tune()) |> 
  set_engine("rpart") |> 
  set_mode("regression")

linear_reg_spec <-
  linear_reg(penalty = tune(), mixture = tune()) |>
  set_engine("glmnet")

knn_spec <-
  nearest_neighbor(neighbors = tune(),
                   weight_func = tune(),
                   dist_power = tune()) |>
  set_engine("kknn") |>
  set_mode("regression")

rand_forest_spec <-
  rand_forest(mtry = tune(),
              min_n = tune(),
              trees = 500) |> 
  set_engine("ranger") |> 
  set_mode("regression")

svm_rbf_spec <- 
  svm_rbf(cost = tune(), rbf_sigma = tune()) |> 
  set_engine("kernlab") |> 
  set_mode("regression")

xgboost_spec <-
  boost_tree(trees = tune(),
             mtry = tune(),
             learn_rate = tune()) |> 
  set_engine("xgboost") |> 
  set_mode("regression")

# Workflow set
vff_workflow_set <- 
  workflow_set(
    preproc = list(rec = vff_recipe),
    models = list(
      decision_tree = decision_tree_spec,
      linear_reg = linear_reg_spec,
      knn = knn_spec,
      rand_forest = rand_forest_spec,
      svm_rbf = svm_rbf_spec,
      xgboost = xgboost_spec
    )
  )

# Metrics for regression
vff_metrics <- metric_set(rmse, rsq, mae)

# Grid control
grid_ctrl <- control_grid(
  verbose = TRUE,
  save_pred = TRUE,
  parallel_over = "everything",
  save_workflow = TRUE
)

# Parallel computing
plan(multisession)

# Tune models
vff_grid_results <-
  vff_workflow_set %>%
  workflow_map(
    resamples = vff_folds,
    grid = 7,
    control = grid_ctrl,
    metrics = vff_metrics,
    seed = 2026
  )

plan(sequential)

# Compare models
vff_grid_results %>%
  rank_results(select_best = TRUE) %>%
  filter(.metric == "rmse") %>%
  arrange(mean)

# Plot results
autoplot(vff_grid_results, select_best = TRUE)

# Example: choose best random forest model
best_results <- vff_grid_results |> 
  extract_workflow_set_result("rec_rand_forest") |> 
  select_best(metric = "rmse")

# Finalize workflow
final_wf <- vff_grid_results |> 
  extract_workflow("rec_rand_forest") |> 
  finalize_workflow(best_results)

# Final evaluation on test data
vff_last_fit <- final_wf |> 
  last_fit(vff_split, metrics = vff_metrics)

collect_metrics(vff_last_fit)

# Predictions
test_preds <- vff_last_fit |> 
  collect_predictions()

test_preds


# Flere maskinlæringsmodeller blev sammenlignet ved hjælp af 10-fold cross validation. 
# SVM med RBF-kernel opnåede den laveste RMSE og var derfor den bedste model i træningsfasen. 
# Random Forest blev efterfølgende evalueret på testdatasættet og opnåede en RMSE på ca. 1338 og en R² på 0.368. 
# Resultaterne viser, at modellen kan forklare en del af variationen i tilskuertallet, 
# men at der stadig er betydelig usikkerhed i forudsigelserne.
