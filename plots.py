import numpy as np
import matplotlib.pyplot as plt

def plot_sampling(X_all, y_one, mu_true, mu_obs, sigma_obs, title_suffix=""):
    plt.figure()
    plt.scatter(X_all, y_one, s=6, alpha=0.35, label="one GP draw (observed y)")
    plt.plot(X_all, mu_true, linewidth=2.0, label="true mean")
    plt.plot(X_all, mu_obs, linewidth=2.0, label="empirical mean (mu_obs)")
    plt.fill_between(X_all, mu_obs - 2*sigma_obs, mu_obs + 2*sigma_obs, alpha=0.15, label="mu_obs ±2*sqrt(diag(K_obs))")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Sampling + empirical stats" + title_suffix)
    plt.legend()
    plt.tight_layout()
    plt.show()

def plot_cov_diag(X_all, sigma_obs, title_suffix=""):
    plt.figure()
    plt.plot(X_all, sigma_obs, linewidth=2.0)
    plt.xlabel("x")
    plt.ylabel("sqrt(diag(K_obs))")
    plt.title("Empirical std from sample covariance" + title_suffix)
    plt.tight_layout()
    plt.show()

def plot_prediction(x_cond, y_cond, x_pred, mu_true_post, mu_nkgpr, var_nkgpr, mu_base, var_base, title_suffix=""):
    plt.figure()
    plt.scatter(x_cond, y_cond, s=24, alpha=0.8, label="conditioning observations")
    # true posterior mean
    plt.plot(x_pred, mu_true_post, linewidth=2.5, label="true GP posterior mean")

    sd_n = np.sqrt(np.clip(var_nkgpr, 0.0, np.inf))
    plt.plot(x_pred, mu_nkgpr, linewidth=2.0, label="NKGPR mean")
    plt.fill_between(x_pred, mu_nkgpr-2*sd_n, mu_nkgpr+2*sd_n, alpha=0.15, label="NKGPR ±2σ")

    sd_b = np.sqrt(np.clip(var_base, 0.0, np.inf))
    plt.plot(x_pred, mu_base, linewidth=2.0, label="Baseline (0-mean RBF + K_obs noise) mean")
    plt.fill_between(x_pred, mu_base-2*sd_b, mu_base+2*sd_b, alpha=0.12, label="Baseline ±2σ")

    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Posterior predictions (full range)" + title_suffix)
    plt.legend()
    plt.tight_layout()
    plt.show()
