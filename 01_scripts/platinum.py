"""Functions of notebook 08: platinum response and overall survival.

The clinical endpoints are reconstructed from the GDC records with rules fixed
before looking at their association with HRD. Times are in days from diagnosis.
HRD predictions come only from patients the models did not see: out-of-fold
predictions for the training patients, test predictions for the test patients.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.ticker import ScalarFormatter
from scipy import stats
import statsmodels.api as sm
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.duration.survfunc import SurvfuncRight, survdiff

from utils_figures import HRD_COLOURS

PFI_CUTOFF = 183            # 6 months, historical convention for the platinum-free interval
FIRST_LINE_WINDOW = 120     # first platinum must start within 120 days of diagnosis
REGIMEN_WINDOW = 90         # platinum records starting within 90 days of the first one = same regimen


# ---------------------------------------------------------------------------
# Platinum-free interval
# ---------------------------------------------------------------------------

def first_line_platinum(treatments, first_window=FIRST_LINE_WINDOW, regimen_window=REGIMEN_WINDOW):
    """Start and end of the first-line platinum regimen of each patient.

    First line = the first platinum record, if it starts within first_window
    days of diagnosis. Its end is the latest end of the platinum records that
    start within regimen_window days of it (the cycles of the same regimen).
    """
    platinum = treatments[treatments["therapeutic_agents"].str.contains("platin", case=False, na=False)]
    platinum = platinum.dropna(subset=["treatment_start"])
    first = platinum.groupby("patient_id")["treatment_start"].min().rename("platinum_start")
    platinum = platinum.join(first, on="patient_id")
    regimen = platinum[platinum["treatment_start"] <= platinum["platinum_start"] + regimen_window]
    table = pd.concat([first, regimen.groupby("patient_id")["treatment_end"].max().rename("platinum_end")],
                      axis=1)
    return table[table["platinum_start"] <= first_window]


def first_event_after(followup, start, event_columns=("days_to_recurrence", "days_to_progression")):
    """First recurrence or progression after the start of platinum, per patient.

    Each date is compared with the start of platinum before taking the minimum, so an
    earlier recurrence does not hide a later progression of the same record.
    """
    events = followup.melt(id_vars="patient_id", value_vars=list(event_columns), value_name="event")
    events = events.join(start, on="patient_id")
    events = events[events["event"] > events["platinum_start"]]
    return events.groupby("patient_id")["event"].min()


def platinum_response(treatments, followup, last_contact, patients,
                      event_columns=("days_to_recurrence", "days_to_progression"),
                      first_window=FIRST_LINE_WINDOW, regimen_window=REGIMEN_WINDOW):
    """Platinum-sensitive (1) / resistant (0) label with the reason of each decision.

    - event before the end of platinum or within 6 months of it: resistant;
    - event 6 months or more after the end: sensitive;
    - no event and followed 6 months or more after the end: sensitive;
    - no event and followed less than 6 months: not classifiable (censored too early);
    - no first-line platinum with a known end: not classifiable.

    event_columns : ("days_to_recurrence",) alone ignores progressions (sensitivity analysis).
    """
    regimen = first_line_platinum(treatments, first_window, regimen_window)
    table = regimen.reindex(patients)
    table["event"] = first_event_after(followup, regimen["platinum_start"], event_columns).reindex(patients)
    table["last_contact"] = last_contact.reindex(patients)
    table["pfi_days"] = table["event"] - table["platinum_end"]
    followed = table["last_contact"] - table["platinum_end"]

    reason = pd.Series("no first-line platinum end", index=table.index)
    has_end = table["platinum_end"].notna()
    reason[has_end & (table["pfi_days"] < PFI_CUTOFF)] = "event < 6 months"
    reason[has_end & (table["pfi_days"] >= PFI_CUTOFF)] = "event ≥ 6 months"
    reason[has_end & table["event"].isna() & (followed >= PFI_CUTOFF)] = "no event, followed ≥ 6 months"
    reason[has_end & table["event"].isna() & ~(followed >= PFI_CUTOFF)] = "no event, followed < 6 months"
    table["reason"] = reason

    label = {"event < 6 months": 0, "event ≥ 6 months": 1, "no event, followed ≥ 6 months": 1}
    table["platinum_sensitive"] = reason.map(label)
    return table


# ---------------------------------------------------------------------------
# Overall survival
# ---------------------------------------------------------------------------

def read_gdc_clinical(raw_dir):
    """Vital status, days to death and last follow-up from the GDC clinical.tsv.

    The file has one row per patient and treatment: values are collapsed per patient.
    """
    path = next(Path(raw_dir).glob("clinical.project-tcga-ov.*/clinical.tsv"))
    clinical = pd.read_csv(path, sep="\t", na_values="'--", low_memory=False)
    columns = {"cases.submitter_id": "patient_id", "demographic.vital_status": "vital_status",
               "demographic.days_to_death": "days_to_death",
               "diagnoses.days_to_last_follow_up": "days_to_last_follow_up"}
    clinical = clinical[list(columns)].rename(columns=columns)
    return clinical.groupby("patient_id").agg(
        vital_status=("vital_status", "first"),
        days_to_death=("days_to_death", "max"),
        days_to_last_follow_up=("days_to_last_follow_up", "max"))


def read_residual_disease(raw_dir):
    """Largest residual tumour after surgery, from the GDC pathology_detail.tsv."""
    path = next(Path(raw_dir).glob("clinical.project-tcga-ov.*/pathology_detail.tsv"))
    pathology = pd.read_csv(path, sep="\t", na_values="'--", low_memory=False)
    residual = pathology.groupby("cases.submitter_id")["pathology_details.residual_tumor_measurement"].first()
    return residual.rename("residual_disease").rename_axis("patient_id")


def export_clinical_outcomes(raw_dir, patients, path):
    """Survival and residual disease of the cohort in one small table for notebook 08.

    The raw GDC files are not in the main branch; this table (one row per patient,
    same open-access data) is, so the notebook runs without them.
    """
    table = read_gdc_clinical(raw_dir).join(read_residual_disease(raw_dir), how="outer")
    table = table.reindex(patients).rename_axis("patient_id")
    table.to_csv(path)
    return table


def overall_survival(clinical, followup, patients):
    """Time (days from diagnosis) and event (1 = death) for each patient.

    Alive patients are censored at their last contact, from clinical.tsv or the
    follow-up records, whichever is later.
    """
    last = pd.concat([clinical["days_to_last_follow_up"],
                      followup.groupby("patient_id")["days_to_followup"].max()], axis=1).max(axis=1)
    table = clinical.reindex(patients)
    table["os_event"] = (table["vital_status"] == "Dead").astype(int)
    table["os_days"] = np.where(table["os_event"] == 1, table["days_to_death"], last.reindex(patients))
    table.loc[table["vital_status"].isna(), "os_event"] = np.nan
    return table[["os_days", "os_event"]]


# ---------------------------------------------------------------------------
# Association tests
# ---------------------------------------------------------------------------

def fisher_table(group, outcome):
    """2 x 2 table, odds ratio with its 95 % CI (Woolf) and Fisher's exact p-value.

    group and outcome are 0/1. The odds ratio is the odds of outcome = 1 in
    group = 1 divided by the odds in group = 0. A 0.5 correction is added to
    every cell for the CI when a cell is empty.
    """
    table = pd.crosstab(group, outcome).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
    cells = np.array([[table.loc[1, 1], table.loc[1, 0]],
                      [table.loc[0, 1], table.loc[0, 0]]], dtype=float)
    _, p = stats.fisher_exact(cells)
    if (cells == 0).any():
        cells += 0.5
    log_or = np.log(cells[0, 0] * cells[1, 1] / (cells[0, 1] * cells[1, 0]))
    se = np.sqrt((1 / cells).sum())
    return table, {"odds_ratio": np.exp(log_or), "ci_low": np.exp(log_or - 1.96 * se),
                   "ci_high": np.exp(log_or + 1.96 * se), "p_value": p}


def adjusted_logit(outcome, design):
    """Logistic regression of outcome on the columns of design; odds ratios with 95 % CI."""
    data = pd.concat([outcome.rename("outcome"), design], axis=1).dropna()
    fit = sm.Logit(data["outcome"], sm.add_constant(data[design.columns])).fit(disp=False)
    ci = fit.conf_int()
    return pd.DataFrame({"odds_ratio": np.exp(fit.params), "ci_low": np.exp(ci[0]),
                         "ci_high": np.exp(ci[1]), "p_value": fit.pvalues}).drop("const"), int(fit.nobs)


def compare_odds_ratios(status_a, status_b, outcome, n_boot=2000, random_state=42):
    """Ratio of two odds ratios measured on the same patients, with a paired bootstrap CI.

    A ratio of 1 means that both statuses are equally associated with the outcome.
    Two overlapping confidence intervals do not answer this question: the patients
    are the same, so the two odds ratios are correlated. 0.5 is added to every cell.
    """
    data = np.column_stack([status_a, status_b, outcome]).astype(int)

    def log_or(status, y):
        cells = np.bincount(2 * status + y, minlength=4) + 0.5      # 00, 01, 10, 11
        return np.log(cells[3] * cells[0] / (cells[2] * cells[1]))

    rng = np.random.default_rng(random_state)
    draws = []
    for _ in range(n_boot):
        sample = data[rng.integers(0, len(data), len(data))]
        draws.append(log_or(sample[:, 0], sample[:, 2]) - log_or(sample[:, 1], sample[:, 2]))
    low, high = np.quantile(draws, [0.025, 0.975])
    estimate = log_or(data[:, 0], data[:, 2]) - log_or(data[:, 1], data[:, 2])
    return {"ratio_of_or": np.exp(estimate), "ci_low": np.exp(low), "ci_high": np.exp(high)}


def cox_model(time, event, design, strata=None):
    """Cox proportional hazards model; hazard ratios with 95 % CI.

    strata : optional groups with their own baseline hazard, for a covariate that
    does not respect the proportional hazards assumption.
    """
    data = pd.concat([time.rename("time"), event.rename("event"), design], axis=1)
    if strata is not None:
        data["strata"] = strata
    data = data.dropna()
    groups = data["strata"] if strata is not None else None
    fit = PHReg(data["time"], data[design.columns], status=data["event"], strata=groups).fit()
    ci = fit.conf_int()
    return pd.DataFrame({"hazard_ratio": np.exp(fit.params), "ci_low": np.exp(ci[:, 0]),
                         "ci_high": np.exp(ci[:, 1]), "p_value": fit.pvalues},
                        index=design.columns), len(data)


def proportional_hazards_test(time, event, design):
    """Grambsch-Therneau test of the proportional hazards assumption, per covariate.

    If a hazard ratio is constant, the Schoenfeld residuals do not change with time.
    A small p-value means that the effect of the covariate changes during follow-up.
    """
    data = pd.concat([time.rename("time"), event.rename("event"), design], axis=1).dropna()
    data = data.sort_values("time")
    fit = PHReg(data["time"].to_numpy(), data[design.columns].to_numpy(),
                status=data["event"].to_numpy()).fit()
    dead = data["event"].to_numpy() == 1
    residuals = fit.schoenfeld_residuals[dead]
    ranks = stats.rankdata(data["time"])[dead]
    ranks = ranks - ranks.mean()
    covariance = fit.cov_params()
    n_events = dead.sum()
    slope = ranks @ (n_events * residuals @ covariance)
    chi2 = slope ** 2 / (n_events * np.diag(covariance) * (ranks ** 2).sum())
    return pd.DataFrame({"chi2": chi2, "p_value": stats.chi2.sf(chi2, 1)}, index=design.columns)


def logrank(time, event, group):
    """Log-rank test between the groups; returns the chi-square statistic and p-value."""
    data = pd.concat([time, event, group], axis=1).dropna()
    return survdiff(data.iloc[:, 0], data.iloc[:, 1], data.iloc[:, 2])


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_kaplan_meier(ax, time, event, group, title):
    """Kaplan-Meier curves of HRD-positive (1) and HRD-negative (0) patients, in years.

    The number of patients still at risk is written under the curves.
    """
    data = pd.concat([time.rename("time"), event.rename("event"), group.rename("group")], axis=1).dropna()
    for value, label in [(1, "HRD-positive"), (0, "HRD-negative")]:
        subset = data[data["group"] == value]
        km = SurvfuncRight(subset["time"] / 365.25, subset["event"])
        ax.step(np.r_[0, km.surv_times], np.r_[1, km.surv_prob], where="post",
                color=HRD_COLOURS[label], label=f"{label} (n = {len(subset)})")
    chi2, p = logrank(data["time"], data["event"], data["group"])
    ax.set(xlabel="Years from diagnosis", ylabel="Overall survival", ylim=(0, 1.02),
           title=f"{title}\nlog-rank p = {p:.3g}")
    ax.legend(frameon=False, fontsize=9)

    years = np.arange(0, data["time"].max() / 365.25, 2).astype(int)
    ax.set_xticks(years)
    below = ax.get_xaxis_transform()      # x in years, y as a fraction of the axis height
    ax.text(0, -0.27, "Number at risk", transform=below, ha="left", fontsize=9, weight="bold")
    for value, label, y in [(1, "HRD-positive", -0.35), (0, "HRD-negative", -0.42)]:
        follow_up = data.loc[data["group"] == value, "time"] / 365.25
        for year in years:
            ax.text(year, y, (follow_up >= year).sum(), transform=below, ha="center", fontsize=9,
                    color=HRD_COLOURS[label])


def plot_sensitivity_bars(ax, percentages, p_values):
    """Share of platinum-sensitive patients in HRD-positive and HRD-negative patients.

    percentages : one row per HRD status, columns "HRD-positive" and "HRD-negative".
    p_values : Fisher's exact test of each status, shown as stars above the bars.
    """
    width = 0.38
    x = np.arange(len(percentages))
    for shift, label in [(-width / 2, "HRD-positive"), (width / 2, "HRD-negative")]:
        bars = ax.bar(x + shift, percentages[label], width, color=HRD_COLOURS[label], label=label)
        ax.bar_label(bars, fmt="%.0f %%", padding=2, fontsize=9)

    for i, status in enumerate(percentages.index):
        p = p_values[status]
        stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
        top = percentages.loc[status].max() + 8
        ax.plot([i - width / 2, i + width / 2], [top, top], color="black", linewidth=1)
        ax.text(i, top, stars, ha="center", va="bottom", fontsize=12)

    ax.set_xticks(x, percentages.index)
    ax.set(ylabel="Platinum-sensitive patients (%)", ylim=(0, 110), yticks=range(0, 101, 20))
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1, 1))


def plot_forest(ax, table, label_column, value="odds_ratio", reference=1):
    """Forest plot of ratios with their 95 % CI, log scale."""
    y = np.arange(len(table))[::-1]
    ax.errorbar(table[value], y, xerr=[table[value] - table["ci_low"], table["ci_high"] - table[value]],
                fmt="o", capsize=4, color="#79528E")
    ax.axvline(reference, linestyle="--", color="grey")
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(ScalarFormatter())
    ax.set_yticks(y, table[label_column])
    ax.set_xlabel(value.replace("_", " ").capitalize() + " (95 % CI, log scale)")
