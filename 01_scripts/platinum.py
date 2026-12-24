"""Functions of notebook 08: platinum response and overall survival.

The clinical endpoints are reconstructed from the GDC records with rules fixed
before looking at their association with HRD. Times are in days from diagnosis.
HRD predictions come only from patients the models did not see: out-of-fold
predictions for the training patients, test predictions for the test patients.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.duration.survfunc import SurvfuncRight, survdiff

from utils_figures import HRD_COLOURS, PALETTE

PFI_CUTOFF = 183            # 6 months, platinum-free interval (GCIG definition)
FIRST_LINE_WINDOW = 120     # first platinum must start within 120 days of diagnosis
REGIMEN_WINDOW = 90         # platinum records starting within 90 days of the first one = same regimen


# ---------------------------------------------------------------------------
# Platinum-free interval
# ---------------------------------------------------------------------------

def first_line_platinum(treatments):
    """Start and end of the first-line platinum regimen of each patient.

    First line = the first platinum record, if it starts within FIRST_LINE_WINDOW
    days of diagnosis. Its end is the latest end of the platinum records that
    start within REGIMEN_WINDOW days of it (the cycles of the same regimen).
    """
    platinum = treatments[treatments["therapeutic_agents"].str.contains("platin", case=False, na=False)]
    platinum = platinum.dropna(subset=["treatment_start"])
    first = platinum.groupby("patient_id")["treatment_start"].min().rename("platinum_start")
    platinum = platinum.join(first, on="patient_id")
    regimen = platinum[platinum["treatment_start"] <= platinum["platinum_start"] + REGIMEN_WINDOW]
    table = pd.concat([first, regimen.groupby("patient_id")["treatment_end"].max().rename("platinum_end")],
                      axis=1)
    return table[table["platinum_start"] <= FIRST_LINE_WINDOW]


def first_event_after(followup, start):
    """First recurrence or progression after the start of platinum, per patient."""
    events = followup[["patient_id"]].assign(
        event=followup[["days_to_recurrence", "days_to_progression"]].min(axis=1))
    events = events.join(start, on="patient_id")
    events = events[events["event"] > events["platinum_start"]]
    return events.groupby("patient_id")["event"].min()


def platinum_response(treatments, followup, last_contact, patients):
    """Platinum-sensitive (1) / resistant (0) label with the reason of each decision.

    - event before the end of platinum or within 6 months of it: resistant;
    - event 6 months or more after the end: sensitive;
    - no event and followed 6 months or more after the end: sensitive;
    - no event and followed less than 6 months: not classifiable (censored too early);
    - no first-line platinum with a known end: not classifiable.
    """
    regimen = first_line_platinum(treatments)
    table = regimen.reindex(patients)
    table["event"] = first_event_after(followup, regimen["platinum_start"]).reindex(patients)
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


def cox_model(time, event, design):
    """Cox proportional hazards model; hazard ratios with 95 % CI."""
    data = pd.concat([time.rename("time"), event.rename("event"), design], axis=1).dropna()
    fit = PHReg(data["time"], data[design.columns], status=data["event"]).fit()
    ci = fit.conf_int()
    return pd.DataFrame({"hazard_ratio": np.exp(fit.params), "ci_low": np.exp(ci[:, 0]),
                         "ci_high": np.exp(ci[:, 1]), "p_value": fit.pvalues},
                        index=design.columns), len(data)


def logrank(time, event, group):
    """Log-rank test between the groups; returns the chi-square statistic and p-value."""
    data = pd.concat([time, event, group], axis=1).dropna()
    return survdiff(data.iloc[:, 0], data.iloc[:, 1], data.iloc[:, 2])


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_kaplan_meier(ax, time, event, group, title):
    """Kaplan-Meier curves of HRD-positive (1) and HRD-negative (0) patients, in years."""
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


def plot_forest(ax, table, label_column, value="odds_ratio", reference=1):
    """Forest plot of ratios with their 95 % CI, log scale."""
    y = np.arange(len(table))[::-1]
    ax.errorbar(table[value], y, xerr=[table[value] - table["ci_low"], table["ci_high"] - table[value]],
                fmt="o", capsize=4, color=PALETTE["indigo"]["dark"])
    ax.axvline(reference, linestyle="--", color=PALETTE["grey"]["dark"], linewidth=1)
    ax.set_xscale("log")
    ax.set_yticks(y, table[label_column])
    ax.set_xlabel(value.replace("_", " ").capitalize() + " (95 % CI, log scale)")
