"""Deterministic findings derived from computed statistics.

These are the agent's actual conclusions. They are rules applied to numbers, not text
produced by a model, so they are reproducible and each one carries the evidence it was
derived from. The language model's later role is to phrase them, never to decide them.

Thresholds are stated explicitly rather than hidden in prose, because "highly skewed" is
not a fact until the cut-off is named.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# Rule thresholds, surfaced in the report so a reader can disagree with them.
MISSING_WARNING = 0.20        # fraction of a column that is null
MISSING_SEVERE = 0.50
SKEW_NOTABLE = 1.0            # |adjusted Fisher-Pearson skewness|
KURTOSIS_HEAVY = 3.0          # excess kurtosis
OUTLIER_NOTABLE = 0.05        # fraction of values flagged by the IQR rule
CORRELATION_STRONG = 0.7      # |Pearson r|
CORRELATION_MODERATE = 0.4
DOMINANT_CATEGORY = 0.90      # share held by the most common level
SMALL_SAMPLE = 30


@dataclass
class Finding:
    code: str
    severity: str          # info | notice | warning
    message: str
    columns: List[str] = field(default_factory=list)
    evidence: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "columns": list(self.columns),
            "evidence": dict(self.evidence),
        }


_SEVERITY_ORDER = {"warning": 0, "notice": 1, "info": 2}


def derive_findings(statistics: Dict[str, Any]) -> List[Finding]:
    """Apply the rule set to one table's statistics."""
    if not statistics or "profile" not in statistics:
        return []

    findings: List[Finding] = []
    profile = statistics.get("profile") or {}
    rows = int(profile.get("rows") or 0)

    findings.extend(_shape_findings(profile, rows))
    findings.extend(_missing_findings(profile, rows))
    findings.extend(_distribution_findings(statistics.get("descriptive_statistics") or {}))
    findings.extend(_outlier_findings(statistics.get("outlier_screening") or {}))
    findings.extend(_correlation_findings(statistics.get("correlations") or {}))
    findings.extend(_categorical_findings(statistics.get("categorical_top_values") or {}))
    findings.extend(_datetime_findings(statistics.get("datetime_summary") or {}))

    findings.sort(key=lambda f: _SEVERITY_ORDER.get(f.severity, 3))
    return findings


def _shape_findings(profile: Dict[str, Any], rows: int) -> List[Finding]:
    findings: List[Finding] = []
    if rows and rows < SMALL_SAMPLE:
        findings.append(Finding(
            code="small_sample", severity="warning",
            message=(f"The dataset has only {rows} rows. Statistics from fewer than "
                     f"{SMALL_SAMPLE} observations are unstable and a single value can "
                     "move any of them substantially."),
            evidence={"rows": rows, "threshold": SMALL_SAMPLE}))

    duplicates = int(profile.get("duplicate_rows") or 0)
    if duplicates:
        findings.append(Finding(
            code="duplicate_rows",
            severity="warning" if rows and duplicates / rows > 0.05 else "notice",
            message=(f"{duplicates} fully duplicated row(s) are present"
                     + (f" ({duplicates / rows:.1%} of the data)" if rows else "")
                     + ". Duplicates inflate counts and bias every average."),
            evidence={"duplicate_rows": duplicates, "rows": rows}))

    constant = profile.get("constant_columns") or []
    if constant:
        findings.append(Finding(
            code="constant_columns", severity="notice",
            message=(f"{len(constant)} column(s) hold a single repeated value and carry "
                     "no information for analysis."),
            columns=[str(c) for c in constant],
            evidence={"columns": list(constant)}))

    if not (profile.get("numeric_columns") or []):
        findings.append(Finding(
            code="no_numeric_columns", severity="warning",
            message=("No numeric columns were found, so no descriptive statistics or "
                     "correlations could be computed. Check whether numbers were "
                     "exported as text."),
            evidence={"columns": profile.get("column_names", [])[:20]}))
    return findings


def _missing_findings(profile: Dict[str, Any], rows: int) -> List[Finding]:
    findings: List[Finding] = []
    if not rows:
        return findings
    for column, missing in (profile.get("missing_by_column") or {}).items():
        fraction = int(missing) / rows
        if fraction >= MISSING_SEVERE:
            severity, label = "warning", "mostly empty"
        elif fraction >= MISSING_WARNING:
            severity, label = "notice", "substantially incomplete"
        else:
            continue
        findings.append(Finding(
            code="missing_values", severity=severity,
            message=(f"Column '{column}' is {label}: {fraction:.1%} of values are "
                     "missing. Statistics for it describe only the rows that have data."),
            columns=[str(column)],
            evidence={"column": str(column), "missing": int(missing), "rows": rows,
                      "fraction": round(fraction, 4)}))
    return findings


def _distribution_findings(descriptive: Dict[str, Any]) -> List[Finding]:
    findings: List[Finding] = []
    for column, stats in descriptive.items():
        skew = stats.get("skewness")
        if skew is not None and abs(skew) >= SKEW_NOTABLE:
            direction = "right (a long tail of high values)" if skew > 0 else \
                "left (a long tail of low values)"
            findings.append(Finding(
                code="skewed_distribution", severity="notice",
                message=(f"Column '{column}' is skewed to the {direction}; skewness is "
                         f"{skew}. The mean ({stats.get('mean')}) sits away from the "
                         f"median ({stats.get('median')}), so the median is the more "
                         "representative summary."),
                columns=[str(column)],
                evidence={"skewness": skew, "mean": stats.get("mean"),
                          "median": stats.get("median"), "threshold": SKEW_NOTABLE}))

        kurtosis = stats.get("kurtosis_excess")
        if kurtosis is not None and kurtosis >= KURTOSIS_HEAVY:
            findings.append(Finding(
                code="heavy_tails", severity="info",
                message=(f"Column '{column}' has heavy tails (excess kurtosis "
                         f"{kurtosis}): extreme values occur more often than a normal "
                         "distribution would predict."),
                columns=[str(column)],
                evidence={"kurtosis_excess": kurtosis, "threshold": KURTOSIS_HEAVY}))

        if stats.get("negatives") and stats.get("min") is not None:
            findings.append(Finding(
                code="negative_values", severity="info",
                message=(f"Column '{column}' contains {stats['negatives']} negative "
                         f"value(s), the lowest being {stats['min']}. Confirm whether "
                         "negatives are valid for this measure."),
                columns=[str(column)],
                evidence={"negatives": stats["negatives"], "min": stats["min"]}))
    return findings


def _outlier_findings(outliers: Dict[str, Any]) -> List[Finding]:
    findings: List[Finding] = []
    for column, info in outliers.items():
        count = int(info.get("count") or 0)
        fraction = info.get("fraction")
        if not count or fraction is None or fraction < OUTLIER_NOTABLE:
            continue
        findings.append(Finding(
            code="outliers", severity="notice",
            message=(f"Column '{column}' has {count} value(s) outside the 1.5*IQR range "
                     f"({fraction:.1%} of the column), beyond "
                     f"{info.get('lower_bound')} to {info.get('upper_bound')}. These are "
                     "review candidates, not confirmed errors."),
            columns=[str(column)],
            evidence={"count": count, "fraction": fraction,
                      "lower_bound": info.get("lower_bound"),
                      "upper_bound": info.get("upper_bound"),
                      "examples": info.get("example_values", [])[:5]}))
    return findings


def _correlation_findings(correlations: Dict[str, Any]) -> List[Finding]:
    findings: List[Finding] = []
    if not correlations.get("available"):
        return findings
    for pair in (correlations.get("strongest_pairs") or [])[:10]:
        r = pair.get("pearson")
        if r is None:
            continue
        magnitude = abs(r)
        if magnitude < CORRELATION_MODERATE:
            continue
        left, right = pair["columns"]
        strength = "strong" if magnitude >= CORRELATION_STRONG else "moderate"
        direction = "positive" if r > 0 else "negative"
        reliable = bool(pair.get("reliable"))
        message = (f"'{left}' and '{right}' show a {strength} {direction} association "
                   f"(Pearson r = {r}, Spearman = {pair.get('spearman')}, "
                   f"n = {pair.get('paired_observations')}). This is association only; "
                   "it does not show that one causes the other.")
        if not reliable:
            message += (f" With fewer than {pair.get('paired_observations')} paired "
                        "observations this estimate is unreliable.")
        findings.append(Finding(
            code="correlation",
            severity="notice" if (magnitude >= CORRELATION_STRONG and reliable) else "info",
            message=message, columns=[str(left), str(right)],
            evidence={"pearson": r, "spearman": pair.get("spearman"),
                      "paired_observations": pair.get("paired_observations"),
                      "reliable": reliable}))
    return findings


def _categorical_findings(categorical: Dict[str, Any]) -> List[Finding]:
    findings: List[Finding] = []
    for column, info in categorical.items():
        share = info.get("top_share")
        top_values = info.get("top_values") or {}
        if share is not None and share >= DOMINANT_CATEGORY and len(top_values) > 1:
            label = next(iter(top_values))
            findings.append(Finding(
                code="dominant_category", severity="notice",
                message=(f"Column '{column}' is dominated by one value: '{label}' "
                         f"accounts for {share:.1%} of entries, so the column barely "
                         "distinguishes rows."),
                columns=[str(column)],
                evidence={"value": label, "share": share}))
    return findings


def _datetime_findings(datetimes: Dict[str, Any]) -> List[Finding]:
    findings: List[Finding] = []
    for column, info in datetimes.items():
        findings.append(Finding(
            code="time_span", severity="info",
            message=(f"Column '{column}' spans {info.get('min')} to {info.get('max')} "
                     f"({info.get('span_days')} days)."),
            columns=[str(column)],
            evidence=dict(info)))
    return findings


def findings_to_dicts(findings: List[Finding]) -> List[Dict[str, Any]]:
    return [f.to_dict() for f in findings]
