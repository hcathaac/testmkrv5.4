"""Free/offline research-command engine for the Makryvelios dashboard.

The module is deliberately independent of paid APIs.  It provides deterministic
data/PDF scoping, safe formula evaluation, reproducible protocol execution,
natural-language summaries and paper-blueprint exports.  A local Ollama server
may optionally improve the prose, but is never required.
"""
from __future__ import annotations

import ast
import io
import json
import math
import re
import zipfile
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from output_guidance import build_output_guide, output_guide_markdown
from prompt_library import prompt_library, prompt_library_markdown


@dataclass
class ProtocolResult:
    algorithm: str
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    comments: list[str] = field(default_factory=list)
    equation: str = ""
    executed_expression: str = ""


def extract_pdf_pages(name: str, payload: bytes) -> list[dict[str, Any]]:
    """Extract page-level text from a PDF without sending it off-device."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - dependency message is UI-facing
        raise RuntimeError("PDF support requires pypdf. Install the bundled requirements.") from exc
    reader = PdfReader(io.BytesIO(payload))
    pages: list[dict[str, Any]] = []
    for number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        pages.append({"document": name, "page": number, "text": text, "characters": len(text)})
    return pages


def extract_pdf_collection(items: tuple[tuple[str, bytes], ...]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for name, payload in items:
        rows.extend(extract_pdf_pages(name, payload))
    return pd.DataFrame(rows, columns=["document", "page", "text", "characters"])


def select_pdf_evidence(
    pages: pd.DataFrame,
    documents: list[str] | None = None,
    page_ranges: dict[str, tuple[int, int]] | None = None,
    keywords: str = "",
    max_characters: int = 60_000,
) -> pd.DataFrame:
    """Return only explicitly selected PDF documents/pages/keyword passages."""
    if pages.empty:
        return pages.copy()
    out = pages.copy()
    if documents is not None:
        out = out[out["document"].isin(documents)]
    if page_ranges:
        keep = pd.Series(False, index=out.index)
        for document, (start, end) in page_ranges.items():
            keep |= (out.document == document) & out.page.between(int(start), int(end))
        out = out[keep]
    terms = [term.strip() for term in re.split(r"[,;\n]+", keywords) if term.strip()]
    if terms:
        pattern = "|".join(re.escape(term) for term in terms)
        out = out[out.text.str.contains(pattern, case=False, regex=True, na=False)]
    if max_characters > 0 and not out.empty:
        eligible = out.copy()
        cumulative = out.characters.fillna(0).astype(int).cumsum()
        out = out[cumulative <= max_characters]
        if out.empty and not eligible.empty:
            out = eligible.head(1).copy()
            out["text"] = out["text"].str.slice(0, max_characters)
            out["characters"] = out["text"].str.len()
    return out.reset_index(drop=True)


def _coerce_year(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    plausible = numeric.between(1800, 2200)
    if plausible.sum() >= max(2, int(series.notna().sum() * .5)):
        return numeric.where(plausible)
    parsed = pd.to_datetime(series, errors="coerce")
    return parsed.dt.year.astype(float)


def year_bounds(df: pd.DataFrame, year_column: str | None) -> tuple[int, int] | None:
    if not year_column or year_column not in df:
        return None
    years = _coerce_year(df[year_column]).dropna()
    if years.empty:
        return None
    return int(years.min()), int(years.max())


def apply_scope(
    df: pd.DataFrame,
    selected_columns: list[str] | None = None,
    year_column: str | None = None,
    start_year: int | None = None,
    end_year: int | None = None,
    categorical_filters: dict[str, list[Any]] | None = None,
    numeric_filters: dict[str, tuple[float, float]] | None = None,
) -> pd.DataFrame:
    out = df.copy()
    if year_column and year_column in out and start_year is not None and end_year is not None:
        years = _coerce_year(out[year_column])
        out = out[years.between(start_year, end_year)]
    for column, values in (categorical_filters or {}).items():
        if column in out and values:
            out = out[out[column].isin(values)]
    for column, bounds in (numeric_filters or {}).items():
        if column in out:
            values = pd.to_numeric(out[column], errors="coerce")
            out = out[values.between(float(bounds[0]), float(bounds[1]))]
    if selected_columns:
        ordered = list(dict.fromkeys([c for c in selected_columns if c in out]))
        if year_column and year_column in out and year_column not in ordered:
            ordered.insert(0, year_column)
        out = out[ordered]
    return out.reset_index(drop=True)


_BINARY = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.Pow: lambda a, b: a**b,
    ast.Mod: lambda a, b: a % b,
}
_UNARY = {ast.UAdd: lambda a: a, ast.USub: lambda a: -a}
_FUNCTIONS = {
    "log": np.log,
    "log1p": np.log1p,
    "exp": np.exp,
    "sqrt": np.sqrt,
    "abs": np.abs,
}


def _eval_node(node: ast.AST, frame: pd.DataFrame):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, frame)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id not in frame:
            raise ValueError(f"Unknown variable in expression: {node.id}")
        return pd.to_numeric(frame[node.id], errors="coerce")
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        return _BINARY[type(node.op)](_eval_node(node.left, frame), _eval_node(node.right, frame))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval_node(node.operand, frame))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS and len(node.args) == 1:
        return _FUNCTIONS[node.func.id](_eval_node(node.args[0], frame))
    raise ValueError("Only numeric columns, constants, + - * / ** %, parentheses, log, log1p, exp, sqrt and abs are permitted.")


def add_safe_derived_column(df: pd.DataFrame, name: str, expression: str) -> pd.DataFrame:
    """Evaluate a restricted mathematical expression; never execute arbitrary code."""
    if not name or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise ValueError("Derived-variable name must use letters, numbers and underscores and cannot begin with a number.")
    if len(expression) > 1_000:
        raise ValueError("Expression is too long.")
    tree = ast.parse(expression, mode="eval")
    out = df.copy()
    values = _eval_node(tree, out)
    if np.isscalar(values):
        values = pd.Series(values, index=out.index)
    out[name] = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)
    return out


def scope_profile(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame([{"records": 0, "variables": 0, "numeric_variables": 0, "missing_cells": 0, "missing_percent": np.nan}])
    missing = int(df.isna().sum().sum())
    cells = max(int(df.shape[0] * df.shape[1]), 1)
    return pd.DataFrame([{
        "records": len(df),
        "variables": df.shape[1],
        "numeric_variables": len(df.select_dtypes(include=np.number).columns),
        "missing_cells": missing,
        "missing_percent": 100 * missing / cells,
        "duplicate_rows": int(df.duplicated().sum()),
    }])


def _descriptive_table(df: pd.DataFrame, variables: list[str]) -> pd.DataFrame:
    chosen = [c for c in variables if c in df and pd.api.types.is_numeric_dtype(df[c])]
    if not chosen:
        return pd.DataFrame()
    table = df[chosen].describe(percentiles=[.25, .5, .75]).T.reset_index(names="variable")
    table["missing"] = [int(df[c].isna().sum()) for c in chosen]
    table["missing_percent"] = [100 * float(df[c].isna().mean()) for c in chosen]
    return table


def _missingness_table(df: pd.DataFrame) -> pd.DataFrame:
    """Return a variable-level audit even when no model variables were chosen."""
    if df.shape[1] == 0:
        return pd.DataFrame()
    rows = []
    for column in df.columns:
        missing = int(df[column].isna().sum())
        rows.append({
            "variable": column,
            "dtype": str(df[column].dtype),
            "observed": int(df[column].notna().sum()),
            "missing": missing,
            "missing_percent": 100 * missing / max(len(df), 1),
            "unique_observed": int(df[column].nunique(dropna=True)),
        })
    return pd.DataFrame(rows).sort_values(
        ["missing_percent", "variable"], ascending=[False, True]
    ).reset_index(drop=True)


def _correlation_table(df: pd.DataFrame, variables: list[str], maximum: int = 25) -> tuple[pd.DataFrame, int]:
    """Bound pairwise screening so a 1,000-variable scope remains responsive."""
    chosen = [c for c in variables if c in df and pd.api.types.is_numeric_dtype(df[c])]
    total = len(chosen)
    chosen = chosen[:maximum]
    rows: list[dict[str, Any]] = []
    for position, left in enumerate(chosen):
        for right in chosen[position + 1:]:
            pair = df[[left, right]].dropna()
            if len(pair) < 3 or pair[left].nunique() < 2 or pair[right].nunique() < 2:
                continue
            coefficient, p_value = stats.spearmanr(pair[left], pair[right])
            rows.append({
                "variable_1": left,
                "variable_2": right,
                "n": len(pair),
                "spearman_rho": coefficient,
                "p_value": p_value,
            })
    table = pd.DataFrame(rows)
    if not table.empty:
        table["absolute_rho"] = table["spearman_rho"].abs()
        table = table.sort_values(["absolute_rho", "p_value"], ascending=[False, True]).reset_index(drop=True)
    return table, total


def _longitudinal_table(
    df: pd.DataFrame,
    variables: list[str],
    year_column: str,
    group_column: str | None,
    aggregation: str,
) -> pd.DataFrame:
    numeric = [
        c for c in variables
        if c in df and c != year_column and pd.api.types.is_numeric_dtype(df[c])
    ]
    if not numeric:
        return pd.DataFrame()
    work = df.copy()
    work["__analysis_year__"] = _coerce_year(work[year_column])
    keys = ["__analysis_year__"] + ([group_column] if group_column and group_column in work else [])
    agg_map = {"Mean": "mean", "Sum": "sum", "Median": "median", "Count": "count"}
    trend = (
        work.dropna(subset=["__analysis_year__"])
        .groupby(keys, dropna=False)[numeric]
        .agg(agg_map.get(aggregation, "mean"))
        .reset_index()
        .rename(columns={"__analysis_year__": "year"})
    )
    return trend.sort_values(["year"] + ([group_column] if group_column and group_column in trend else [])).reset_index(drop=True)


def execute_protocol(
    df: pd.DataFrame,
    algorithm: str,
    outcome: str | None = None,
    predictors: list[str] | None = None,
    year_column: str | None = None,
    group_column: str | None = None,
    aggregation: str = "Mean",
    equation: str = "",
    executed_expression: str = "",
) -> ProtocolResult:
    predictors = [c for c in (predictors or []) if c in df]
    result = ProtocolResult(algorithm=algorithm, equation=equation, executed_expression=executed_expression)
    result.tables["Scope profile"] = scope_profile(df)
    variables = list(dict.fromkeys(([outcome] if outcome in df else []) + predictors))
    # A descriptive command without an explicit model specification means
    # "describe the selected scope", not "return an empty table".
    if not variables:
        variables = list(df.select_dtypes(include=np.number).columns)
    numeric = [c for c in variables if pd.api.types.is_numeric_dtype(df[c])]
    result.tables["Descriptive statistics"] = _descriptive_table(df, numeric)
    result.tables["Variable missingness"] = _missingness_table(df)

    if algorithm == "Longitudinal trend":
        if not year_column or year_column not in df:
            raise ValueError("Choose a valid year column for longitudinal analysis.")
        if not numeric:
            raise ValueError("Choose at least one numeric outcome or predictor.")
        trend = _longitudinal_table(df, numeric, year_column, group_column, aggregation)
        result.tables["Longitudinal results"] = trend
        result.comments.append(f"The table follows {len(trend.year.unique()) if not trend.empty else 0} observed years using {aggregation.lower()} aggregation.")
        result.comments.append("Temporal movement is descriptive unless the protocol supplies a credible identification strategy and suitable controls.")

    elif algorithm == "Correlation screening":
        if len(numeric) < 2:
            raise ValueError("Correlation screening requires at least two numeric variables.")
        correlations, total = _correlation_table(df, numeric)
        result.tables["Correlation screening"] = correlations
        result.comments.append("Spearman correlation detects monotonic association; it does not adjust for confounding or establish direction of effect.")
        if total > 25:
            result.comments.append(f"Responsiveness safeguard: pairwise screening used the first 25 of {total} selected numeric variables. Narrow the variable scope to test a different set.")

    elif algorithm == "OLS specification":
        if not outcome or outcome not in df or not predictors:
            raise ValueError("OLS requires one outcome and at least one predictor.")
        model_data = df[[outcome] + predictors].apply(pd.to_numeric, errors="coerce").dropna()
        if len(model_data) <= len(predictors) + 2:
            raise ValueError("Insufficient complete observations for the requested OLS specification.")
        y_values = model_data[outcome].to_numpy(float)
        x_values = np.column_stack([np.ones(len(model_data)), model_data[predictors].to_numpy(float)])
        terms = ["const"] + predictors
        bread = np.linalg.pinv(x_values.T @ x_values)
        beta = bread @ x_values.T @ y_values
        fitted = x_values @ beta
        residual = y_values - fitted
        leverage = np.einsum("ij,jk,ik->i", x_values, bread, x_values)
        adjusted_residual = residual / np.clip(1 - leverage, 1e-10, None)
        meat = x_values.T @ ((adjusted_residual**2)[:, None] * x_values)
        covariance = bread @ meat @ bread
        robust_se = np.sqrt(np.clip(np.diag(covariance), 0, None))
        t_values = np.divide(beta, robust_se, out=np.full_like(beta, np.nan), where=robust_se > 0)
        degrees_freedom = len(model_data) - x_values.shape[1]
        p_values = 2 * stats.t.sf(np.abs(t_values), df=max(degrees_freedom, 1))
        critical = stats.t.ppf(.975, df=max(degrees_freedom, 1))
        ci_low, ci_high = beta - critical * robust_se, beta + critical * robust_se
        rss = float(residual @ residual)
        centred = y_values - y_values.mean()
        tss = float(centred @ centred)
        r_squared = 1 - rss / tss if tss > 0 else np.nan
        adjusted_r_squared = 1 - (1 - r_squared) * (len(model_data) - 1) / max(degrees_freedom, 1) if np.isfinite(r_squared) else np.nan
        sigma2 = max(rss / len(model_data), np.finfo(float).tiny)
        log_likelihood = -.5 * len(model_data) * (math.log(2 * math.pi) + 1 + math.log(sigma2))
        parameter_count = x_values.shape[1]
        coefficients = pd.DataFrame({
            "term": terms,
            "coefficient": beta,
            "robust_se": robust_se,
            "t_value": t_values,
            "p_value": p_values,
            "ci_95_low": ci_low,
            "ci_95_high": ci_high,
        })
        fit_table = pd.DataFrame([{
            "n": len(model_data), "r_squared": r_squared,
            "adjusted_r_squared": adjusted_r_squared,
            "aic": -2 * log_likelihood + 2 * parameter_count,
            "bic": -2 * log_likelihood + math.log(len(model_data)) * parameter_count,
            "covariance": "HC3",
        }])
        result.tables["OLS coefficients"] = coefficients
        result.tables["OLS fit"] = fit_table
        result.comments.append("Coefficients are conditional associations under the stated specification; HC3 protects inference against general heteroskedasticity.")
        result.comments.append("Causal language requires defensible temporal ordering, measurement and identification beyond model fit.")

    elif algorithm == "Descriptive profile":
        result.comments.append("The output characterises the selected analytical sample and should precede confirmatory modelling.")

    else:
        result.comments.append("The custom algorithm has been documented but not interpreted as executable computer code. Only the safe data audit and requested derived expression were run.")
        result.comments.append("Implement custom statistical steps in a validated analytical module before treating them as estimated evidence.")
    return result


def _compact_table(table: pd.DataFrame, rows: int = 12) -> str:
    if table is None or table.empty:
        return "No rows available."
    return table.head(rows).to_csv(index=False)


def evidence_text(evidence: pd.DataFrame, max_chars: int = 16_000) -> str:
    if evidence.empty:
        return ""
    parts = []
    for row in evidence.itertuples(index=False):
        parts.append(f"[{row.document}, p. {row.page}]\n{row.text}")
    return "\n\n".join(parts)[:max_chars]


def build_offline_reply(
    question: str,
    protocol: dict[str, Any],
    result: ProtocolResult,
    evidence: pd.DataFrame,
) -> str:
    """Produce a transparent natural-language answer without a generative API."""
    q = question.lower().strip()
    profile = result.tables.get("Scope profile", pd.DataFrame())
    records = int(profile.iloc[0].records) if not profile.empty else 0
    variables = int(profile.iloc[0].variables) if not profile.empty else 0
    opening = f"The answer is based on the explicitly selected analytical scope: {records:,} records and {variables:,} variables."
    if any(term in q for term in ["trend", "year", "χρον", "έτος", "ετ"]):
        trend = result.tables.get("Longitudinal results", pd.DataFrame())
        if trend.empty:
            body = "No longitudinal table has yet been generated. Select a year variable and run the Longitudinal trend protocol first."
        else:
            years = pd.to_numeric(trend.year, errors="coerce").dropna()
            body = f"The selected series covers {int(years.min())}–{int(years.max())} across {len(years.unique())} observed years. Inspect the downloadable longitudinal table for magnitude, breaks and missing years; movement alone is not a causal effect."
    elif any(term in q for term in ["coefficient", "regression", "ols", "significant", "παλινδ", "συντελεστ"]):
        coef = result.tables.get("OLS coefficients", pd.DataFrame())
        if coef.empty:
            body = "No OLS result is currently in the research context. Run the OLS specification protocol with an outcome and predictors."
        else:
            terms = coef[coef.term != "const"].sort_values("p_value").head(3)
            statements = [f"{r.term}: b={r.coefficient:.4g}, 95% CI [{r.ci_95_low:.4g}, {r.ci_95_high:.4g}], p={r.p_value:.4g}" for r in terms.itertuples()]
            body = "The most precisely estimated terms are: " + "; ".join(statements) + ". These are conditional associations, not automatic causal effects."
    elif any(term in q for term in ["missing", "quality", "clean", "ελλιπ", "ποιότη"]):
        if profile.empty:
            body = "No scoped data profile is available."
        else:
            row = profile.iloc[0]
            body = f"The selected scope contains {int(row.missing_cells):,} missing cells ({float(row.missing_percent):.2f}%) and {int(row.duplicate_rows):,} duplicate rows. Review whether missingness is structural, random or created by joins before modelling."
    elif any(term in q for term in ["pdf", "note", "literature", "θεωρ", "βιβλιο"]):
        if evidence.empty:
            body = "No PDF passages are selected. Upload PDFs and select documents, page ranges or keywords before asking an evidence-grounded question."
        else:
            refs = ", ".join(f"{r.document} p.{r.page}" for r in evidence.head(5).itertuples())
            body = f"The active documentary evidence contains {len(evidence)} selected pages. The first relevant locations are {refs}. Treat these as source notes and verify quotations against the original pages."
    elif any(term in q for term in ["paper", "article", "publish", "γράψ", "δημοσί"]):
        body = "Frame one principal research question, pre-state the outcome and model, report the analytical sample and exclusions, present estimates with uncertainty and diagnostics, separate association from causality, and place robustness checks before the conclusion. The downloadable paper blueprint converts the current protocol into a section-by-section manuscript plan."
    else:
        body = f"The active protocol is “{result.algorithm}”. Its equation is recorded as {result.equation or 'not specified'}. The generated tables and PDF evidence delimit what can be concluded; claims outside this scope should not be presented as results."
    limits = protocol.get("limitations", "").strip()
    if limits:
        body += f"\n\nDeclared limitation: {limits}"
    return opening + "\n\n" + body


def _mentioned_columns(question: str, df: pd.DataFrame) -> list[str]:
    """Match exact column labels in a command without guessing synonyms."""
    lowered = question.casefold()
    normalised = re.sub(r"[^\w]+", " ", lowered, flags=re.UNICODE)
    matches: list[str] = []
    for column in df.columns:
        label = str(column).casefold()
        simplified = re.sub(r"[^\w]+", " ", label, flags=re.UNICODE).strip()
        if label in lowered or (len(simplified) >= 3 and simplified in normalised):
            matches.append(column)
    return matches


def _method_evidence_table(evidence: pd.DataFrame) -> pd.DataFrame:
    if evidence.empty:
        return pd.DataFrame()
    methods = {
        "OLS / linear regression": r"\bOLS\b|ordinary least squares|linear regression|παλινδρόμη",
        "Panel fixed effects": r"fixed effects?|within estimator|σταθερ(?:ές|ων) επιδρά",
        "Panel random effects": r"random effects?|τυχαί(?:ες|ων) επιδρά",
        "Monte Carlo / simulation": r"monte carlo|simulation|bootstrap|προσομοίω",
        "Clustering": r"cluster(?:ing|s)?|k[- ]?means|hierarchical clustering|ομαδοποίη",
        "Spatial analysis": r"spatial|GIS|Moran(?:'s)? I|χωρικ",
        "MCDA": r"multi.?criteria|MCDA|TOPSIS|PROMETHEE|AHP|πολυκριτήρ",
        "Difference-in-differences": r"difference.?in.?differences?|diff.?in.?diff|DiD",
        "Instrumental variables": r"instrumental variables?|two.?stage least squares|2SLS",
    }
    rows: list[dict[str, Any]] = []
    for row in evidence.itertuples(index=False):
        text = str(row.text)
        for method, pattern in methods.items():
            match = re.search(pattern, text, flags=re.IGNORECASE)
            if match:
                start = max(match.start() - 100, 0)
                end = min(match.end() + 180, len(text))
                snippet = re.sub(r"\s+", " ", text[start:end]).strip()
                rows.append({
                    "method": method,
                    "document": row.document,
                    "page": row.page,
                    "evidence_snippet": snippet,
                })
    return pd.DataFrame(rows).drop_duplicates() if rows else pd.DataFrame()


def _result_copy(result: ProtocolResult, algorithm: str) -> ProtocolResult:
    return ProtocolResult(
        algorithm=algorithm,
        tables={name: table.copy() for name, table in result.tables.items()},
        comments=list(result.comments),
        equation=result.equation,
        executed_expression=result.executed_expression,
    )


def _identifier_or_time_like(column: str, series: pd.Series) -> bool:
    """Exclude codes, row identifiers and time co-ordinates from headline findings."""
    name = str(column).casefold()
    identifier_pattern = r"(^|_)(id|code|key|index|serial|mis)(_|$)|a_a_project"
    time_pattern = r"(^|_)(year|date|month|quarter|duration)(_|$)"
    if re.search(identifier_pattern, name) or re.search(time_pattern, name):
        return True
    observed = pd.to_numeric(series, errors="coerce").dropna()
    if len(observed) >= 30 and observed.nunique() / len(observed) >= .98:
        # A nearly unique integer-like column is probably an identifier even if
        # its label is unfamiliar. Continuous measures are not excluded here.
        integer_like = np.allclose(observed, np.round(observed), equal_nan=True)
        if integer_like:
            return True
    return False


def rank_striking_findings(
    df: pd.DataFrame,
    protocol: dict[str, Any],
    current_result: ProtocolResult,
    maximum_variables: int = 30,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Rank high-signal findings while suppressing obvious identifiers/artefacts."""
    numeric = [
        c for c in df.select_dtypes(include=np.number).columns
        if not _identifier_or_time_like(c, df[c])
        and df[c].notna().sum() >= max(30, int(.05 * len(df)))
        and df[c].nunique(dropna=True) >= 2
    ][:maximum_variables]
    candidates: list[dict[str, Any]] = []
    for position, left in enumerate(numeric):
        for right in numeric[position + 1:]:
            pair = df[[left, right]].dropna()
            if len(pair) < max(30, int(.05 * len(df))):
                continue
            coefficient, p_value = stats.spearmanr(pair[left], pair[right])
            if not np.isfinite(coefficient):
                continue
            strength = abs(float(coefficient))
            caveat = (
                "Near-overlap: inspect construct definitions and multicollinearity before joint modelling."
                if strength >= .90 else
                "Strong association; direction and causality remain unidentified."
                if strength >= .70 else
                "Moderate association; assess practical significance and robustness."
            )
            candidates.append({
                "finding_type": "Spearman association",
                "variable_1": left,
                "variable_2": right,
                "estimate": float(coefficient),
                "absolute_estimate": strength,
                "n": int(len(pair)),
                "p_value": float(p_value),
                "priority_score": strength,
                "interpretation": caveat,
            })

    ranked = pd.DataFrame(candidates)
    if not ranked.empty:
        p_values = ranked["p_value"].to_numpy(float)
        order = np.argsort(p_values)
        adjusted_sorted = np.minimum.accumulate(
            (p_values[order] * len(p_values) / np.arange(1, len(p_values) + 1))[::-1]
        )[::-1]
        adjusted = np.empty_like(adjusted_sorted)
        adjusted[order] = np.clip(adjusted_sorted, 0, 1)
        ranked["q_value_bh"] = adjusted
        ranked = ranked.sort_values(
            ["priority_score", "n"], ascending=[False, False]
        ).reset_index(drop=True)
        ranked.insert(0, "rank", np.arange(1, len(ranked) + 1))

    missing = _missingness_table(df)
    worst_missing: dict[str, Any] = {}
    if not missing.empty:
        worst = missing.iloc[0]
        worst_missing = {
            "variable": str(worst.variable),
            "missing": int(worst.missing),
            "observed": int(worst.observed),
            "missing_percent": float(worst.missing_percent),
        }

    questionable: list[str] = []
    outcome = protocol.get("outcome")
    if outcome in df and _identifier_or_time_like(outcome, df[outcome]):
        questionable.append(f"the selected outcome ‘{outcome}’ is an identifier/time-type field")
    for predictor in protocol.get("predictors", []) or []:
        if predictor in df and _identifier_or_time_like(predictor, df[predictor]):
            questionable.append(f"the selected predictor ‘{predictor}’ is an identifier/time-type field")

    context = {
        "numeric_candidates": len(numeric),
        "worst_missing": worst_missing,
        "questionable_model_fields": questionable,
        "ols_available": not current_result.tables.get("OLS coefficients", pd.DataFrame()).empty,
    }
    return ranked, context


def _p_text(value: float) -> str:
    if not np.isfinite(value):
        return "not estimable"
    if value < .001:
        return "p < .001"
    return f"p = {value:.3f}"


def _q_text(value: float) -> str:
    if not np.isfinite(value):
        return "BH q not estimable"
    if value < .001:
        return "BH q < .001"
    return f"BH q = {value:.3f}"


def _striking_reply(
    df: pd.DataFrame,
    protocol: dict[str, Any],
    current_result: ProtocolResult,
    ranked: pd.DataFrame,
    context: dict[str, Any],
) -> str:
    records = len(df)
    if ranked.empty:
        return (
            f"Direct answer: no defensible ‘most striking’ association could be ranked in the saved "
            f"scope of {records:,} records. Too few non-identifier numeric measures had sufficient "
            "coverage and variation. Review the Ranked statistical findings and Variable missingness tables before modelling."
        )

    top = ranked.iloc[0]
    direction = "positive" if float(top.estimate) >= 0 else "negative"
    left, right = str(top.variable_1), str(top.variable_2)
    reply = [
        "**Direct answer**",
        (
            f"The strongest statistically defensible pattern in the selected spreadsheet is the "
            f"{direction} association between `{left}` and `{right}`: "
            f"Spearman ρ = {float(top.estimate):.3f}, n = {int(top.n):,}, {_p_text(float(top.p_value))}."
            f" The multiple-screening-adjusted result is {_q_text(float(top.q_value_bh))}."
        ),
        "**Why this is striking**",
        (
            f"An absolute correlation of {abs(float(top.estimate)):.3f} is exceptionally large. "
            "It suggests that the two measures may capture almost the same underlying construct or may be mechanically related. "
            "That makes the pattern important for measurement design and multicollinearity, but not automatically novel or causal."
        ),
    ]
    missing = context.get("worst_missing") or {}
    if missing and float(missing.get("missing_percent", 0)) > 20:
        reply.extend([
            "**Most important data-quality warning**",
            (
                f"`{missing['variable']}` is {float(missing['missing_percent']):.2f}% missing "
                f"({int(missing['observed']):,} observed and {int(missing['missing']):,} missing values). "
                "It should not be used as a principal outcome without recovery or a defensible missing-data strategy."
            ),
        ])
    questionable = context.get("questionable_model_fields") or []
    if questionable:
        reply.extend([
            "**Model-specification warning**",
            "The currently selected OLS should not be reported as a substantive model because " + " and ".join(questionable) + ". Statistical significance cannot rescue a scientifically meaningless specification.",
        ])
    reply.extend([
        "**Publication-ready wording**",
        (
            f"“Across {int(top.n):,} projects, `{left}` was very strongly and {direction}ly associated with `{right}` "
            f"(Spearman ρ = {float(top.estimate):.3f}, {_p_text(float(top.p_value))}, {_q_text(float(top.q_value_bh))}). "
            "The magnitude indicates potential construct overlap; accordingly, the indicators were not interpreted as independent causal determinants and require collinearity and operational-definition checks before inclusion in the same model.”"
        ),
        "**What to do next**",
        "Inspect the top ten rows of the new Ranked statistical findings table, verify the definitions of the leading pair, then run VIF/PCA or retain only the theoretically primary indicator. Use the dedicated econometric module only after selecting a substantively meaningful outcome and predictors.",
    ])
    return "\n\n".join(reply)


def _limitations_table(df: pd.DataFrame, protocol: dict[str, Any]) -> pd.DataFrame:
    missing = _missingness_table(df)
    worst = missing.iloc[0] if not missing.empty else None
    rows = [
        {
            "limitation_area": "Study design and identification",
            "evidence_in_current_scope": "No random assignment or explicit quasi-experimental identification is documented in the saved protocol.",
            "why_it_matters": "Observed relationships may reflect confounding, selection or reverse causality.",
            "paper_ready_statement": "The observational design supports descriptive and conditional associative interpretation but does not, by itself, identify causal effects.",
        },
        {
            "limitation_area": "Sample and external validity",
            "evidence_in_current_scope": f"The analytical scope contains {len(df):,} retained records after the selected filters.",
            "why_it_matters": "The retained projects may not represent other programmes, periods or populations.",
            "paper_ready_statement": "Generalisability is bounded by the programme coverage, inclusion rules and time period represented in the analytical sample.",
        },
        {
            "limitation_area": "Measurement",
            "evidence_in_current_scope": "Variable labels and administrative indicators may overlap or reflect programme reporting rules rather than independent constructs.",
            "why_it_matters": "Overlapping indicators can inflate correlations and destabilise regression coefficients.",
            "paper_ready_statement": "Several administrative indicators may capture related constructs; operational definitions and collinearity were therefore examined before joint modelling.",
        },
        {
            "limitation_area": "Multiple testing",
            "evidence_in_current_scope": "Exploratory screening can compare many variables and models.",
            "why_it_matters": "Some small p-values can arise by chance when many hypotheses are tested.",
            "paper_ready_statement": "Exploratory pairwise results were treated as hypothesis-generating and adjusted for the false-discovery burden where applicable.",
        },
    ]
    if worst is not None and float(worst.missing_percent) > 0:
        rows.insert(1, {
            "limitation_area": "Missing data",
            "evidence_in_current_scope": f"{worst.variable} is {float(worst.missing_percent):.2f}% missing ({int(worst.observed):,} observed values).",
            "why_it_matters": "Sparse variables can reduce precision, alter the effective sample and bias estimates if missingness is systematic.",
            "paper_ready_statement": "Results involving incomplete variables are conditional on observed cases and may be sensitive to the mechanism generating missingness.",
        })
    return pd.DataFrame(rows)


def _claim_matrix(df: pd.DataFrame, protocol: dict[str, Any], result: ProtocolResult) -> pd.DataFrame:
    ranked, context = rank_striking_findings(df, protocol, result)
    rows: list[dict[str, str]] = []
    if not ranked.empty:
        top = ranked.iloc[0]
        rows.append({
            "claim_status": "Safe with qualification",
            "claim": f"{top.variable_1} and {top.variable_2} are strongly associated in the selected sample (Spearman rho={float(top.estimate):.3f}, n={int(top.n):,}).",
            "reason": "This statement reports the observed association, sample and magnitude without assigning causality.",
        })
    rows.extend([
        {"claim_status": "Safe", "claim": f"The reported outputs describe the selected analytical scope of {len(df):,} records.", "reason": "This is a direct sample statement."},
        {"claim_status": "Not safe without identification", "claim": "A predictor caused the observed outcome.", "reason": "Regression/correlation alone does not eliminate confounding, selection or reverse causality."},
        {"claim_status": "Not safe", "claim": "A statistically significant result is necessarily important or policy-effective.", "reason": "Statistical significance does not measure practical magnitude, validity or implementation value."},
        {"claim_status": "Not safe", "claim": "The findings automatically generalise to other programmes, countries or periods.", "reason": "External validity is bounded by the observed sample and data-generating context."},
    ])
    if context.get("questionable_model_fields"):
        rows.append({
            "claim_status": "Not safe",
            "claim": "The currently selected OLS is a substantive explanatory model.",
            "reason": "; ".join(context["questionable_model_fields"]) + ".",
        })
    return pd.DataFrame(rows)


def _further_analysis_table(df: pd.DataFrame, protocol: dict[str, Any], result: ProtocolResult) -> pd.DataFrame:
    year = protocol.get("year_column") if protocol.get("year_column") in df else next((c for c in df if "year" in str(c).casefold()), None)
    region = next((c for c in df if "region" in str(c).casefold() or "nuts" in str(c).casefold()), None)
    # The prioritisation is intentionally explicit rather than pretending every
    # possible method is appropriate for every dataset.
    rows = [
        {"priority": 1, "analysis": "Measurement overlap and multicollinearity audit", "scientific_value": "High", "feasibility": "Immediate", "requires": "Current numeric indicators", "why": "Very strong correlations may indicate redundant constructs; use definitions, VIF and PCA before multivariable modelling."},
        {"priority": 2, "analysis": "Theory-led robust regression", "scientific_value": "High", "feasibility": "Immediate after variable selection", "requires": "A meaningful outcome, predictors and controls", "why": "Moves from unadjusted patterns to conditional estimates with uncertainty and diagnostics."},
        {"priority": 3, "analysis": "Monte Carlo / bootstrap stability", "scientific_value": "Medium–high", "feasibility": "Immediate after OLS", "requires": "A valid OLS specification, seed and repetitions", "why": "Shows whether coefficient signs and intervals are stable under resampling assumptions."},
        {"priority": 4, "analysis": "Cross-validated prediction", "scientific_value": "Medium–high", "feasibility": "Immediate", "requires": "Continuous outcome and non-leaking predictors", "why": "Tests generalisation and identifies predictors that improve out-of-sample accuracy."},
        {"priority": 5, "analysis": "Cluster/typology validation", "scientific_value": "Medium", "feasibility": "Immediate", "requires": "Standardised substantive indicators", "why": "Identifies heterogeneous project profiles and tests whether absorption-only clusters persist in richer specifications."},
    ]
    if year:
        rows.insert(2, {"priority": 3, "analysis": "Longitudinal/panel robustness", "scientific_value": "High", "feasibility": "Depends on repeated entities", "requires": f"Entity identifier plus {year}", "why": "Separates within-entity temporal change from stable between-entity differences."})
    if region:
        rows.append({"priority": len(rows) + 1, "analysis": "Spatial clustering and spatial regression", "scientific_value": "Medium–high", "feasibility": "Immediate for regional aggregates", "requires": f"{region}, defensible rate/measure and spatial weights", "why": "Tests whether regional patterns cluster geographically rather than treating mapped differences as independent."})
    for index, row in enumerate(rows, start=1):
        row["priority"] = index
    return pd.DataFrame(rows)


def _research_question_table(df: pd.DataFrame, protocol: dict[str, Any], result: ProtocolResult) -> pd.DataFrame:
    ranked, _ = rank_striking_findings(df, protocol, result)
    top_pair = (str(ranked.iloc[0].variable_1), str(ranked.iloc[0].variable_2)) if not ranked.empty else ("[MEASURE_1]", "[MEASURE_2]")
    year = protocol.get("year_column") if protocol.get("year_column") in df else next((c for c in df if "year" in str(c).casefold()), "[YEAR]")
    region = next((c for c in df if "region" in str(c).casefold()), "[REGION]")
    group = protocol.get("group_column") if protocol.get("group_column") in df else next((c for c in df if not pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique(dropna=True) <= 30), "[GROUP]")
    outcome = protocol.get("outcome") if protocol.get("outcome") in df and not _identifier_or_time_like(protocol.get("outcome"), df[protocol.get("outcome")]) else "[OUTCOME]"
    return pd.DataFrame([
        {"research_question": f"How strongly are {top_pair[0]} and {top_pair[1]} associated?", "recommended_method": "Spearman correlation with BH correction", "current_answer_status": "Partly answerable now", "safe_answer": f"The current scope estimates their association; verify construct overlap before interpreting it substantively."},
        {"research_question": f"How did {outcome} change across {year}?", "recommended_method": "Longitudinal trend; panel model if repeated entities exist", "current_answer_status": "Answerable if outcome/year are meaningful", "safe_answer": "Report direction and magnitude of temporal movement without treating time as its cause."},
        {"research_question": f"Does {outcome} differ across {group}?", "recommended_method": "Group comparison with effect size and multiplicity control", "current_answer_status": "Answerable after selecting a valid outcome", "safe_answer": "Describe adjusted/unadjusted differences and uncertainty; do not infer inherent group effects."},
        {"research_question": f"Which project characteristics best predict {outcome}?", "recommended_method": "Cross-validated predictive model comparison", "current_answer_status": "Answerable after selecting a valid outcome", "safe_answer": "Identify out-of-sample predictive contribution, not causal determinants."},
        {"research_question": "Do projects form stable empirical typologies based on absorption, scale, employment and innovation?", "recommended_method": "K-means/hierarchical/GMM/DBSCAN with stability checks", "current_answer_status": "Answerable with current numeric indicators", "safe_answer": "Describe reproducible profiles; cluster numbers are labels, not performance ranks."},
        {"research_question": f"Are values of {outcome} spatially clustered across {region}?", "recommended_method": "Choropleth, Moran’s I and LISA", "current_answer_status": "Answerable after regional aggregation", "safe_answer": "Identify spatial concentration while separating totals from rates and avoiding spatial causal claims."},
        {"research_question": "Which projects remain preferred when multiple criteria and uncertain weights are considered?", "recommended_method": "MAVT/TOPSIS/PROMETHEE II plus Monte Carlo rank acceptability", "current_answer_status": "Answerable after criteria/directions/weights are chosen", "safe_answer": "Report rankings as conditional on explicit value judgements and data quality."},
        {"research_question": "How sensitive are the principal findings to resampling, model specification and influential observations?", "recommended_method": "Monte Carlo/bootstrap and robustness suite", "current_answer_status": "Answerable after a primary model is specified", "safe_answer": "Report whether sign, magnitude and inference persist under defensible alternatives."},
    ])


def _methodology_outline_table(
    df: pd.DataFrame,
    protocol: dict[str, Any],
    result: ProtocolResult,
) -> pd.DataFrame:
    """Return a downloadable, paper-ordered methods checklist."""
    profile = scope_profile(df).iloc[0]
    outcome = protocol.get("outcome") or "Not yet selected"
    predictors = protocol.get("predictors") or []
    predictor_text = ", ".join(map(str, predictors)) if predictors else "Not yet selected"
    return pd.DataFrame([
        {
            "step": 1,
            "methods_subsection": "Design and unit of analysis",
            "current_setting": f"{int(profile.records):,} retained rows; confirm what one row represents.",
            "what_to_write": "Name the study design, population, programme context and unit represented by each row.",
            "why_it_matters": "Readers cannot interpret estimates unless the observational unit and design are explicit.",
        },
        {
            "step": 2,
            "methods_subsection": "Sample construction",
            "current_setting": f"Year range: {protocol.get('year_range')}; filters: {protocol.get('filters') or 'none recorded'}.",
            "what_to_write": "Report inclusion, exclusion, year, file, sheet, join and duplicate-handling rules.",
            "why_it_matters": "These choices define which observations the findings describe.",
        },
        {
            "step": 3,
            "methods_subsection": "Variables and operationalisation",
            "current_setting": f"Outcome: {outcome}; predictors: {predictor_text}.",
            "what_to_write": "Define every variable, unit, denominator, transformation, reference group and expected sign.",
            "why_it_matters": "A coefficient has no scientific meaning without a valid construct and measurement scale.",
        },
        {
            "step": 4,
            "methods_subsection": "Model and estimand",
            "current_setting": f"Algorithm: {result.algorithm}; equation: {protocol.get('equation') or 'not specified'}.",
            "what_to_write": "State the exact equation, estimator, target quantity and interpretation of every symbol.",
            "why_it_matters": "This identifies the question that the numerical estimate actually answers.",
        },
        {
            "step": 5,
            "methods_subsection": "Uncertainty and diagnostics",
            "current_setting": "Use the covariance, confidence-level, residual, fit, VIF and influence outputs produced by the selected module.",
            "what_to_write": "Report standard-error or resampling choices, assumptions, diagnostics and complete-case sample size.",
            "why_it_matters": "Uncertainty and model checks determine how much weight the estimate deserves.",
        },
        {
            "step": 6,
            "methods_subsection": "Robustness and validation",
            "current_setting": "Pre-specify defensible alternative samples, models, temporal windows and simulation settings.",
            "what_to_write": "Explain which alternatives were tested, why they are defensible and whether conclusions changed.",
            "why_it_matters": "Robustness distinguishes a persistent finding from a result tied to one convenient specification.",
        },
        {
            "step": 7,
            "methods_subsection": "Reproducibility",
            "current_setting": "The Research Chair bundle stores the filtered data, protocol, evidence, tables, seed and prompt library.",
            "what_to_write": "Archive the analytical sample, settings, software version, seed, repetitions and generated outputs.",
            "why_it_matters": "Another researcher should be able to reconstruct the reported analysis.",
        },
    ])


def _command_reply(
    action: str,
    protocol: dict[str, Any],
    result: ProtocolResult,
    evidence: pd.DataFrame,
) -> str:
    profile = result.tables.get("Scope profile", pd.DataFrame())
    row = profile.iloc[0] if not profile.empty else None
    records = int(row.records) if row is not None else 0
    variables = int(row.variables) if row is not None else 0
    numeric_variables = int(row.numeric_variables) if row is not None else 0
    table_descriptions = [
        f"{name} ({len(table):,} rows)"
        for name, table in result.tables.items() if table is not None and not table.empty
    ]
    opening = (
        f"I executed a data-grounded {action} on the saved analytical scope: "
        f"{records:,} records, {variables:,} variables and {numeric_variables:,} numeric variables."
    )
    details: list[str] = []
    correlations = result.tables.get("Correlation screening", pd.DataFrame())
    if not correlations.empty:
        strongest = correlations.iloc[0]
        details.append(
            f"The strongest screened monotonic association is {strongest.variable_1} versus "
            f"{strongest.variable_2} (Spearman ρ={float(strongest.spearman_rho):.3f}, "
            f"n={int(strongest.n):,}, p={float(strongest.p_value):.4g})."
        )
    trend = result.tables.get("Longitudinal results", pd.DataFrame())
    if not trend.empty and "year" in trend:
        years = pd.to_numeric(trend["year"], errors="coerce").dropna()
        if not years.empty:
            details.append(
                f"The longitudinal output covers {int(years.min())}–{int(years.max())} "
                f"across {years.nunique()} observed years."
            )
    fit = result.tables.get("OLS fit", pd.DataFrame())
    if not fit.empty:
        details.append(
            f"The HC3 OLS specification uses n={int(fit.iloc[0].n):,} complete observations "
            f"and has adjusted R²={float(fit.iloc[0].adjusted_r_squared):.3f}."
        )
    methods = result.tables.get("Methods found in selected PDFs", pd.DataFrame())
    if not methods.empty:
        details.append(
            "The selected PDF pages explicitly mention: "
            + ", ".join(methods.method.drop_duplicates().head(8)) + "."
        )
    produced = "Generated result tables: " + "; ".join(table_descriptions) + "."
    safeguards = (
        "These are computed results from the selected XLSX/CSV rows and columns. "
        "Correlations and temporal movements are not causal effects; a dependent variable and predictors "
        "must be explicitly selected before the app will estimate OLS."
    )
    limitations = str(protocol.get("limitations", "")).strip()
    if limitations:
        safeguards += f" Declared limitation: {limitations}"
    return "\n\n".join([opening, produced] + details + [safeguards])


def execute_natural_language_command(
    df: pd.DataFrame,
    question: str,
    protocol: dict[str, Any],
    current_result: ProtocolResult,
    evidence: pd.DataFrame,
) -> tuple[ProtocolResult, str]:
    """Execute bounded statistical commands against the already-saved scope.

    This is deliberately deterministic and free: it identifies an analytical
    intent, computes tables from the data, and then describes only those tables.
    It never treats free-form prose as arbitrary Python or silently invents a
    dependent variable.
    """
    if df.empty:
        return current_result, "No spreadsheet rows are available in the saved scope. Upload/select XLSX or CSV evidence and run the Research Command first."

    q = question.casefold().strip()
    mentioned = _mentioned_columns(question, df)
    numeric_all = list(df.select_dtypes(include=np.number).columns)
    mentioned_numeric = [c for c in mentioned if c in numeric_all]
    outcome = protocol.get("outcome") if protocol.get("outcome") in df else None
    predictors = [c for c in protocol.get("predictors", []) if c in df and c != outcome]
    year_column = protocol.get("year_column") if protocol.get("year_column") in df else None
    group_column = protocol.get("group_column") if protocol.get("group_column") in df else None
    aggregation = protocol.get("aggregation") or "Mean"
    equation = protocol.get("equation", "")

    paper_intent = any(term in q for term in [
        "run the analysis", "as in paper", "paper", "article", "publish", "full analysis",
        "γράψ", "δημοσί", "ανάλυση όπως", "τρέξε την ανάλυση", "εργασία",
    ])
    regression_intent = any(term in q for term in ["regression", "ols", "coefficient", "παλινδ", "συντελεστ"])
    trend_intent = any(term in q for term in ["trend", "through the years", "over time", "year", "χρον", "έτος", "ετ"])
    correlation_intent = any(term in q for term in ["correlation", "association", "relationship", "συσχέτ", "σχέση"])
    quality_intent = any(term in q for term in ["missing", "quality", "clean", "duplicate", "ελλιπ", "ποιότη", "διπλότυπ"])
    pdf_intent = any(term in q for term in ["pdf", "note", "literature", "method in", "θεωρ", "βιβλιο", "σημειώ"])
    striking_intent = any(term in q for term in [
        "most striking", "most important result", "strongest result", "main finding",
        "headline result", "most remarkable", "key finding", "πιο εντυπωσιακ",
        "σημαντικότερο αποτέλεσμα", "ισχυρότερο αποτέλεσμα", "κύριο εύρημα",
    ])
    monte_carlo_intent = any(term in q for term in ["monte carlo", "bootstrap simulation", "προσομοίωση monte", "μοντε καρλο"])
    conclusion_intent = any(term in q for term in ["safely conclude", "cannot conclude", "can i conclude", "what can i conclude", "can i not conclude", "what can i not conclude", "safe conclusion", "τι μπορώ να συμπεράνω", "δεν μπορώ να συμπεράνω"])
    limitation_intent = any(term in q for term in ["limitation", "limitations section", "περιορισμ", "αδυναμί"])
    further_intent = any(term in q for term in ["further analysis", "additional analysis", "further research", "future research", "next analysis", "επόμενη ανάλυση", "περαιτέρω έρευνα"])
    research_question_intent = any(term in q for term in ["research questions and", "propose research questions", "generate research questions", "ερευνητικά ερωτήματα", "research question proposals"])
    methodology_outline_intent = any(term in q for term in ["outline of the methodology", "methodology outline", "methodology used", "methods outline", "περίγραμμα μεθοδολογ"])
    results_outline_intent = any(term in q for term in ["outline of the results", "results outline", "result section outline", "περίγραμμα αποτελεσμ"])
    pdf_methodology_intent = any(term in q for term in ["copy the methodology", "replicate the methodology", "methodology of this paper", "extract the methodology", "μεθοδολογία του άρθρου", "αντιγραφή μεθοδολογ"])
    equation_audit_intent = any(term in q for term in ["check this equation", "audit this equation", "equation correctness", "execute this equation", "check this algorithm", "audit this algorithm", "execute this algorithm", "mathematical correctness"])

    if striking_intent:
        ranked, context = rank_striking_findings(df, protocol, current_result)
        result = _result_copy(current_result, "Ranked headline-finding analysis")
        result.tables["Scope profile"] = scope_profile(df)
        result.tables["Descriptive statistics"] = _descriptive_table(df, list(df.select_dtypes(include=np.number).columns))
        result.tables["Variable missingness"] = _missingness_table(df)
        result.tables["Ranked statistical findings"] = ranked.head(100)
        result.comments.append(
            "Headline findings exclude apparent identifiers, codes and time co-ordinates and require adequate coverage and variation."
        )
        result.comments.append(
            "Ranking is an exploratory salience screen, not a substitute for theory, identification, multiplicity control or external validation."
        )
        return result, _striking_reply(df, protocol, current_result, ranked, context)

    if conclusion_intent:
        claims = _claim_matrix(df, protocol, current_result)
        result = _result_copy(current_result, "Permitted-claim assessment")
        result.tables["Permitted and prohibited claims"] = claims
        safe = claims[claims.claim_status.str.startswith("Safe")]
        unsafe = claims[claims.claim_status.str.startswith("Not safe")]
        reply = "**What can be concluded safely**\n\n" + "\n".join(f"- {row.claim} Reason: {row.reason}" for row in safe.itertuples())
        reply += "\n\n**What cannot be concluded**\n\n" + "\n".join(f"- {row.claim} Reason: {row.reason}" for row in unsafe.itertuples())
        reply += "\n\nThe complete permitted/prohibited claim matrix has been added to the downloadable results."
        return result, reply

    if limitation_intent:
        limitations_table = _limitations_table(df, protocol)
        result = _result_copy(current_result, "Evidence-grounded limitations assessment")
        result.tables["Paper limitations"] = limitations_table
        paragraphs = "\n\n".join(str(value) for value in limitations_table.paper_ready_statement)
        reply = "**Paper-ready limitations section**\n\n" + paragraphs
        reply += "\n\nEach statement is tied to the current sample or design and is included in the new Paper limitations table."
        return result, reply

    if further_intent:
        roadmap = _further_analysis_table(df, protocol, current_result)
        result = _result_copy(current_result, "Prioritised further-analysis roadmap")
        result.tables["Further analysis roadmap"] = roadmap
        recommendations = "\n".join(
            f"{int(row.priority)}. **{row.analysis}** — {row.why} Required: {row.requires}"
            for row in roadmap.itertuples()
        )
        reply = "**Prioritised further analysis and research agenda**\n\n" + recommendations
        reply += "\n\nThe ranking separates analyses feasible with the current data from those that depend on a valid outcome, repeated entities or spatial structure."
        return result, reply

    if research_question_intent:
        questions = _research_question_table(df, protocol, current_result)
        result = _result_copy(current_result, "Research-question and answer development")
        result.tables["Research question proposals"] = questions
        reply = "**Research questions supported by the current data structure**\n\n" + "\n".join(
            f"{index}. {row.research_question} **Method:** {row.recommended_method}. **Status:** {row.current_answer_status}. **Safe answer form:** {row.safe_answer}"
            for index, row in enumerate(questions.itertuples(), start=1)
        )
        return result, reply

    if methodology_outline_intent:
        scope = scope_profile(df).iloc[0]
        methodology = _methodology_outline_table(df, protocol, current_result)
        result = _result_copy(current_result, "Methods-section outline")
        result.tables["Methodology outline"] = methodology
        reply = (
            "**Methodology outline actually supported by the saved protocol**\n\n"
            f"1. **Design and unit of analysis:** State the design and confirm what one of the {int(scope.records):,} rows represents.\n"
            f"2. **Sample construction:** Report the selected variables, year range {protocol.get('year_range')}, row filters and exclusions.\n"
            f"3. **Operationalisation:** Define the outcome `{protocol.get('outcome') or 'not yet selected'}`, predictors {protocol.get('predictors') or 'not yet selected'}, units and transformations.\n"
            f"4. **Equation:** `{protocol.get('equation') or 'not specified'}`. Define every symbol and estimand.\n"
            f"5. **Primary estimator:** {current_result.algorithm}. State covariance/uncertainty settings exactly.\n"
            "6. **Diagnostics:** Report missingness, sample size, residual/fit checks, multicollinearity and influential observations where applicable.\n"
            "7. **Robustness:** Compare defensible specifications, temporal windows, missing-data rules and simulation settings.\n"
            "8. **Reproducibility:** Preserve the filtered dataset, protocol, seed, repetitions, software version and every exported table."
        )
        reply += "\n\nThe same outline has been added as a downloadable Methodology outline table, including what to write and why each step matters."
        return result, reply

    if results_outline_intent:
        guide = build_output_guide(current_result.tables)
        result = _result_copy(current_result, "Results-section outline")
        result.tables["Results output guide"] = guide
        sections = []
        for index, row in enumerate(guide.itertuples(index=False), start=1):
            sections.append(f"{index}. **{row.output}:** {row.plain_language_summary} Report it because {row.why_it_is_used} Do not claim: {row.what_it_does_not_mean}")
        reply = "**Results-section outline**\n\n" + "\n\n".join(sections)
        reply += "\n\nPlace descriptive evidence before primary estimates, then diagnostics, robustness and secondary/exploratory findings."
        return result, reply

    if pdf_methodology_intent:
        methods = _method_evidence_table(evidence)
        result = _result_copy(current_result, "PDF methodology extraction and replication audit")
        if not methods.empty:
            methods = methods.copy()
            methods["replication_status"] = methods.method.map(lambda value: "Supported in a specialist dashboard module" if value in ["OLS / linear regression", "Panel fixed effects", "Monte Carlo / simulation", "Clustering", "Spatial analysis", "MCDA", "Difference-in-differences", "Instrumental variables"] else "Requires manual implementation review")
            result.tables["PDF methodology extraction"] = methods
        if evidence.empty:
            return result, "No PDF pages are saved in the current evidence scope, so no paper methodology can be extracted or replicated."
        detected = ", ".join(methods.method.drop_duplicates()) if not methods.empty else "no named supported estimator"
        reply = (
            f"**Methodology extraction result**\n\nThe selected PDF evidence contains {len(evidence):,} page(s). Detected methods: {detected}. "
            "The new extraction table records document, page, snippet and replication status.\n\n"
            "**Replication rule:** the app may reproduce an implemented estimator only after the paper's outcome, predictors, transformations, sample restrictions, covariance rule and diagnostics are mapped to actual spreadsheet columns. Missing elements are reported as deviations; they are never invented. "
            "A textual method mention alone is insufficient for numerical replication."
        )
        return result, reply

    if equation_audit_intent:
        equation = protocol.get("equation", "").strip()
        expression = protocol.get("derived_expression", "").strip()
        rows = [
            {"audit_item": "Equation supplied", "status": "Present" if equation else "Missing", "explanation": equation or "No equation is saved."},
            {"audit_item": "Outcome mapped", "status": "Mapped" if outcome else "Missing", "explanation": outcome or "Select a substantive outcome."},
            {"audit_item": "Predictors mapped", "status": "Mapped" if predictors else "Missing", "explanation": ", ".join(predictors) if predictors else "Select one or more predictors."},
            {"audit_item": "Computable expression", "status": "Present" if expression else "Not requested", "explanation": expression or "The LaTeX equation is documentation unless a safe derived expression is supplied."},
            {"audit_item": "Causal identification", "status": "Not established by equation alone", "explanation": "An equation specifies a model; causal interpretation additionally requires design, timing and identification assumptions."},
            {"audit_item": "Arbitrary algorithm execution", "status": "Blocked unless implemented", "explanation": "Free-form prose or code is documented and checked, but only validated dashboard estimators are executed."},
        ]
        audit = pd.DataFrame(rows)
        result = _result_copy(current_result, "Equation and algorithm audit")
        result.tables["Equation and algorithm audit"] = audit
        reply = "**Equation/algorithm audit**\n\n" + "\n".join(f"- **{row.audit_item}: {row.status}.** {row.explanation}" for row in audit.itertuples())
        reply += "\n\nThis is a structural correctness audit. A mathematical expression can be computed only through the restricted derived-variable engine; unsupported estimators are not simulated or represented as validated."
        return result, reply

    if monte_carlo_intent:
        if not outcome or not predictors:
            result = _result_copy(current_result, "Monte Carlo request — variables required")
            return result, (
                "A Monte Carlo OLS simulation was not executed because the saved protocol does not contain both an explicit outcome and at least one predictor. "
                "Select a substantively meaningful Outcome / principal measure and Predictor set, press Run Research Command, then repeat the request. "
                "The app will not guess a dependent variable."
            )
        repetitions_match = re.search(r"([\d,]+)\s*(?:replications|repetitions|simulations|draws|επαναλήψεις)", q)
        seed_match = re.search(r"seed\s*[:=]?\s*(\d+)", q)
        simulations = int(repetitions_match.group(1).replace(",", "")) if repetitions_match else 2_000
        simulations = int(np.clip(simulations, 100, 20_000))
        seed = int(seed_match.group(1)) if seed_match else 42
        method = "Residual bootstrap" if "residual" in q else "Parametric normal" if "parametric" in q or "normal simulation" in q else "Wild bootstrap"
        from analytics_core import monte_carlo_ols
        summary, draws, fit = monte_carlo_ols(
            df, outcome, predictors, simulations=simulations, method=method, seed=seed,
        )
        result = _result_copy(current_result, f"Monte Carlo OLS — {method}")
        result.tables["Monte Carlo summary"] = summary
        result.tables["Monte Carlo draws"] = draws
        result.tables["Monte Carlo fit and settings"] = fit
        result.comments.append(
            f"Monte Carlo OLS used {simulations:,} reproducible {method.lower()} draws with seed {seed}."
        )
        result.comments.append(
            "Simulation measures uncertainty conditional on the selected model and resampling mechanism; it does not correct confounding, measurement error or an invalid outcome/predictor choice."
        )
        interval_columns = [c for c in summary if c.startswith("ci_")]
        low_column = next((c for c in interval_columns if c.endswith("_low")), None)
        high_column = next((c for c in interval_columns if c.endswith("_high")), None)
        statements = []
        for _, row in summary[summary.term != "const"].head(6).iterrows():
            low = row[low_column] if low_column else np.nan
            high = row[high_column] if high_column else np.nan
            statements.append(
                f"`{row['term']}`: OLS estimate {float(row['ols_estimate']):.4g}; simulated 95% interval "
                f"[{float(low):.4g}, {float(high):.4g}]; probability positive {100 * float(row['probability_positive']):.1f}%"
            )
        reply = (
            f"**Monte Carlo analysis executed**\n\nMethod: {method}; replications: {simulations:,}; seed: {seed}; "
            f"complete observations: {int(fit.iloc[0].complete_observations):,}.\n\n"
            + "\n\n".join(statements)
            + "\n\n**How to interpret it.** An interval entirely above zero indicates a stable positive sign under this simulation design; an interval entirely below zero indicates a stable inverse sign; an interval crossing zero indicates that the sign is not stable. "
              "These are uncertainty results for the stated OLS model, not proof of causality. The full summary, every simulation draw and all settings are now included in the XLSX and Research Chair bundle."
        )
        return result, reply

    if regression_intent and not paper_intent:
        if not outcome or not predictors:
            result = execute_protocol(df, "Descriptive profile", equation=equation)
            reply = _command_reply("pre-regression data audit", protocol, result, evidence)
            reply += "\n\nOLS was not estimated because choosing the dependent variable is a scientific decision. Select Outcome / principal measure and at least one Predictor, press Run Research Command, and ask again."
            return result, reply
        result = execute_protocol(df, "OLS specification", outcome, predictors, year_column, group_column, aggregation, equation)
        return result, _command_reply("HC3 OLS specification", protocol, result, evidence)

    if trend_intent and not paper_intent:
        if not year_column:
            result = execute_protocol(df, "Descriptive profile", equation=equation)
            reply = _command_reply("descriptive audit", protocol, result, evidence)
            reply += "\n\nA longitudinal table was not generated because no valid year/date variable is saved. Select the year variable and rerun the command."
            return result, reply
        measures = mentioned_numeric or list(dict.fromkeys(([outcome] if outcome else []) + predictors)) or numeric_all
        measures = [c for c in measures if c != year_column][:12]
        result = execute_protocol(df, "Longitudinal trend", measures[0] if measures else None, measures[1:], year_column, group_column, aggregation, equation)
        return result, _command_reply("longitudinal trend analysis", protocol, result, evidence)

    if correlation_intent and not paper_intent:
        measures = mentioned_numeric or list(dict.fromkeys(([outcome] if outcome else []) + predictors)) or numeric_all[:25]
        if len(measures) < 2:
            result = execute_protocol(df, "Descriptive profile", equation=equation)
            return result, _command_reply("descriptive audit", protocol, result, evidence) + "\n\nAt least two numeric variables are required for correlation screening."
        result = execute_protocol(df, "Correlation screening", measures[0], measures[1:], year_column, group_column, aggregation, equation)
        return result, _command_reply("Spearman correlation screening", protocol, result, evidence)

    if quality_intent and not paper_intent:
        result = execute_protocol(df, "Descriptive profile", equation=equation)
        return result, _command_reply("data-quality and missingness audit", protocol, result, evidence)

    if pdf_intent and not paper_intent:
        result = _result_copy(current_result, "PDF method evidence review")
        methods = _method_evidence_table(evidence)
        if not methods.empty:
            result.tables["Methods found in selected PDFs"] = methods
        reply = _command_reply("selected-PDF method review", protocol, result, evidence)
        if evidence.empty:
            reply += "\n\nNo PDF pages are saved in the current evidence scope."
        elif methods.empty:
            reply += "\n\nThe selected pages were searched, but no supported method label was detected. Inspect the downloadable page evidence for terminology not covered by the deterministic dictionary."
        return result, reply

    # Paper/full-analysis commands and otherwise-unspecified questions receive
    # a concrete baseline analysis rather than generic writing advice.
    result = execute_protocol(df, "Descriptive profile", equation=equation)
    result.algorithm = "Comprehensive paper-ready baseline"
    correlation_variables = mentioned_numeric or list(dict.fromkeys(([outcome] if outcome else []) + predictors)) or numeric_all[:25]
    if len(correlation_variables) >= 2:
        correlations, total = _correlation_table(df, correlation_variables)
        if not correlations.empty:
            result.tables["Correlation screening"] = correlations
            result.comments.append("Spearman screening is exploratory and does not establish causation.")
        if total > 25:
            result.comments.append(f"Correlation screening was bounded to the first 25 of {total} candidate variables.")
    if year_column:
        measures = [c for c in (mentioned_numeric or list(dict.fromkeys(([outcome] if outcome else []) + predictors)) or numeric_all) if c != year_column][:12]
        trend = _longitudinal_table(df, measures, year_column, group_column, aggregation)
        if not trend.empty:
            result.tables["Longitudinal results"] = trend
            result.comments.append("Longitudinal movement is descriptive without a defensible identification strategy.")
    if outcome and predictors:
        ols = execute_protocol(df, "OLS specification", outcome, predictors, year_column, group_column, aggregation, equation)
        for name in ["OLS coefficients", "OLS fit"]:
            if name in ols.tables:
                result.tables[name] = ols.tables[name]
        result.comments.extend(comment for comment in ols.comments if comment not in result.comments)
    methods = _method_evidence_table(evidence)
    if not methods.empty:
        result.tables["Methods found in selected PDFs"] = methods
    action = "comprehensive paper-ready baseline" if paper_intent else "evidence-grounded exploratory analysis"
    return result, _command_reply(action, protocol, result, evidence)


def ollama_models(endpoint: str = "http://127.0.0.1:11434", timeout: float = .35) -> list[str]:
    import requests
    try:
        response = requests.get(f"{endpoint.rstrip('/')}/api/tags", timeout=timeout)
        response.raise_for_status()
        return [item["name"] for item in response.json().get("models", []) if item.get("name")]
    except Exception:
        return []


def ollama_reply(
    question: str,
    protocol: dict[str, Any],
    result: ProtocolResult,
    evidence: pd.DataFrame,
    model: str,
    endpoint: str = "http://127.0.0.1:11434",
    timeout: int = 120,
) -> str:
    import requests
    context_tables = "\n\n".join(f"TABLE: {name}\n{_compact_table(table)}" for name, table in result.tables.items())
    prompt = f"""You are an academic research-methods assistant. Use only the supplied context. Do not invent results or citations. Distinguish association, prediction and causality. Write equations in LaTeX delimiters. State limitations explicitly. Answer in the language of the question.

PROTOCOL
{json.dumps(protocol, ensure_ascii=False, default=str)}

RESULTS
{context_tables[:18000]}

SELECTED PDF EVIDENCE
{evidence_text(evidence, 14000)}

QUESTION
{question}
"""
    response = requests.post(
        f"{endpoint.rstrip('/')}/api/generate",
        json={"model": model, "prompt": prompt, "stream": False, "options": {"temperature": .15}},
        timeout=timeout,
    )
    response.raise_for_status()
    return str(response.json().get("response", "")).strip()


def dataframe_markdown(table: pd.DataFrame, max_rows: int = 20) -> str:
    if table is None or table.empty:
        return "_No results generated._"
    show = table.head(max_rows).copy()
    columns = [str(c) for c in show.columns]
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in show.itertuples(index=False, name=None):
        cells = [str(value).replace("|", "\\|").replace("\n", " ") for value in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_paper_blueprint(
    protocol: dict[str, Any],
    result: ProtocolResult,
    evidence: pd.DataFrame,
    reply: str = "",
) -> str:
    question = protocol.get("research_question") or "[Insert one principal research question]"
    title = protocol.get("working_title") or "Research paper blueprint"
    steps = protocol.get("steps") or "Document preprocessing, estimation, diagnostics and robustness in execution order."
    limitations = protocol.get("limitations") or "State sampling, measurement, missing-data, specification and causal-identification limitations."
    tables = []
    for name, table in result.tables.items():
        tables.append(f"### {name}\n\n{dataframe_markdown(table)}")
    sources = "\n".join(f"- {row.document}, p. {row.page}" for row in evidence.drop_duplicates(["document", "page"]).itertuples()) or "- No PDF pages selected."
    guide = build_output_guide(
        result.tables,
        ["Selected longitudinal evidence chart"] if not result.tables.get("Longitudinal results", pd.DataFrame()).empty else [],
    )
    guide_text = output_guide_markdown(guide).replace("# Output interpretation guide", "## How to read every table and chart", 1)
    return f"""# {title}

## Proposed contribution

Use the selected primary data and documentary evidence to answer the stated question with a transparent, reproducible protocol. Originality must arise from the question, data, identification and comparison—not from the software alone.

## Research question

{question}

## Hypotheses and theoretical expectations

Translate the research question into directional or non-directional hypotheses before interpreting significance. Connect each hypothesised mechanism to an observable variable and an expected sign or pattern.

## Data and analytical scope

{dataframe_markdown(result.tables.get('Scope profile', pd.DataFrame()))}

Explain the unit of observation, inclusion and exclusion rules, time coverage, transformations, missing-data handling and any joins. The exported filtered dataset is the exact analytical scope.

## Algorithm and reproducible steps

**Algorithm:** {result.algorithm}

{steps}

## Equation and operationalisation

$$
{result.equation or r'Y_i = \beta_0 + \sum_{k=1}^{K}\beta_k X_{ki} + \varepsilon_i'}
$$

Executed safe expression: `{result.executed_expression or 'None'}`

Define every symbol, unit, transformation, reference category, aggregation and expected coefficient interpretation.

## Results to report

{chr(10).join(tables)}

Report point estimates together with uncertainty, sample size, diagnostics and substantive magnitude. Do not select models solely because they return smaller p-values.

## Interpretation

{reply or 'Interpret the generated tables in relation to the research question, theory and units of measurement.'}

{guide_text}

## Robustness and validation plan

1. Re-estimate the primary specification under defensible missing-data and covariance rules.
2. Test sensitivity to influential observations, alternative operationalisations and temporal windows.
3. Compare model families only where they answer the same estimand.
4. Preserve seeds, software versions, selected pages, filters and the exported analytical dataset.
5. Distinguish exploratory, confirmatory, predictive and causal claims.

## Limitations

{limitations}

## Recommended paper structure

1. Introduction: problem, gap, question, contribution and principal finding.
2. Literature and theory: mechanisms and hypotheses, not a catalogue of sources.
3. Data and methods: provenance, sample construction, variables, equation, assumptions and reproducibility.
4. Results: descriptive evidence, primary model, diagnostics and robustness.
5. Discussion: theoretical and policy meaning, comparisons and boundary conditions.
6. Conclusion: answer, contribution, limitations and next research step.

## Selected documentary evidence

{sources}

Selected PDF passages are research notes, not automatically verified quotations. Check exact wording and bibliographic metadata in the original documents before submission.
"""


def docx_bytes(markdown: str) -> bytes:
    try:
        from docx import Document
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Word report export requires python-docx. Install the bundled requirements.") from exc
    document = Document()
    for raw in markdown.splitlines():
        line = raw.strip()
        if not line:
            document.add_paragraph()
        elif line.startswith("# "):
            document.add_heading(line[2:], 0)
        elif line.startswith("## "):
            document.add_heading(line[3:], 1)
        elif line.startswith("### "):
            document.add_heading(line[4:], 2)
        elif re.match(r"^\d+\. ", line):
            document.add_paragraph(re.sub(r"^\d+\. ", "", line), style="List Number")
        elif line.startswith("- "):
            document.add_paragraph(line[2:], style="List Bullet")
        elif line.startswith("|") or line.startswith("$$"):
            document.add_paragraph(line)
        else:
            document.add_paragraph(line.replace("**", ""))
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def research_bundle(
    scoped_data: pd.DataFrame,
    protocol: dict[str, Any],
    result: ProtocolResult,
    evidence: pd.DataFrame,
    blueprint: str,
) -> bytes:
    charts = ["Selected longitudinal evidence chart"] if not result.tables.get("Longitudinal results", pd.DataFrame()).empty else []
    guide = build_output_guide(result.tables, charts)
    guide_markdown = output_guide_markdown(guide)
    prompts = prompt_library()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "README.txt",
            "Free/offline Research Command Chair bundle. Every result is conditional on the saved scope and protocol.\n\n"
            "START HERE:\n"
            "1. Open OUTPUT_INTERPRETATION_GUIDE.md for a plain-language explanation of every table and chart.\n"
            "2. Open research_command_results.xlsx; the Output guide sheet explains purpose, reading, meaning, limitations and next steps.\n"
            "3. Use makryvelios_prompt_library.md for copy-ready questions across all dashboard modules.\n"
            "4. Check protocol.json before reporting results, because it records the exact variables, filters, equation and settings.\n"
            "5. Statistical association, prediction and simulation do not automatically establish causality.\n"
        )
        archive.writestr("protocol.json", json.dumps(protocol, ensure_ascii=False, indent=2, default=str))
        archive.writestr("paper_blueprint.md", blueprint)
        archive.writestr("paper_blueprint.docx", docx_bytes(blueprint))
        archive.writestr("OUTPUT_INTERPRETATION_GUIDE.md", guide_markdown)
        archive.writestr("output_interpretation_guide.csv", guide.to_csv(index=False).encode("utf-8-sig"))
        archive.writestr("makryvelios_prompt_library.md", prompt_library_markdown(prompts))
        archive.writestr("makryvelios_prompt_library.csv", prompts.to_csv(index=False).encode("utf-8-sig"))
        archive.writestr("filtered_analytical_data.csv", scoped_data.to_csv(index=False).encode("utf-8-sig"))
        archive.writestr("selected_pdf_evidence.csv", evidence.to_csv(index=False).encode("utf-8-sig"))
        archive.writestr("selected_pdf_evidence.txt", evidence_text(evidence, 100_000))
        for name, table in result.tables.items():
            safe = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_").lower()
            archive.writestr(f"tables/{safe}.csv", table.to_csv(index=False).encode("utf-8-sig"))
        workbook = io.BytesIO()
        with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
            scoped_data.head(1_048_000).to_excel(writer, sheet_name="Filtered data", index=False)
            evidence.drop(columns=["text"], errors="ignore").to_excel(writer, sheet_name="PDF evidence index", index=False)
            guide.to_excel(writer, sheet_name="Output guide", index=False)
            prompts.to_excel(writer, sheet_name="Prompt library", index=False)
            for number, (name, table) in enumerate(result.tables.items(), start=1):
                sheet = re.sub(r"[\\/*?:\[\]]", "_", name)[:25] + f"_{number}"
                table.head(1_048_000).to_excel(writer, sheet_name=sheet, index=False)
        archive.writestr("research_command_results.xlsx", workbook.getvalue())
    return buffer.getvalue()
