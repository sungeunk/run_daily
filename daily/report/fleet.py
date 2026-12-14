"""Render a compact multi-machine daily digest as email-safe HTML."""

from __future__ import annotations

import datetime as dt
import html
import re
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import quote, urlencode, urlparse

from common.urls import daily_artifact_base_url, normalize_daily_report_url


_TABLE_STYLE = "border-collapse:collapse;width:100%;font-size:13px"
_CELL_STYLE = "border:1px solid #d1d5db;padding:7px;text-align:left;vertical-align:top"
_NUM_CELL_STYLE = f"{_CELL_STYLE};text-align:right;font-variant-numeric:tabular-nums"
_HEADER_STYLE = f"{_CELL_STYLE};background:#f3f4f6"


def _td(value: object, *, numeric: bool = False, attrs: str = "") -> str:
    style = _NUM_CELL_STYLE if numeric else _CELL_STYLE
    class_attr = ' class="num"' if numeric else ""
    return f'<td{class_attr} style="{style}"{attrs}>{value}</td>\n'


def _th(value: str, *, attrs: str = "") -> str:
    return f'<th style="{_HEADER_STYLE}"{attrs}>{value}</th>\n'


def _text(value: object) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _status_dot(status: object) -> str:
    value = str(status or "unknown").lower()
    icon = {
        "green": "🟢",
        "success": "🟢",
        "yellow": "🟡",
        "red": "🔴",
        "failed": "🔴",
        "incomplete": "🟡",
        "missing": "⚪",
    }.get(value, "⚪")
    return (
        f'<span title="{_text(value)}" aria-label="{_text(value)}">{icon}</span>'
    )


def _viewer_url(base_url: str, run_id: object) -> str:
    if "?" in base_url:
        return f"{base_url}&{urlencode({'run_id': str(run_id)})}"
    return f"{base_url.rstrip('/')}/?{urlencode({'run_id': str(run_id)})}"


def _html_report_url(row: Mapping[str, Any]) -> str:
    value = str(row.get("html_report_url") or "")
    parsed = urlparse(value)
    return normalize_daily_report_url(value) if parsed.scheme in {"http", "https"} and parsed.netloc else ""


def _fallback_html_report_url(base_url: str, row: Mapping[str, Any]) -> str:
    parsed = urlparse(base_url)
    report_file = str(row.get("report_file") or "")
    machine = str(row.get("machine") or "")
    match = re.fullmatch(r"daily\.(\d{8}_\d{4})\.summary\.json", report_file)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or match is None or not machine:
        return ""
    stamp = match.group(1)
    return (
        f"{daily_artifact_base_url(base_url)}/{quote(machine, safe='')}/"
        f"{stamp[:4]}.{stamp[4:6]}/daily.{stamp}.html"
    )


def _details_link(viewer_base_url: str, row: Mapping[str, Any],
                  html_report_base_url: str) -> str:
    report_url = _html_report_url(row)
    if not report_url:
        report_url = _fallback_html_report_url(html_report_base_url, row)
    if report_url:
        url = html.escape(report_url, quote=True)
        return f'<a href="{url}" style="color:#075985">HTML report</a>'
    return ""


def _artifact_links(viewer_base_url: str, row: Mapping[str, Any],
                    html_report_base_url: str) -> str:
    links = [
        link for link in (
            _details_link(viewer_base_url, row, html_report_base_url),
            _raw_log_link(html_report_base_url, row),
        ) if link
    ]
    return "<br>".join(links)


def _raw_log_link(base_url: str, row: Mapping[str, Any]) -> str:
    rawlog_path = str(row.get("rawlog_path") or "")
    prefixes = ("/mnt/hdd/daily/data/", "/var/www/html/daily/")
    matched = next(
        (prefix for prefix in prefixes if rawlog_path.startswith(prefix)),
        None,
    )
    if not base_url or matched is None:
        return ""
    relative = quote(rawlog_path.removeprefix(matched), safe="/")
    url = html.escape(f"{daily_artifact_base_url(base_url)}/{relative}", quote=True)
    return f'<a href="{url}" style="color:#075985">Raw log</a>'


def _format_timestamp(value: object) -> str:
    if value is None:
        return "-"
    text = str(value).replace("Z", "+00:00")
    try:
        return dt.datetime.fromisoformat(text).strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return str(value)[:16].replace("T", " ")


def _format_duration(value: object) -> str:
    try:
        seconds = max(0, int(float(value or 0)))
    except (TypeError, ValueError):
        return "-"
    return f"{seconds // 60}m"


def _machine_rows(machines: Sequence[Mapping[str, Any]], viewer_base_url: str,
                  html_report_base_url: str) -> str:
    rows = []
    for row in machines:
        status = str(row.get("status") or "unknown")
        series = "-" if status == "missing" else (
            f'Total: {int(row.get("series_total") or 0)} / '
            f'Skip: {int(row.get("series_skipped") or 0)} / '
            f'Success: {int(row.get("series_success") or 0)} / '
            f'Failed: {int(row.get("series_failed") or 0)}'
        )
        performance = row.get("performance")
        regression_count = (
            int(performance.get("regressed", 0))
            if isinstance(performance, Mapping) else 0
        )
        try:
            unresolved = int(row.get("unresolved_regressions") or 0)
            confirmed = int(row.get("confirmed_regressions") or 0)
        except (TypeError, ValueError):
            unresolved = confirmed = 0
        # A passing run still needs attention while any regression is open;
        # one that persisted beyond the series' normal fluctuation is red.
        if status == "success" and confirmed:
            status = "red"
        elif status == "success" and (regression_count or unresolved):
            status = "yellow"
        rows.append(
            "<tr>"
            f'{_td(_text(row.get("machine")))}'
            f'{_td(_status_dot(status))}'
            f'{_td(_text(_format_timestamp(row.get("ts"))), numeric=True)}'
            f'{_td(_text(_format_duration(row.get("duration_sec"))), numeric=True)}'
            f'{_td(_text(row.get("ov_version") or "-"))}'
            f'{_td(_text(series), numeric=True)}'
            f'{_td(regression_count, numeric=True)}'
            f'{_td(_text(row.get("unresolved_regressions", "-")), numeric=True)}'
            f'{_td(_artifact_links(viewer_base_url, row, html_report_base_url))}'
            "</tr>"
        )
    return "\n".join(rows)


def _issue_rows(issues: Sequence[Mapping[str, Any]], viewer_base_url: str,
                html_report_base_url: str) -> str:
    def attention_reason(outcome: object) -> str:
        labels = {
            "failed": "Test assertion failed",
            "error": "Test execution error",
            "timeout": "Test timed out",
        }
        return labels.get(str(outcome or "").lower(), "Test requires investigation")

    rows = []
    for issue in issues:
        model = issue.get("model") or "-"
        precision = issue.get("precision") or "-"
        last_good_url = _html_report_url({"html_report_url": issue.get("last_good_html_report_url")})
        last_good_link = (
            f'<a href="{html.escape(last_good_url, quote=True)}" style="color:#075985">HTML report</a>'
            if issue.get("last_good_run_id") and last_good_url else ""
        )
        raw_log_link = _raw_log_link(html_report_base_url, issue)
        rows.append(
            "<tr>"
            f'{_td(_text(issue.get("machine")))}'
            f'{_td(_text(f"{model} / {precision}"))}'
            f'{_td(_text(attention_reason(issue.get("outcome"))))}'
            f'{_td(last_good_link)}'
            f'{_td(raw_log_link)}'
            "</tr>"
        )
    return "\n".join(rows)


def _regression_rows(rows: Sequence[Mapping[str, Any]], viewer_base_url: str,
                     html_report_base_url: str, *, lifecycle: bool = False) -> str:
    def latency_mode(value: object) -> str:
        labels = {
            "1st": "First token latency",
            "2nd": "Second token latency",
            "1st-infer": "First token inference latency",
            "2nd-infer": "Second token inference latency",
        }
        return labels.get(str(value), str(value or "-"))

    def measurement(value: object, unit: object) -> str:
        try:
            return f"{float(value):.3f} {unit or ''}".strip()
        except (TypeError, ValueError):
            return "-"

    rendered = []
    for row in rows:
        improvement = row.get("improvement_pct")
        try:
            regression_pct = -float(improvement) * 100
            if regression_pct > 0:
                change_color = "#b91c1c"
                change_label = "regression"
            elif regression_pct < 0:
                change_color = "#15803d"
                change_label = "improvement"
            else:
                change_color = "#6b7280"
                change_label = "no change"
            change = (
                f'<span title="{change_label}" aria-label="{change_label}" '
                f'style="color:{change_color};font-weight:600">'
                f'{regression_pct:.1f}%</span>'
            )
        except (TypeError, ValueError):
            regression_pct = None
            change = "-"
        unit = row.get("unit") or ""
        baseline = measurement(row.get("baseline_value"), unit)
        current = measurement(row.get("current_value"), unit)
        in_token = int(row.get("in_token") or 0)
        out_token = int(row.get("out_token") or 0)
        tokens = f"in: {in_token} / out: {out_token}"
        machine_sort = _text(row.get("machine"))
        model_sort = _text(row.get("model"))
        precision_sort = _text(row.get("precision"))
        mode_sort = _text(row.get("exec_mode"))
        regression_sort = regression_pct if regression_pct is not None else ""
        baseline_sort = _text(row.get("baseline_value"))
        current_sort = _text(row.get("current_value"))
        machine_attr = f' data-sort="{machine_sort}"'
        model_attr = f' data-sort="{model_sort}"'
        precision_attr = f' data-sort="{precision_sort}"'
        tokens_attr = f' data-sort="{in_token * 1000000 + out_token}"'
        mode_attr = f' data-sort="{mode_sort}"'
        regression_attr = f' data-sort="{regression_sort}"'
        baseline_attr = f' data-sort="{baseline_sort}"'
        current_attr = f' data-sort="{current_sort}"'
        follow_up = ""
        if lifecycle:
            labels = {
                "new": "New",
                "ongoing": "Ongoing",
                "recovery_pending": "Recovery pending (1/2)",
                "recovered": "Recovered (2/2)",
                "fluctuation": "Within normal fluctuation",
                "unknown": "Unknown - not cleared",
            }
            follow_up = (
                f'{_td(_text("Ongoing - confirmed" if row.get("confirmed") else labels.get(str(row.get("status")), "Unknown")))}'
                f'{_td(_text(row.get("baseline_ov_version") or "-") + "<br>" + _text(row.get("reference_source") or "stored reference"))}'
                f'{_td(_text(row.get("first_bad_ov_version") or "-"))}'
                f'{_td(_text(_format_timestamp(row.get("first_bad_ts"))))}'
                f'{_td(_text(row.get("age_days", 0)), numeric=True)}'
            )
        rendered.append(
            "<tr>"
            f'{_td(machine_sort, attrs=machine_attr)}'
            f'{follow_up}'
            f'{_td(model_sort, attrs=model_attr)}'
            f'{_td(precision_sort, attrs=precision_attr)}'
            f'{_td(_text(tokens), numeric=True, attrs=tokens_attr)}'
            f'{_td(_text(latency_mode(row.get("exec_mode"))), attrs=mode_attr)}'
            f'{_td(change, numeric=True, attrs=regression_attr)}'
            f'{_td(_text(baseline), numeric=True, attrs=baseline_attr)}'
            f'{_td(_text(current), numeric=True, attrs=current_attr)}'
            f'{_td(_artifact_links(viewer_base_url, row, html_report_base_url))}'
            "</tr>"
        )
    return "\n".join(rendered)


def render_fleet_html(digest: Mapping[str, Any], viewer_base_url: str,
                      html_report_base_url: str = "", *,
                      title: str = "Daily GPU Fleet Summary") -> str:
    """Return a compact HTML email for one fleet digest."""
    html_report_base_url = normalize_daily_report_url(html_report_base_url)
    summary = digest.get("summary") if isinstance(digest.get("summary"), Mapping) else {}
    selection = digest.get("selection") if isinstance(digest.get("selection"), Mapping) else {}
    machines = digest.get("machines") if isinstance(digest.get("machines"), list) else []
    issues = (
        digest.get("functional_issues")
        if isinstance(digest.get("functional_issues"), list) else []
    )
    warnings = digest.get("warnings") if isinstance(digest.get("warnings"), list) else []
    regressions = (
        digest.get("top_regressions")
        if isinstance(digest.get("top_regressions"), list) else []
    )
    machine_by_name = {
        str(machine.get("machine")): machine
        for machine in machines if isinstance(machine, Mapping)
    }
    regressions = [
        {**machine_by_name.get(str(row.get("machine")), {}), **row}
        for row in regressions if isinstance(row, Mapping)
    ]
    all_events = [
        {**machine_by_name.get(str(row.get("machine")), {}), **row}
        for row in (digest.get("regression_events") or []) if isinstance(row, Mapping)
    ]
    events = [row for row in all_events if row.get("status") != "fluctuation"]
    fluctuating = [row for row in all_events if row.get("status") == "fluctuation"]
    status = str(summary.get("status") or "unknown")
    status_description = {
        "yellow": "Performance regressions detected.",
        "green": "All expected machines completed; no failures or performance regressions.",
        "red": "One or more machines failed.",
        "incomplete": "Results are missing for some machines.",
    }.get(status.lower(), "Fleet status is unavailable.")
    if status.lower() == "yellow" and any(
            str(warning).startswith("Regression follow-up") for warning in warnings):
        status_description = "Performance alerts or incomplete regression follow-up require attention."
    if status.lower() == "red" and any(row.get("confirmed") for row in events):
        status_description = (
            "Persistent performance regressions beyond normal fluctuation are confirmed."
            if not summary.get("failed_machines")
            else "One or more machines failed; persistent performance regressions are confirmed."
        )
    if status.lower() == "incomplete":
        expected = summary.get("expected_machines")
        completed = summary.get("completed_machines")
        if isinstance(expected, int) and isinstance(completed, int) and 0 <= completed < expected:
            status_description = f"Results are missing for {expected - completed} of {expected} machines."
    warning_html = "".join(f"<li>{_text(item)}</li>" for item in warnings)
    issue_section = ""
    if issues:
        issue_section = f"""
        <h2>Issues Requiring Attention</h2>
        <table style="{_TABLE_STYLE}"><thead><tr>{_th("Machine")}{_th("Models")}{_th("Attention reason")}{_th("Last good")}{_th("Raw log")}</tr></thead>
        <tbody>{_issue_rows(issues, viewer_base_url, html_report_base_url)}</tbody></table>
        """
    regression_section = ""
    if regressions:
        regression_section = f"""
        <h2>Performance Regressions</h2>
        <table id="performance-regressions" style="{_TABLE_STYLE}"><thead><tr>{_th("Machine", attrs=' data-sort-type="text"')}{_th("Model", attrs=' data-sort-type="text"')}{_th("Precision", attrs=' data-sort-type="text"')}{_th("Tokens", attrs=' data-sort-type="number"')}{_th("Mode", attrs=' data-sort-type="text"')}{_th("Regression", attrs=' data-sort-type="number"')}{_th("Baseline", attrs=' data-sort-type="number"')}{_th("Current", attrs=' data-sort-type="number"')}{_th("Report")}</tr></thead>
        <tbody>{_regression_rows(regressions, viewer_base_url, html_report_base_url)}</tbody></table>
        """
    follow_up_section = ""
    if events:
        follow_up_section = f"""
        <h2>Unresolved Performance Regressions / Recovery</h2>
        <p>Follow-up covers the 21 days ending at each machine's selected run.
        Older alerts and fluctuation samples are excluded from follow-up counts
        and fleet status. Stored alerts remain open against their original reference, even when the
        latest daily comparison is stable. Recovery requires two consecutive
        eligible runs within the original percentage threshold (default 5%).
        Missing measurements or changed model caches never clear an alert.
        Reference values come from the stored analysis (including history-based
        references); the reference build is metadata, not a proven guilty commit.
        This is follow-up tracking,
        not the official day-window trend signal.</p>
        <table style="{_TABLE_STYLE}"><thead><tr>{_th("Machine")}{_th("State")}{_th("Reference build")}{_th("First bad build")}{_th("First observed")}{_th("Age (days)")}{_th("Model")}{_th("Precision")}{_th("Tokens")}{_th("Mode")}{_th("Regression vs reference")}{_th("Frozen reference")}{_th("Current")}{_th("Report")}</tr></thead>
        <tbody>{_regression_rows(events, viewer_base_url, html_report_base_url, lifecycle=True)}</tbody></table>
        """
    if all_events:
        follow_up_section += """
        <h3>State definitions</h3>
        <ul style="font-size:13px;color:#4b5563">
        <li><strong>New:</strong> A stored regression was first observed;
        persistence is not yet confirmed.</li>
        <li><strong>Ongoing:</strong> Still worse than the frozen reference
        beyond the original percentage threshold. There are not enough
        comparable samples or pre-alert history to confirm persistence
        beyond normal fluctuation.</li>
        <li><strong>Ongoing - confirmed:</strong> The median worsening of three
        consecutive comparable samples exceeds the pre-alert fluctuation band
        for the same series and model cache. Confirmed alerts make the fleet
        RED; this does not identify a guilty commit or prove the root cause.</li>
        <li><strong>Recovery pending (1/2):</strong> One eligible run is within
        the original percentage threshold of the frozen reference
        (default 5%); a second consecutive run is required.</li>
        <li><strong>Recovered (2/2):</strong> Two consecutive eligible runs
        are within that threshold; the alert is cleared.</li>
        <li><strong>Within normal fluctuation:</strong> The median of three
        consecutive comparable samples is within the pre-alert fluctuation
        band; excluded from unresolved counts and fleet status.</li>
        <li><strong>Unknown - not cleared:</strong> A valid reference or
        matching measurement is unavailable, for example after a model-cache
        change. Recovery cannot be established; the alert remains unresolved.</li>
        </ul>
        <p style="font-size:13px;color:#4b5563">New, Ongoing, Recovery pending,
        and Unknown remain unresolved. Recovered and Within normal fluctuation
        do not count as unresolved. Other failures or alerts may still keep
        the fleet YELLOW or RED.</p>
        """
    if fluctuating:
        def excluded(row: Mapping[str, Any]) -> str:
            try:
                detail = (f'{float(row["fluctuation_level_pct"]) * 100:.1f}% '
                          f'&le; normal {float(row["fluctuation_band_pct"]) * 100:.1f}%')
            except (KeyError, TypeError, ValueError):
                detail = "within normal fluctuation"
            return (f'<li>{_text(row.get("machine"))} {_text(row.get("model"))} '
                    f'{_text(row.get("exec_mode"))} in {_text(row.get("in_token"))}: '
                    f'{detail}</li>')
        follow_up_section += f"""
        <h3 style="font-size:14px;margin:16px 0 6px">Excluded as normal fluctuation ({len(fluctuating)})</h3>
        <p style="font-size:13px;color:#4b5563">The median of three consecutive
        comparable samples is within this series' pre-alert fluctuation band
        (90th percentile or median + 3 robust sigma of up to 20 earlier runs
        using the same model cache).
        These alerts reopen automatically if the level rises above that band.</p>
        <ul style="font-size:13px">{"".join(excluded(row) for row in fluctuating)}</ul>
        """

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><style>
body{{font-family:Segoe UI,Arial,sans-serif;color:#202124;margin:24px;line-height:1.4}}
h1{{font-size:22px;margin:0 0 8px}}h2{{font-size:17px;margin:24px 0 8px}}
table{{border-collapse:collapse;width:100%;font-size:13px}}
th,td{{border:1px solid #d1d5db;padding:7px;text-align:left;vertical-align:top}}
.num{{text-align:right;font-variant-numeric:tabular-nums}}
th{{background:#f3f4f6}}th[data-sort-type]{{cursor:pointer;text-decoration:underline}}
.summary{{margin:10px 0 18px;color:#4b5563}}
</style></head><body>
<h1>{_text(title)} {_status_dot(status)}</h1>
<div style="font-size:13px;color:#4b5563;margin:0 0 8px">{_text(status_description)}</div>
<div class="summary"><a href="{_text(viewer_base_url)}" style="color:#075985">Daily Viewer</a></div>
<div class="summary">Build: <strong>{_text(selection.get("ov_build"))}</strong> ·
Completed: <strong>{_text(summary.get("completed_machines"))}/{_text(summary.get("expected_machines"))}</strong> ·
Failed machines: <strong>{_text(summary.get("failed_machines"))}</strong> · 
Purpose: {_text(selection.get("purpose"))}</div>
<h2>Machine Summary</h2>
<table style="{_TABLE_STYLE}"><thead><tr>{_th("Machine")}{_th("Status")}{_th("Execution time")}{_th("Duration")}{_th("OpenVINO")}{_th("Series")}{_th("Regression")}{_th("Unresolved")}{_th("Artifacts")}</tr></thead>
<tbody>{_machine_rows(machines, viewer_base_url, html_report_base_url)}</tbody></table>
{issue_section}
{regression_section}
{follow_up_section}
{f'<h2>Warnings</h2><ul>{warning_html}</ul>' if warning_html else ''}
<script>
function sortFleetTable(header) {{
    const table = header.closest('table');
    const index = Array.prototype.indexOf.call(header.parentNode.children, header);
    const ascending = header.getAttribute('aria-sort') !== 'ascending';
    const type = header.dataset.sortType;
    const rows = Array.from(table.tBodies[0].rows);
    rows.sort((left, right) => {{
        const a = left.cells[index].dataset.sort || '';
        const b = right.cells[index].dataset.sort || '';
        if (!a) return 1;
        if (!b) return -1;
        const comparison = type === 'number' ? Number(a) - Number(b) : a.localeCompare(b);
        return ascending ? comparison : -comparison;
    }});
    rows.forEach((row) => table.tBodies[0].appendChild(row));
    Array.from(header.parentNode.children).forEach((cell) => cell.removeAttribute('aria-sort'));
    header.setAttribute('aria-sort', ascending ? 'ascending' : 'descending');
}}
document.querySelectorAll('th[data-sort-type]').forEach((header) => {{
    header.tabIndex = 0;
    header.setAttribute('role', 'button');
    header.setAttribute('aria-sort', 'none');
    header.addEventListener('click', () => sortFleetTable(header));
    header.addEventListener('keydown', (event) => {{
        if (event.key === 'Enter' || event.key === ' ') {{ event.preventDefault(); sortFleetTable(header); }}
    }});
}});
</script>
</body></html>"""