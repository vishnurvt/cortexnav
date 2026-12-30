"""Result tables, summary statistics, acceptance gates and the measured reports.

This package turns results into evidence that can be read and checked:

* :mod:`.tables`: typed rows and CSV files with units in the column names.
* :mod:`.statistics`: counts, failures, medians, percentiles and worst cases.
* :mod:`.gates`: the declared acceptance gates, evaluated from the tables.
* :mod:`.environment`: the machine and software a run was made on.
* :mod:`.evidence`: reading an evidence directory, with the run and failure documents.
* :mod:`.plots`, :mod:`.document`, :mod:`.render`: the HTML report and Markdown summary.

Nothing here reads ground truth. The tables are filled by the benchmark suites, which
compare results with ground truth using their own code, or by the service from a project's
stored results. Every number in a report comes from those tables and manifests.
``docs/evaluation.md`` describes the suites and how to read the report.
"""

from mri_robot_core.reporting.document import Document, ReportSubject, build_document
from mri_robot_core.reporting.environment import (
    ENVIRONMENT_FILE,
    collect_environment_manifest,
    read_environment_manifest,
    write_environment_manifest,
)
from mri_robot_core.reporting.evidence import (
    FAILURE_SCENARIOS_FILE,
    RUN_MANIFEST_FILE,
    Evidence,
    FailureScenario,
    FailureVariant,
    RunManifest,
    SuiteRun,
    load_evidence,
    read_failure_scenarios,
    read_run_manifest,
    write_failure_scenarios,
    write_run_manifest,
)
from mri_robot_core.reporting.gates import (
    GATE_DEFINITIONS,
    GATES_FILE,
    GUARD_CATEGORIES,
    GateDefinition,
    GateResult,
    GateStatus,
    ResultTables,
    evaluate_gates,
    format_gate_value,
    gate_counts,
    read_gates,
    write_gates,
)
from mri_robot_core.reporting.render import (
    HTML_REPORT_FILE,
    MARKDOWN_REPORT_FILE,
    ReportPaths,
    render_html,
    render_markdown,
    render_project_report,
    write_reports,
)
from mri_robot_core.reporting.statistics import (
    PERCENTILE_MIN_SAMPLES,
    Summary,
    WorstCase,
    median_counting_failures,
    summarize,
)
from mri_robot_core.reporting.tables import (
    FULL_STACK_FILE,
    GUARD_FILE,
    NUMERICAL_FILE,
    PERFORMANCE_FILE,
    REGISTRATION_FILE,
    ROBOT_FILE,
    TABLE_FILES,
    TRACKING_FILE,
    VALIDITY_FILE,
    GuardRow,
    NumericalRow,
    PerformanceRow,
    RegistrationRow,
    RobotRow,
    StackCheckRow,
    TrackingRow,
    ValidityLapseRow,
    read_rows,
    write_rows,
)

__all__ = [
    "ENVIRONMENT_FILE",
    "FAILURE_SCENARIOS_FILE",
    "FULL_STACK_FILE",
    "GATES_FILE",
    "GATE_DEFINITIONS",
    "GUARD_CATEGORIES",
    "GUARD_FILE",
    "HTML_REPORT_FILE",
    "MARKDOWN_REPORT_FILE",
    "NUMERICAL_FILE",
    "PERCENTILE_MIN_SAMPLES",
    "PERFORMANCE_FILE",
    "REGISTRATION_FILE",
    "ROBOT_FILE",
    "RUN_MANIFEST_FILE",
    "TABLE_FILES",
    "TRACKING_FILE",
    "VALIDITY_FILE",
    "Document",
    "Evidence",
    "FailureScenario",
    "FailureVariant",
    "GateDefinition",
    "GateResult",
    "GateStatus",
    "GuardRow",
    "NumericalRow",
    "PerformanceRow",
    "RegistrationRow",
    "ReportPaths",
    "ReportSubject",
    "ResultTables",
    "RobotRow",
    "RunManifest",
    "StackCheckRow",
    "SuiteRun",
    "Summary",
    "TrackingRow",
    "ValidityLapseRow",
    "WorstCase",
    "build_document",
    "collect_environment_manifest",
    "evaluate_gates",
    "format_gate_value",
    "gate_counts",
    "load_evidence",
    "median_counting_failures",
    "read_environment_manifest",
    "read_failure_scenarios",
    "read_gates",
    "read_rows",
    "read_run_manifest",
    "render_html",
    "render_markdown",
    "render_project_report",
    "summarize",
    "write_environment_manifest",
    "write_failure_scenarios",
    "write_gates",
    "write_reports",
    "write_rows",
    "write_run_manifest",
]
