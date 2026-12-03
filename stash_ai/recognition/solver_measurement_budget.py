"""Record incomplete optional measurements so the solver can continue replay."""
from .resource_errors import ResourceLimit


def measure(function, fallback, coverage):
    try:
        result = function()
    except ResourceLimit as error:
        coverage.update(complete=False, reason='diagnostic_resource_limit', detail=str(error))
        return fallback
    partial = result.get("partial_coverage") or result.get("evidence",{}).get("partial_coverage") if isinstance(result,dict) else None
    coverage.update(partial or dict(complete=True))
    return result
