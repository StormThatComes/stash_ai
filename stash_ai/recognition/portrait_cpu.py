"""Pure portrait CPU jobs: no SQLite, HTTP, model sessions or publication."""


def identity_batch(payload):
    rows, groups, person, config, cancel = payload
    from .clustering import vector
    from .portraits import identity_reason
    from .scoring import score_scope
    result = []
    from stash_ai.runtime.cancellation import use
    with score_scope(), use(cancel):
        for row in rows:
            cancel.check()
            try:
                result.append(identity_reason(vector(row), groups, person, config))
            except (ValueError, TypeError):
                result.append(None)  # Coordinator retains the original error boundary.
    return result


def visibility_input(image, face, minimum_source_fraction, region_mode='ellipse', method='bilinear'):
    from .visibility import prepare_measurement, VisibilityGeometryError
    try:
        return prepare_measurement(image, face, minimum_source_fraction, defer_source_check=True, region_mode=region_mode, method=method)
    except VisibilityGeometryError as error:
        return error
    finally:
        image.close()
