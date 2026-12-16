"""Scoped diagnostics for RF-DETR architectures loaded from verified checkpoints."""
from contextlib import contextmanager
import logging
from threading import get_ident


@contextmanager
def backbone_diagnostics(model_name, *, patch_size):
    """Route expected construction notices to verbose output, before loading weights."""
    from stash_ai.runtime.console import current_report
    # RF-DETR 1.11.2 warns about standalone DINOv2 weights even when the caller
    # supplies a full RF-DETR checkpoint. Match only this architecture's notices;
    # checkpoint validation and loading must remain outside this context.
    notices = frozenset({
        "Using a different number of positional encodings than DINOv2, which means"
        " we're not loading DINOv2 backbone weights. This is not a problem if"
        " finetuning a pretrained RF-DETR model.",
        f"Using patch size {patch_size} instead of 14, which means we're not loading"
        " DINOv2 backbone weights. This is not a problem if finetuning a pretrained"
        " RF-DETR model.",
    })
    logger, owner = logging.getLogger('rf-detr'), get_ident()

    def keep(record):
        if (record.thread != owner or record.module != 'dinov2' or record.levelno != logging.WARNING
                or record.exc_info or record.stack_info or record.getMessage() not in notices):
            return True
        message = model_name + ' initialization: ' + record.getMessage()
        report = current_report()
        if report is not None:
            report.detail(message)
        else:
            logging.getLogger(__name__).debug(message)
        return False

    logger.addFilter(keep)
    try:
        yield
    finally:
        logger.removeFilter(keep)
