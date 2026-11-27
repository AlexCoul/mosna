"""
Logging configuration of mosna.

Modules log through ``logging.getLogger(__name__)``, children of the ``mosna``
logger. Messages of functions run with ``verbose > 0`` are logged at the INFO
level, problems at the WARNING level. To keep the former ``print`` behavior in
notebooks and scripts, the ``mosna`` logger writes bare messages to stdout at
the INFO level, without propagating to the root logger. Silence it with
``logging.getLogger('mosna').setLevel(logging.WARNING)``, or route messages to
your own handlers with ``logging.getLogger('mosna').propagate = True`` after
removing its handler.
"""

import logging
import sys

logger = logging.getLogger('mosna')
if not logger.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
