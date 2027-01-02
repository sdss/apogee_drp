# encoding: utf-8
"""apogee_drp: the APOGEE data reduction pipeline.

Importing the package loads the pipeline configuration: the settings of one
pipeline *instance* (for example SDSS-5 daily or SDSS-6 daily), such as the
database it writes to and the methods it uses.

Configuration
-------------
1. The package defaults, ``python/apogee_drp/etc/apogee_drp.yml``.
2. Merged over them, one instance file:

   - the file named by the environment variable ``APOGEE_DRP_CONFIG``, if it
     is set (it must exist).  Each instance's module sets it, so instances
     run from the same Unix account do not share settings;
   - otherwise ``~/.apogee_drp/apogee_drp.yml``, if it exists (the older
     per-account file).

3. For one run, an environment variable overrides one setting:
   ``APOGEE_DRP_<NAME>`` for setting ``<name>`` (see :func:`setting`).

:data:`config_file` records which instance file was read (None if none).
"""

from __future__ import division
from __future__ import print_function
from __future__ import absolute_import
from __future__ import unicode_literals

import os
import yaml

# Inits the logging system. Only shell logging, and exception and warning catching.
# File logging can be started by calling log.start_file_logger(name).
#from .misc import log


def merge(user, default):
    """Merge a user configuration into the default one.

    Parameters
    ----------
    user : dict or object
        The user's settings.  Its values win.
    default : dict or object
        The defaults, used (recursively) for every key ``user`` lacks.

    Returns
    -------
    dict or object
        ``user`` with the missing defaults filled in.
    """

    if isinstance(user, dict) and isinstance(default, dict):
        for kk, vv in default.items():
            if kk not in user:
                user[kk] = vv
            else:
                user[kk] = merge(user[kk], vv)

    return user


NAME = 'apogee_drp'

#: Environment variable naming the instance configuration file.
CONFIG_ENV = 'APOGEE_DRP_CONFIG'

# The older per-account configuration file (read when APOGEE_DRP_CONFIG is unset)
custom_config_fn = os.path.expanduser('~/.{0}/{0}.yml'.format(NAME))


def instance_config_file():
    """The instance configuration file to read, if any.

    Returns
    -------
    str or None
        ``$APOGEE_DRP_CONFIG`` if it is set, else ``~/.apogee_drp/apogee_drp.yml``
        if that exists, else None.

    Raises
    ------
    FileNotFoundError
        If ``APOGEE_DRP_CONFIG`` names a file that does not exist: a missing
        instance file must not quietly fall back to the defaults (which are
        SDSS-5's database and methods).
    """
    filename = os.environ.get(CONFIG_ENV, '').strip()
    if filename:
        filename = os.path.expanduser(filename)
        if not os.path.exists(filename):
            raise FileNotFoundError('{0}={1} does not exist'.format(CONFIG_ENV, filename))
        return filename
    return custom_config_fn if os.path.exists(custom_config_fn) else None


def load_config():
    """Load the package defaults merged with the instance file.

    Returns
    -------
    config : dict
        The merged settings.
    filename : str or None
        The instance file that was read (see :func:`instance_config_file`).
    """
    # 1. Package defaults
    with open(os.path.join(os.path.dirname(__file__), 'etc', NAME + '.yml')) as f:
        defaults = yaml.safe_load(f) or {}
    # 2. The instance file, merged over them
    filename = instance_config_file()
    if filename is None:
        return defaults, None
    with open(filename) as f:
        user = yaml.safe_load(f) or {}
    return merge(user, defaults), filename


config, config_file = load_config()


# Strings accepted as true/false in environment overrides
_TRUE = ('1', 'true', 'yes', 'on')
_FALSE = ('0', 'false', 'no', 'off', '')


def setting(name, default=None):
    """One setting of this pipeline instance.

    The environment variable ``APOGEE_DRP_<NAME>`` (upper case) if it is set,
    else the configuration value ``name`` (see the module docstring), else
    ``default``.  An environment value is a string; it is converted to the type
    of ``default`` when that is a bool, int or float.

    Parameters
    ----------
    name : str
        Setting name, as in ``etc/apogee_drp.yml`` (e.g. ``'database'``).
    default : object, optional
        Value when neither the environment nor the configuration sets it.

    Returns
    -------
    object
        The setting's value.

    Raises
    ------
    ValueError
        If an environment value cannot be converted to the default's type.

    Examples
    --------
    >>> setting('database', 'sdss5db')      # doctest: +SKIP
    'sdss6db'
    """
    value = os.environ.get('APOGEE_DRP_' + name.upper())
    if value is None:
        return config.get(name, default)
    value = value.strip()
    if isinstance(default, bool):
        if value.lower() in _TRUE:
            return True
        if value.lower() in _FALSE:
            return False
        raise ValueError('APOGEE_DRP_{0}={1!r} is not a true/false value'.format(name.upper(), value))
    if isinstance(default, int):
        return int(value)
    if isinstance(default, float):
        return float(value)
    return value


def database_name():
    """The database this instance reads and writes (the ``database`` setting).

    It holds the instance's ``apogee_drp`` schema and the ``catalogdb`` and
    ``targetdb`` schemas the targeting queries read.  Default ``'sdss5db'``;
    SDSS-6 instances set ``database: sdss6db``.

    Returns
    -------
    str
    """
    return str(setting('database', 'sdss5db')).strip()


__version__ = '0.1.0'


def dailylsf_enabled():
    """Whether the daily pipeline builds and uses DailyLSF files.

    The ``dailylsf`` setting of the configuration (default False), unless
    the environment variable ``APOGEE_DRP_DAILYLSF`` is set (1/true/yes
    turns it on, anything else off).

    Returns
    -------
    bool
    """
    value = os.environ.get('APOGEE_DRP_DAILYLSF')
    if value is not None:
        return value.strip().lower() in ('1', 'true', 'yes', 'on')
    return bool(config.get('dailylsf', False))


#: Sky-subtraction methods (:func:`apogee_drp.apred.visit.sky.sky_subtract`).
SKYSUB_METHODS = ('nearest', 'airglow', 'rows', 'hybrid')


def skysub_method():
    """The sky-subtraction method ap1dvisit uses.

    The ``skysub`` setting of the configuration (default ``'nearest'``,
    the production APSKYSUB method), unless the environment variable
    ``APOGEE_DRP_SKYSUB`` is set.  An apPlan ``skysub`` keyword overrides
    both for that visit (:meth:`apogee_drp.apred.visit.visit.Visit.from_planfile`).

    Returns
    -------
    str
        One of :data:`SKYSUB_METHODS`.

    Raises
    ------
    ValueError
        If the setting is not a known method.
    """
    value = os.environ.get('APOGEE_DRP_SKYSUB')
    if value is None or not value.strip():
        value = config.get('skysub', 'nearest')
    value = str(value).strip().lower()
    if value not in SKYSUB_METHODS:
        raise ValueError(f'skysub must be one of {SKYSUB_METHODS}, not {value!r}')
    return value


def fpiwave_method(observatory):
    """Which FPI wavelength solution the daily pipeline writes to apWaveFPI.

    'lines' (the line-by-line solution, fpi.fpiwavesol) or 'physical' (the
    comb model, apred/fpiphys.py), per observatory.  The ``fpiwave`` setting
    of the configuration (a dict keyed by 'apo' and 'lco'; default 'lines'),
    unless the environment variable ``APOGEE_DRP_FPIWAVE`` is set: either one
    method for both ("physical") or per observatory ("apo=physical,lco=lines").

    Parameters
    ----------
    observatory : str
        'apo' or 'lco'.

    Returns
    -------
    str
        'lines' or 'physical'.
    """
    obs = observatory.lower()[:3]
    value = os.environ.get('APOGEE_DRP_FPIWAVE')
    method = None
    if value is not None and value.strip() != '':
        for item in value.split(','):
            item = item.strip().lower()
            if '=' in item:
                k, v = [t.strip() for t in item.split('=', 1)]
                if k == obs:
                    method = v
            else:
                method = item
    if method is None:
        setting = config.get('fpiwave', 'lines')
        method = setting.get(obs, 'lines') if isinstance(setting, dict) else setting
    method = str(method).strip().lower()
    if method not in ('lines', 'physical'):
        raise ValueError('fpiwave must be "lines" or "physical", not ' + repr(method))
    return method
