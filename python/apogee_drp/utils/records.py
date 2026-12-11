"""Uniform field access for the record types the reduction passes around.

Frames, plugmaps and calibration products reach the visit and sky code in
several shapes: plain dicts (from YAML or IDL-style structures), astropy
``Table``/``Row`` objects, numpy structured arrays and ``FITS_rec`` rows,
and dataclasses.  IDL code addresses all of these as ``str.field`` without
caring about case, so these helpers do the same: look a field up by name in
whatever container it is, ignoring case.

``get_field`` raises :class:`MissingFieldError`, which is both a ``KeyError``
and a ``ValueError`` so callers written for either convention keep working.
"""

from __future__ import annotations

from typing import Any, Mapping

__all__ = [
    "MISSING",
    "MissingFieldError",
    "get_field",
    "optional_field",
    "set_field",
    "chip",
    "chips",
]


class _Missing:
    """Sentinel type for "no default given"."""

    def __repr__(self) -> str:
        """Readable name for the sentinel."""
        return "MISSING"


#: Default marker meaning "raise if the field is absent".
MISSING = _Missing()


class MissingFieldError(KeyError, ValueError):
    """A required field is not present in a record."""

    def __str__(self) -> str:
        """Message naming the missing field."""
        return f"required field {self.args[0]!r} is missing"


def _variants(name: str) -> tuple[str, ...]:
    """``name`` as given, lower case and upper case, without repeats."""
    return tuple(dict.fromkeys((name, name.lower(), name.upper())))


def get_field(value: Any, name: str, default: Any = MISSING) -> Any:
    """Return field ``name`` of ``value``, matching the name case-insensitively.

    Lookup order:

    1. Mappings: the exact key, then any key equal ignoring case.  Nothing
       else is tried for a mapping (its methods are not fields).
    2. Tables and structured arrays (``colnames`` or ``dtype.names``): a
       column whose name matches ignoring case.
    3. Item access ``value[name]`` with the name as given, lower and upper.
    4. Attributes with those three spellings, then any attribute whose name
       matches ignoring case.

    Parameters
    ----------
    value : object
        The record.
    name : str
        Field name.
    default : object, optional
        Returned when the field is absent.  Without it a missing field
        raises :class:`MissingFieldError`.
    """
    lower = name.lower()
    if isinstance(value, Mapping):
        if name in value:
            return value[name]
        for key in value:
            if str(key).lower() == lower:
                return value[key]
        return _missing(name, default)
    names = getattr(value, "colnames", None)
    if names is None:
        names = getattr(getattr(value, "dtype", None), "names", None)
    if names:
        for key in names:
            if str(key).lower() == lower:
                return value[key]
    for candidate in _variants(name):
        try:
            return value[candidate]
        except (KeyError, IndexError, TypeError, ValueError, AttributeError):
            pass
    for candidate in _variants(name):
        if hasattr(value, candidate):
            return getattr(value, candidate)
    for candidate in dir(value):
        if candidate.lower() == lower:
            return getattr(value, candidate)
    return _missing(name, default)


def _missing(name: str, default: Any) -> Any:
    """Return ``default`` or raise for a missing field."""
    if default is MISSING:
        raise MissingFieldError(name)
    return default


def optional_field(value: Any, name: str, default: Any = None) -> Any:
    """Like :func:`get_field`, but return ``default`` if the field is missing.

    Parameters
    ----------
    value : dict, record, Table row or object
        Where to look.
    name : str
        Field name (case-insensitive).
    default : optional
        Returned if the field is missing.  Default None.

    Returns
    -------
    field
    """
    return get_field(value, name, default)


def set_field(value: Any, name: str, data: Any) -> None:
    """Set a field of a dict, or an attribute of any other object.

    For a dict an existing key matching ``name`` regardless of case is
    replaced; otherwise ``name`` is added.

    Parameters
    ----------
    value : dict or object
        Where to set it.
    name : str
        Field name.
    data
        New value.
    """
    if isinstance(value, dict):
        for key in value:
            if str(key).lower() == name.lower():
                value[key] = data
                return
        value[name] = data
    else:
        setattr(value, name, data)


def chip(frame: Any, index: int) -> Any:
    """Return one chip of a three-chip frame.

    Parameters
    ----------
    frame : VisitFrame, dict, record or sequence
        A frame with ``chipa``/``chipb``/``chipc`` fields (any case), or a
        sequence of three chips.
    index : int
        0, 1 or 2 for chip a, b or c.

    Returns
    -------
    chip

    Raises
    ------
    MissingFieldError
        If the frame has no such chip.
    """
    letter = "abc"[index]
    found = get_field(frame, f"chip{letter}", None)
    if found is not None:
        return found
    try:
        return frame[index]
    except (IndexError, KeyError, TypeError):
        raise MissingFieldError(f"chip{letter}") from None


def chips(frame: Any) -> list[Any]:
    """Return the three chips of a frame, in a, b, c order.

    Parameters
    ----------
    frame : VisitFrame, dict, record or sequence
        See :func:`chip`.

    Returns
    -------
    chips : list
    """
    return [chip(frame, index) for index in range(3)]
