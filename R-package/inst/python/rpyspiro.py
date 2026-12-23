"""
Bridge between the R package 'pyspiro' and the Python package 'pyspiro'.

Every function here is called once per R-level call and works on whole
columns, so R and Python are crossed once per batch rather than once per
row. Columns arrive as NumPy arrays (R doubles); results go back as float64
NumPy arrays with NaN for missing values, which reticulate hands to R
without per-element conversion.

Each public function returns a dict with the result and a list of the
Python warnings that were raised (e.g. pyspiro's UnitWarning), which the R
side re-signals as R warnings. With quiet=False, pyspiro's notes about
out-of-range inputs are printed.

Only the public API of pyspiro is used (pyspiro >= 1.0.1): compute() with
the 'predicted' and 'lms' metrics, info(), age_range(), unit(), and the
class attributes levels/experimental of the classifiers.
"""

import contextlib
import importlib
import inspect
import io
import math
import os
import sys
import warnings

import numpy as np
import pandas as pd


def _import_pyspiro():
    """
    Import the pyspiro package, not a directory that happens to be called
    'pyspiro': reticulate puts the working directory first on sys.path, and
    a folder named 'pyspiro' there (e.g. an installed R library, or an R
    CMD check directory) would be imported as an empty namespace package.
    The working directory is therefore tried last.
    """
    def is_package(mod):
        return mod is not None and getattr(mod, "__file__", None) is not None

    def forget():
        for key in [k for k in sys.modules if k == "pyspiro" or k.startswith("pyspiro.")]:
            del sys.modules[key]

    mod = sys.modules.get("pyspiro")
    if is_package(mod):
        return mod
    forget()
    cwd = os.path.abspath(os.getcwd())
    hidden = [p for p in sys.path if p in ("", ".") or os.path.abspath(p) == cwd]
    sys.path[:] = [p for p in sys.path if p not in hidden]
    try:
        mod = importlib.import_module("pyspiro")
    except ImportError:
        mod = None
    finally:
        sys.path[0:0] = hidden
    if not is_package(mod):
        forget()
        mod = importlib.import_module("pyspiro")     # last resort: the working directory
    if not is_package(mod):
        forget()
        raise ImportError("found a directory named 'pyspiro' instead of the Python "
                          "package pyspiro; install it with pip install pyspiro")
    return mod


pyspiro = _import_pyspiro()
from pyspiro import Classifier, Quotient, Reference, UnitWarning

# Metrics of Reference.compute() offered by the R package ('lms' separately)
METRICS = ("percent", "zscore", "lln", "uln", "predicted")

# Keyword arguments of the classifiers' classify()/score() methods. They take
# **kwargs and silently ignore unknown names, so the R side validates
# against this table. Classifiers missing here are not validated.
CLASSIFIER_ARGS = {
    "ATS_ERS_2022": ("FEV1_z", "FVC_z", "FEV1FVC_z", "TLC_z"),
    "LF_SEVERITY_2022": ("z", "flag_uln"),
    "BDR_2022": ("pre_fev1", "post_fev1", "predicted_fev1",
                 "pre_fvc", "post_fvc", "predicted_fvc"),
    "GOLD": ("FEV1p",),
    "GOLD_ABE": ("exac_moderate", "exac_hospitalised", "cat", "mmrc"),
    "ECOPD_ROME_2021": ("dyspnea_vas", "rr", "hr", "sao2", "sao2_change",
                        "crp", "paco2", "ph"),
    "STAR": ("FEV1_FVC", "FEV1", "FVC"),
    "BODE": ("bmi", "fev1p", "mmrc", "walk6m"),
    "GAP": ("sex", "age", "fvc_pct", "dlco_pct", "dlco_na"),
    "WODEHOUSE_2003": ("nno_ppb",),
    "PCD_SEVERITY": ("lci_zscore", "nno_ppb", "fev1_zscore"),
}

_INSTANCES = {}
_SIGNATURES = {}


# ── Infrastructure ───────────────────────────────────────────────────────────

@contextlib.contextmanager
def _guard(quiet):
    """Record Python warnings; swallow printed output if quiet."""
    caught = []
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        if quiet:
            with contextlib.redirect_stdout(io.StringIO()):
                yield caught
        else:
            yield caught
    seen = set()
    for w in recorded:
        if issubclass(w.category, UserWarning):
            message = str(w.message)           # pyspiro's messages name the equation
        else:
            message = "%s: %s" % (w.category.__name__, w.message)
        if message not in seen:
            seen.add(message)
            caught.append(message)


def version():
    return pyspiro.__version__


def _clean_kwargs(kwargs):
    """R passes numbers as doubles; whole numbers become ints (enum codes)."""
    out = {}
    for key, value in (kwargs or {}).items():
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        out[key] = value
    return out


def _class(name):
    obj = getattr(pyspiro, name, None)
    if obj is None or not inspect.isclass(obj):
        raise ValueError("pyspiro has no class named %r" % (name,))
    return obj


def instance(name, kwargs=None):
    """Cached instance of a pyspiro class (constructors read CSV tables)."""
    if not isinstance(name, str):
        return name                      # an instance passed through from R
    kwargs = _clean_kwargs(kwargs)
    key = (name, tuple(sorted(kwargs.items())))
    if key not in _INSTANCES:
        _INSTANCES[key] = _class(name)(**kwargs)
    return _INSTANCES[key]


def _params(obj, method):
    """Explicit argument names of a method (cached per class)."""
    key = (type(obj), method)
    if key not in _SIGNATURES:
        fn = getattr(obj, method, None)
        try:
            sig = inspect.signature(fn)
            _SIGNATURES[key] = {
                n: p for n, p in sig.parameters.items()
                if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
            }
        except (TypeError, ValueError):
            _SIGNATURES[key] = {}
    return _SIGNATURES[key]


def _parameter(eq, name):
    members = getattr(eq, "Parameters").__members__
    if name not in members:
        raise ValueError("%s has no parameter %r; available: %s"
                         % (type(eq).__name__, name, ", ".join(members)))
    return members[name]


def _as_float(values):
    """A result column as float64 with NaN for pd.NA/None."""
    if isinstance(values, pd.Series):
        if values.dtype.kind in "fiub":
            return values.to_numpy(dtype=float)
        return values.to_numpy(dtype=float, na_value=np.nan)
    return np.asarray(values, dtype=float)


def _num(x):
    """A scalar result as float (NaN for NA, None or non-numeric)."""
    if x is None or x is pd.NA:
        return math.nan
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def _frame(columns):
    return pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in columns.items()})


# ── Metadata ─────────────────────────────────────────────────────────────────

def _public_classes(base):
    out = []
    for name in sorted(dir(pyspiro)):
        obj = getattr(pyspiro, name)
        if inspect.isclass(obj) and issubclass(obj, base) and not inspect.isabstract(obj):
            out.append(name)
    return out


def equations():
    """One record per reference equation, from info() and age_range()."""
    rows = {k: [] for k in ("equation", "domain", "model", "ethnicity", "weight",
                            "age_min", "age_max", "parameters", "units",
                            "weight_parameters")}
    with _guard(True):
        for name in _public_classes(Reference):
            info = _class(name).info()
            age_range = instance(name).age_range() or (math.nan, math.nan)
            rows["equation"].append(name)
            rows["domain"].append(info["domain"])
            rows["model"].append(info["model"])
            rows["ethnicity"].append(info["ethnicity"] is not None)
            rows["weight"].append(len(info["weight_parameters"]) > 0)
            rows["age_min"].append(float(age_range[0]))
            rows["age_max"].append(float(age_range[1]))
            rows["parameters"].append(list(info["units"]))
            rows["units"].append(list(info["units"].values()))
            rows["weight_parameters"].append(list(info["weight_parameters"]))
    return rows


def classifiers():
    # read from the classes: instantiating PCD_SEVERITY would warn
    rows = {k: [] for k in ("classifier", "methods", "arguments", "levels", "experimental")}
    for name in _public_classes(Classifier):
        cls = _class(name)
        methods = [m for m in ("classify", "score", "zscore") if callable(getattr(cls, m, None))]
        rows["classifier"].append(name)
        rows["methods"].append(methods)
        rows["arguments"].append(list(CLASSIFIER_ARGS.get(name, ())))
        rows["levels"].append([str(x) for x in cls.levels])
        rows["experimental"].append(bool(cls.experimental))
    return rows


def quotients():
    rows = {"quotient": [], "parameters": []}
    for name in _public_classes(Quotient):
        rows["quotient"].append(name)
        rows["parameters"].append(list(_class(name).Parameters.__members__))
    return rows


def doc(name):
    return inspect.getdoc(_class(name)) or ""


# ── Reference equations ──────────────────────────────────────────────────────

@contextlib.contextmanager
def _settings(eq, strategy, quiet):
    """Out-of-range strategy and messages for one call; restored afterwards."""
    old_strategy, old_silent = eq.get_strategy(), getattr(eq, "_silent", True)
    if not eq.set_strategy(strategy):
        raise ValueError("unknown strategy %r" % (strategy,))
    eq.set_silence(quiet)
    try:
        yield eq
    finally:
        eq.set_strategy(old_strategy)
        eq.set_silence(old_silent)


def _compute(eq, df, param, value_key, has_eth, has_weight, metrics):
    """eq.compute() for one parameter; {column: float array}."""
    res = eq.compute(df, param,
                     value_col=value_key or None,
                     ethnicity_col="ethnicity" if has_eth else None,
                     weight_col="weight" if has_weight else None,
                     metrics=tuple(metrics))
    return {k: _as_float(res[k]) for k in res.columns}


def _weight_note(eq, param, has_weight, warns):
    if not has_weight and param.name in type(eq).info()["weight_parameters"]:
        warns.append("%s %s uses body weight: results that need it are NA without `weight`."
                     % (type(eq).__name__, param.name))


def _metrics_tolerant(eq, df, param, vkey, has_eth, has_weight, metrics, warns):
    """
    All requested metrics of one parameter. Should an equation reject a
    single metric for a parameter, that metric becomes NaN with a warning;
    if every metric fails, the first error is raised.
    """
    try:
        return _compute(eq, df, param, vkey, has_eth, has_weight, metrics)
    except Exception:
        if len(metrics) == 1:
            raise
    out, errors = {}, []
    for m in metrics:
        try:
            out[m] = _compute(eq, df, param, vkey, has_eth, has_weight, [m])[m]
        except Exception as e:
            errors.append((m, e))
            out[m] = np.full(len(df), np.nan)
    if len(errors) == len(metrics):
        raise errors[0][1]
    for m, e in errors:
        warns.append("%s %s: metric '%s' is not available (%s: %s); returned NA."
                     % (type(eq).__name__, param.name, m, type(e).__name__, e))
    return out


def compute(equation, ctor, columns, parameters, value_keys, metrics, strategy, quiet):
    """
    Metrics for several parameters of one equation.

    columns    : dict of float arrays; sex, age, height, optional ethnicity
                 and weight, and the measured values under value_keys.
    parameters : parameter names; value_keys: matching column keys or "".
    Returns {"values": {"<i>|<metric>": array}, "warnings": [...]}.
    """
    metrics = list(metrics)
    with _guard(quiet) as warns:
        eq = instance(equation, ctor)
        df = _frame(columns)
        has_eth = "ethnicity" in columns
        has_weight = "weight" in columns
        values = {}
        with _settings(eq, strategy, quiet):
            for i, (name, vkey) in enumerate(zip(parameters, value_keys)):
                param = _parameter(eq, name)
                _weight_note(eq, param, has_weight, warns)
                res = _metrics_tolerant(eq, df, param, vkey, has_eth, has_weight, metrics, warns)
                values.update({"%d|%s" % (i, m): res[m] for m in metrics})
    return {"values": values, "warnings": warns}


def lms(equation, ctor, columns, parameter, strategy, quiet):
    """L, M, S per row (NaN where the equation is not LMS or out of range)."""
    with _guard(quiet) as warns:
        eq = instance(equation, ctor)
        df = _frame(columns)
        param = _parameter(eq, parameter)
        with _settings(eq, strategy, quiet):
            res = _compute(eq, df, param, None, "ethnicity" in columns, False, ["lms"])
    return {"values": {k: res[k] for k in ("L", "M", "S")}, "warnings": warns}


def age_range(equation, ctor, sex, parameter):
    """(min, max) age of one parameter and sex; NaN if none is declared."""
    with _guard(True) as warns:
        eq = instance(equation, ctor)
        rng = eq.age_range(int(sex), _parameter(eq, parameter)) or (math.nan, math.nan)
    return {"values": [float(rng[0]), float(rng[1])], "warnings": warns}


def compare(equations_, columns, parameter, value_key, metrics, strategy, quiet):
    """
    The same parameter (matched by name) across several equations. Returns
    per-equation status ("ok", "parameter not available", "ethnicity
    required", or the error message) and the metric arrays of the ok ones.
    """
    metrics = list(metrics)
    with _guard(quiet) as warns:
        df = _frame(columns)
        has_eth = "ethnicity" in columns
        has_weight = "weight" in columns
        if equations_ is None:
            equations_ = [n for n in _public_classes(Reference)
                          if parameter in _class(n).Parameters.__members__]
        names, status, values, wrong_scale = [], [], {}, []
        for name in equations_:
            eq = instance(name)
            label = name if isinstance(name, str) else type(eq).__name__
            names.append(label)
            members = getattr(eq, "Parameters", None)
            if members is None or parameter not in members.__members__:
                status.append("parameter not available")
                continue
            if type(eq).info()["ethnicity"] is not None and not has_eth:
                status.append("ethnicity required")
                continue
            try:
                param = members.__members__[parameter]
                with warnings.catch_warnings(record=True) as unit_warnings, \
                        _settings(eq, strategy, quiet):
                    warnings.simplefilter("always", UnitWarning)
                    # unavailable metrics are simply NA here: no warning per equation
                    res = _metrics_tolerant(eq, df, param, value_key, has_eth, has_weight,
                                            metrics, [])
                if any(issubclass(w.category, UnitWarning) for w in unit_warnings):
                    wrong_scale.append("%s (%s)" % (label, eq.unit(param)))
                for m in metrics:
                    values["%s|%s" % (label, m)] = res[m]
                status.append("ok")
            except Exception as e:            # one equation failing must not stop the rest
                status.append("%s: %s" % (type(e).__name__, e))
        if wrong_scale:
            warns.append("%s: the measured values look like the wrong scale for %s; their "
                         "results are not meaningful (units: spiro_equations()$units)."
                         % (parameter, ", ".join(wrong_scale)))
    return {"equations": names, "status": status, "values": values, "warnings": warns}


# ── Physiological quotients ──────────────────────────────────────────────────

def quotient(name, columns, parameter, metrics, quiet):
    """Quotient metrics ('quotient', 'band', 'percentile1') for one parameter."""
    metrics = list(metrics)
    with _guard(quiet) as warns:
        q = instance(name)
        param = _parameter(q, parameter)
        df = _frame(columns)
        has_sex = "sex" in columns
        has_height = "height" in columns
        sig = _params(q, "compute")
        kw = {"value_col": "value"}
        if "sex_col" in sig:
            kw["sex_col"] = "sex" if has_sex else None
        if "height_col" in sig:
            kw["height_col"] = "height" if has_height else None
        out = {}
        if "metrics" in sig:
            res = q.compute(df, param, metrics=tuple(metrics), **kw)
            out = {m: _as_float(res[m]) for m in metrics}
        else:
            remaining = list(metrics)
            if "quotient" in remaining:
                res = q.compute(df, param, **kw)
                column = param.name if param.name in res.columns else res.columns[0]
                out["quotient"] = _as_float(res[column])
                remaining.remove("quotient")
            if remaining:
                value = df["value"].tolist()
                sex = df["sex"].tolist() if has_sex else [None] * len(df)
                for m in remaining:
                    col = np.full(len(df), np.nan)
                    for i in range(len(df)):
                        s = sex[i]
                        s = None if s is None or math.isnan(s) else int(s)
                        if m == "band":
                            col[i] = _num(q.band(param, value[i], s))
                        elif m == "percentile1":
                            col[i] = _num(q.percentile1(param, s))
                        else:
                            raise ValueError("unknown quotient metric %r" % (m,))
                    out[m] = col
    return {"values": out, "warnings": warns}


# ── Classifiers and helpers ──────────────────────────────────────────────────

def classify(name, method, args, missing, n, quiet):
    """
    Call a classifier method once per row, in Python. args maps keyword
    names to arrays; missing maps them to boolean masks — masked entries
    are left out of that row's call, as if the argument was not given.
    Returns character values (with an NA mask) or numeric values.
    """
    n = int(n)
    with _guard(quiet) as warns:
        obj = instance(name)
        fn = getattr(obj, method, None)
        if not callable(fn):
            raise ValueError("%s has no method %r" % (name, method))
        keys = list(args)
        vals = [np.asarray(args[k]).tolist() for k in keys]
        masks = [np.asarray(missing[k], dtype=bool).tolist() for k in keys]
        results = []
        for i in range(n):
            kw = {k: vals[j][i] for j, k in enumerate(keys) if not masks[j][i]}
            try:
                results.append(fn(**kw))
            except Exception as e:
                raise type(e)("row %d: %s" % (i + 1, e)) from e
    na = [r is None or r is pd.NA or (isinstance(r, float) and math.isnan(r)) for r in results]
    present = [r for r, m in zip(results, na) if not m]
    if present and all(isinstance(r, str) for r in present):
        return {"type": "character", "values": ["" if m else r for r, m in zip(results, na)],
                "na": np.array(na, dtype=bool), "warnings": warns}
    numeric = np.array([math.nan if m else float(r) for r, m in zip(results, na)], dtype=float)
    integer = bool(present) and all(isinstance(r, (int, np.integer)) and not isinstance(r, bool)
                                    for r in present)
    return {"type": "integer" if integer else "double", "values": numeric,
            "na": np.array(na, dtype=bool), "warnings": warns}


def sats_correct(predicted, ethnicity, quiet):
    """KOEGELENBERG_2013 SATS correction of predicted values, per row."""
    with _guard(quiet) as warns:
        k = instance("KOEGELENBERG_2013")
        p = np.asarray(predicted, dtype=float).tolist()
        e = np.asarray(ethnicity, dtype=float).tolist()
        out = np.full(len(p), np.nan)
        for i in range(len(p)):
            if math.isnan(p[i]) or math.isnan(e[i]):
                continue
            out[i] = _num(k.correct(p[i], int(e[i])))
    return {"values": out, "warnings": warns}
