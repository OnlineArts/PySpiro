from ..reference import RegressionReference, RegressionResult
from enum import Enum
import importlib.resources
import numpy
import pandas


class SCHULZ_2013(RegressionReference):
    """
    KORA oscillometry reference equations (Schulz et al. 2013).

    Reference values for impulse oscillometry system (IOS/FOT) parameters
    derived from adults of advanced age in the KORA study. Uses a linear
    regression model (not LMS-based); outputs are the 5th, 50th, and 95th
    percentiles directly. ULN = 95th percentile, LLN = 5th percentile.

    Variables: sex (0=female, 1=male), age (years), height (cm), weight (kg).
    Parameters: respiratory resistance R10, R15, R25, R35;
                reactance X10, X20, X25, X35.

    Which equations contain the weight depends on sex, parameter and percentile
    (weight matters more often in women). Results that need a weight are pd.NA
    without one; the others do not depend on it.

    The equations were derived from lung-healthy subjects aged 45-89 years; the
    authors recommend them for ages 45-85. The age is not checked.

    Note: percent() and zscore() are not applicable to this equation set and
    return None. Use percentiles(), lln(), predicted() or uln() instead.

    Citation:
        Schulz H, Flexeder C, Behr J, et al.; KORA Study Group. Reference
        values of impulse oscillometric lung function indices in adults of
        advanced age. PLoS One. 2013;8(5):e63366.
        doi: 10.1371/journal.pone.0063366. PMID: 23691036.
    """

    class Parameters(Enum):
        R10 = 1
        R15 = 2
        R25 = 3
        R35 = 4
        X10 = 5
        X20 = 6
        X25 = 7
        X35 = 8

    _age_range = (45, 89)
    # Every parameter but X35 has a weight coefficient for at least one sex and percentile
    _WEIGHT_PARAMETERS = ('R10', 'R15', 'R25', 'R35', 'X10', 'X20', 'X25')
    _UNITS = {name: "kPa*s/L" for name in ('R10', 'R15', 'R25', 'R35', 'X10', 'X20', 'X25', 'X35')}

    def __init__(self):
        self.__lookup = self.__load_lookup_table()

    def __load_lookup_table(self) -> pandas.DataFrame:
        with (importlib.resources.files('pyspiro.data') / 'schulz_2013_splines.csv').open('rb') as f:
            splines = pandas.read_csv(f, delimiter=";").set_index("Var")
        return splines

    def __get_regression_coeffs(self, sex: int, pct: float, parameter: int):
        for i in ("intercept", "age", "height", "weight"):
            yield self.__lookup["%s_%ss" % (self.Parameters(parameter).name, self.Sex(sex).name.lower())].loc["%s_%s" % (i, pct)]

    _SCALAR_TYPE = numpy.float64
    _ARRAY_REGRESSION = True
    # percent() and zscore() are not defined (they return None); compute() calls them per row
    _VECTORISED_METRICS = ('lln', 'uln', 'predicted')

    def _percentile(self, sex: int, pct: float, parameter: int, age, height, weight):
        """The percentile, or None if its equation needs a weight and none is given."""
        intercept, age_coeff, height_coeff, weight_coeff = self.__get_regression_coeffs(sex, pct=pct, parameter=parameter)
        value = intercept + (age_coeff * age) + (height_coeff * height)
        if pandas.isna(weight_coeff):
            return value
        return None if weight is None else value + (weight_coeff * weight)

    def _regression(self, sex, age, height, ethnicity, weight, parameter) -> RegressionResult:
        na = numpy.isnan(age) | numpy.isnan(height)
        if sex is pandas.NA or self._all_na(na):
            return RegressionResult.missing()
        p5, p50, p95 = (self._percentile(sex, pct, parameter, age, height, weight) for pct in (0.05, 0.50, 0.95))
        return RegressionResult(p50, lln=p5, uln=p95, na=na)

    def percentiles(self, sex: int, age: float, height: float, weight: float = None, parameter: int = None) -> tuple:
        """Return the (5th, 50th, 95th) percentile values; those that need a missing weight are pd.NA."""
        r = self._regression_row(sex, age, height, None, weight, parameter)
        if r.na:
            return pandas.NA, pandas.NA, pandas.NA
        return tuple(pandas.NA if p is None else p for p in (r.lln, r.pred, r.uln))

    def lms(self, sex: int, age: float, height: float, parameter: int = None, value: float = None) -> tuple:
        """Not applicable — SCHULZ_2013 uses direct percentile regression, not LMS; returns (NA, NA, NA)."""
        return pandas.NA, pandas.NA, pandas.NA

    def percent(self, sex: int, age: float, height: float, parameter: int = None, value: float = None, *,
                ethnicity: int = None, weight: float = None):
        """Not applicable — use percentiles() instead."""
        pass

    def zscore(self, sex: int, age: float, height: float, parameter: int = None, value: float = None, *,
               ethnicity: int = None, weight: float = None):
        """Not applicable — use percentiles() instead."""
        pass

    def predicted(self, sex: int, age: float, height: float, weight: float = None, parameter: int = None,
                  value: float = None, *, ethnicity: int = None):
        """Return the median (50th percentile)."""
        return self.percentiles(sex, age, height, weight, parameter)[1]

    def lln(self, sex: int, age: float, height: float, weight: float = None, parameter: int = None,
            value: float = None, *, ethnicity: int = None):
        """Return lower limit of normal (5th percentile)."""
        return self.percentiles(sex, age, height, weight, parameter)[0]

    def uln(self, sex: int, age: float, height: float, weight: float = None, parameter: int = None,
            value: float = None, *, ethnicity: int = None):
        """Return upper limit of normal (95th percentile)."""
        return self.percentiles(sex, age, height, weight, parameter)[2]

    def all(self, sex: int, age: float, height: float, weight: float = None, parameter: int = None,
            value: float = None):
        """Return (lln, median, uln) — i.e. (5th, 50th, 95th percentile) — in a single call."""
        return self.percentiles(sex, age, height, weight, parameter)
