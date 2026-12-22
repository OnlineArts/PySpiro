"""
Out-of-range and missing inputs, for every reference equation.

'closest' must evaluate an age or height beyond the limits at the nearest
limit for which the equation has a value; a missing input stays missing under
both strategies; a missing weight only affects results that depend on it.
"""

import contextlib
import io
import unittest
import warnings

import numpy as np
import pandas as pd

import pyspiro
from pyspiro import (ALQEREM_2021, CALOGERO_2013, GLI_2012, GLI_2017, GLI_2021, HANKINSON_1999, KUBOTA_2014,
                     KUSTER_2008, LOELOE_2025, PEREIRA_2007, RAMSEY_2024, SCAPIS_2023, SCHULZ_2013, WANG_1993,
                     AGARWAL_2020)

NAN = float('nan')
MISSING = (NAN, None, pd.NA)
STRATEGIES = ('ignore', 'closest')
METRICS = ('percent', 'zscore', 'lln', 'uln', 'predicted')
CHILDREN = ('ALQEREM_2021', 'CALOGERO_2013', 'HSU_1979', 'POLGAR_1971', 'QUANJER_1995', 'WANG_1993',
            'WARWICK_1980', 'ZAPLETAL_1987')

EQUATIONS = {}
for _name in sorted(dir(pyspiro)):
    _cls = getattr(pyspiro, _name)
    if isinstance(_cls, type) and issubclass(_cls, pyspiro.Reference) and not getattr(_cls, '__abstractmethods__', None):
        EQUATIONS[_name] = _cls()


def _frame(eq, **columns):
    """Rows for compute(), with an ethnicity code for the equations that need one."""
    df = pd.DataFrame(columns)
    return df.assign(eth=1) if eq.Ethnicity is not None else df


def _compute(eq, df, parameter, metrics=METRICS, strategy='ignore', **kwargs):
    eq.set_strategy(strategy)
    if eq.Ethnicity is not None:
        kwargs['ethnicity_col'] = 'eth'
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            # percent() of the LLN-only parameters of KUSTER_2008 raises
            if type(eq) is KUSTER_2008 and parameter.name.endswith('_LLN'):
                metrics = tuple(m for m in metrics if m != 'percent')
            return eq.compute(df, parameter, value_col='value', metrics=metrics, **kwargs)
    finally:
        eq.set_strategy('ignore')


def _same(a, b):
    """Equal values, or both missing."""
    return bool(pd.isna(b)) if pd.isna(a) else bool(pd.notna(b) and a == b)


def _cases():
    """(name, equation, parameter, sex) of all equations."""
    for name, eq in EQUATIONS.items():
        for parameter in eq.Parameters:
            for sex in (0, 1):
                yield name, eq, parameter, sex


class TestClosestGivesTheNearestLimit(unittest.TestCase):

    def test_every_equation_and_parameter_has_a_value_beyond_its_limits(self):
        """Whatever has a value somewhere has one for every age and height with 'closest'."""
        ages, heights = np.meshgrid([0.5, 3, 5, 6.5, 7.9, 17.9, 40, 69.4, 85, 92, 93.5, 94.5, 110],
                                    [60, 100, 141, 160, 184, 187, 200, 225])
        for name, eq, parameter, sex in _cases():
            with self.subTest(equation=name, parameter=parameter.name, sex=sex):
                df = _frame(eq, sex=sex, age=ages.ravel(), height=heights.ravel(), value=1.0, weight=70.0)
                result = _compute(eq, df, parameter, ('predicted',), 'closest', weight_col='weight')['predicted']
                self.assertIn(int(result.notna().sum()), (0, len(df)))

    def test_ages_outside_the_age_range_equal_its_limits(self):
        unchecked = ('CALOGERO_2013', 'SCHULZ_2013')      # do not check the age
        for name, eq, parameter, sex in _cases():
            if name in unchecked:
                continue
            with self.subTest(equation=name, parameter=parameter.name, sex=sex):
                low, high = eq.age_range(sex, parameter)
                small = 130.0 if low < 12 else 165.0       # some height ranges depend on the age
                df = _frame(eq, sex=sex, age=[low, low - 3, high, high + 5],
                            height=[small, small, 165.0, 165.0], value=1.0, weight=70.0)
                at_low, below, at_high, above = _compute(eq, df, parameter, ('predicted',), 'closest',
                                                         weight_col='weight')['predicted']
                if pd.isna(at_low):         # no equation for this sex
                    self.assertTrue(all(pd.isna(v) for v in (below, at_high, above)))
                    continue
                self.assertEqual(below, at_low)
                self.assertEqual(above, at_high)
                # 'ignore': a value at the limits, none beyond them
                ignored = _compute(eq, df, parameter, ('predicted',), weight_col='weight')['predicted']
                self.assertEqual([pd.isna(v) for v in ignored], [False, True, False, True])

    def test_kubota_clamps_to_the_last_tabulated_age(self):
        k, P = KUBOTA_2014(), KUBOTA_2014.Parameters
        self.assertEqual(k.age_range(0, P.FEV1), (17, 93))
        self.assertEqual(k.age_range(1, P.VC), (17, 90))
        self.assertEqual(k.age_range(1, P.FEV1), (17, 95))
        self.assertEqual(k.age_range(), (17, 95))
        inside = k.predicted(0, 93.5, 155, P.FEV1)        # row 93 covers the whole year
        self.assertTrue(pd.isna(k.predicted(0, 94, 155, P.FEV1)))
        k.set_strategy('closest')
        self.assertEqual(k.predicted(0, 93.5, 155, P.FEV1), inside)
        for age in (94, 95, 99):
            self.assertEqual(k.predicted(0, age, 155, P.FEV1), k.predicted(0, 93, 155, P.FEV1))
            self.assertEqual(k.lln(1, age, 170, P.VC), k.lln(1, 90, 170, P.VC))

    def test_loeloe_clamps_tall_females_to_the_tabulated_height(self):
        eq, P = LOELOE_2025(), LOELOE_2025.Parameters
        self.assertTrue(pd.isna(eq.percent(0, 50, 187, P.FEV1, 3.0)))
        self.assertFalse(pd.isna(eq.percent(1, 50, 187, P.FEV1, 3.0)))
        eq.set_strategy('closest')
        self.assertEqual(eq.percent(0, 50, 187, P.FEV1, 3.0), eq.percent(0, 50, 185, P.FEV1, 3.0))
        self.assertEqual(eq.percent(1, 50, 195, P.FEV1, 3.0), eq.percent(1, 50, 189, P.FEV1, 3.0))

    def test_wang_fef25_75_starts_at_8_years(self):
        eq, P = WANG_1993(), WANG_1993.Parameters
        call = dict(sex=1, height=125, ethnicity=1, value=1.8)
        self.assertTrue(pd.isna(eq.percent(age=7, parameter=P.FEF25_75, **call)))
        eq.set_strategy('closest')
        self.assertEqual(eq.percent(age=6.5, parameter=P.FEF25_75, **call),
                         eq.percent(age=8, parameter=P.FEF25_75, **call))
        self.assertNotEqual(eq.percent(age=6.5, parameter=P.FVC, **call), eq.percent(age=8, parameter=P.FVC, **call))


class TestMissingInputs(unittest.TestCase):

    def test_scalar_methods(self):
        calls = [(GLI_2021(), 40, 178, GLI_2021.Parameters.TLC, {}),
                 (GLI_2012(), 40, 178, GLI_2012.Parameters.FEV1, {'ethnicity': 1}),
                 (GLI_2012(), 5, 110, GLI_2012.Parameters.FEV075, {'ethnicity': 1}),
                 (ALQEREM_2021(), 10, 140, ALQEREM_2021.Parameters.FEV1, {}),
                 (SCAPIS_2023(), 55, 170, SCAPIS_2023.Parameters.pre_BD_FEV1, {}),
                 (RAMSEY_2024(), 40, 170, RAMSEY_2024.Parameters.FRC, {}),
                 (KUBOTA_2014(), 40, 170, KUBOTA_2014.Parameters.FEV1, {}),
                 (KUSTER_2008(), 40, 170, KUSTER_2008.Parameters.FEV1, {}),
                 (HANKINSON_1999(), 40, 170, HANKINSON_1999.Parameters.FEV1, {'ethnicity': 1}),
                 (PEREIRA_2007(), 40, 170, PEREIRA_2007.Parameters.FEV1, {}),
                 (AGARWAL_2020(), 40, 170, AGARWAL_2020.Parameters.FEV1, {}),
                 (LOELOE_2025(), 40, 170, LOELOE_2025.Parameters.FEV1, {})]
        for eq, age, height, parameter, extra in calls:
            for strategy in STRATEGIES:
                eq.set_strategy(strategy)
                call = lambda a, h: eq.percent(sex=1, age=a, height=h, parameter=parameter, value=3.0, **extra)
                self.assertFalse(pd.isna(call(age, height)))
                for missing in MISSING:
                    with self.subTest(equation=type(eq).__name__, strategy=strategy, missing=missing):
                        self.assertIs(call(missing, height), pd.NA)
                        self.assertTrue(pd.isna(call(age, missing)))

    def test_compute_every_equation(self):
        for name, eq, parameter, sex in _cases():
            age, height = (10.0, 130.0) if name in CHILDREN else (52.0, 165.0)
            complete = _frame(eq, sex=sex, age=[age] * 3, height=[height] * 3, value=3.0, weight=70.0)
            df = complete.copy()
            df.loc[1, 'age'] = np.nan
            df.loc[2, 'height'] = np.nan
            for strategy in STRATEGIES:
                with self.subTest(equation=name, parameter=parameter.name, sex=sex, strategy=strategy):
                    result = _compute(eq, df, parameter, strategy=strategy, weight_col='weight')
                    reference = _compute(eq, complete, parameter, strategy=strategy, weight_col='weight')
                    for metric in result:
                        whole, no_age, no_height = result[metric]
                        expected = reference[metric][0]
                        self.assertTrue(_same(whole, expected))
                        # CALOGERO_2013 does not use the age; a height that does not matter changes nothing
                        self.assertTrue(pd.isna(no_age) or (name == 'CALOGERO_2013' and _same(no_age, expected)))
                        self.assertTrue(pd.isna(no_height) or _same(no_height, expected))

    def test_missing_is_not_reported_as_out_of_range(self):
        g = GLI_2017()
        g.set_silence(False)
        for strategy in STRATEGIES:
            g.set_strategy(strategy)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                g.compute(pd.DataFrame({'sex': [1], 'age': [NAN], 'height': [170.0]}), g.Parameters.TLCO,
                          metrics=('lln',))
                g.lln(1, NAN, 170, g.Parameters.TLCO)
            self.assertEqual(out.getvalue(), '')

    def test_nullable_columns(self):
        g, P = GLI_2017(), GLI_2017.Parameters
        df = pd.DataFrame({'sex': pd.array([1, 1], dtype='Int64'), 'age': pd.array([40, None], dtype='Float64'),
                           'height': [170, 170], 'v': pd.Series([8.0, 8.0], dtype=object)})
        result = g.compute(df, P.TLCO, value_col='v', metrics=('percent',))['percent']
        self.assertEqual(result[0], g.percent(1, 40, 170, P.TLCO, 8.0))
        self.assertTrue(pd.isna(result[1]))


class TestMissingWeight(unittest.TestCase):

    EQUATIONS_WITH_WEIGHT = [eq for eq in EQUATIONS.values() if eq.info()['weight_parameters']]

    def test_weight_parameters_are_those_that_depend_on_weight(self):
        for name, eq in EQUATIONS.items():
            depends = []
            for parameter in eq.Parameters:
                df = _frame(eq, sex=[0, 0, 1, 1], age=10.0 if name in CHILDREN else 52.0,
                            height=130.0 if name in CHILDREN else 165.0, value=3.0, weight=[50.0, 90.0] * 2)
                result = _compute(eq, df, parameter, weight_col='weight')
                if any(pd.notna(result[m][i]) and result[m][i] != result[m][i + 1] for m in result for i in (0, 2)):
                    depends.append(parameter.name)
            self.assertEqual(tuple(depends), eq.info()['weight_parameters'], name)
        self.assertEqual(len(self.EQUATIONS_WITH_WEIGHT), 5)

    def test_nan_weight_equals_weight_none_and_no_weight_col(self):
        for eq in self.EQUATIONS_WITH_WEIGHT:
            for parameter in eq.Parameters:
                for sex in (0, 1):
                    df = _frame(eq, sex=sex, age=52.0, height=165.0, value=3.0, weight=[70.0, np.nan])
                    result = _compute(eq, df, parameter, weight_col='weight')
                    without = _compute(eq, df.drop(columns='weight'), parameter)
                    for metric in result:
                        with self.subTest(equation=type(eq).__name__, parameter=parameter.name, sex=sex, metric=metric):
                            with warnings.catch_warnings():
                                warnings.simplefilter('ignore')
                                scalar = getattr(eq, metric)(sex=sex, age=52.0, height=165.0, parameter=parameter,
                                                             value=3.0, weight=None)
                            for got in (result[metric][1], without[metric][0]):
                                self.assertTrue(_same(got, scalar), (got, scalar))

    def test_pereira_parameters_without_weight_keep_their_value(self):
        df = pd.DataFrame({'sex': [1, 1], 'age': [45, 45], 'height': [175, 175], 'fev1': [3.2, 3.2],
                           'weight': [80.0, np.nan]})
        eq, P = PEREIRA_2007(), PEREIRA_2007.Parameters
        args = dict(value_col='fev1', weight_col='weight', metrics=('percent', 'lln'))
        result = eq.compute(df, P.FEV1, **args)
        self.assertEqual(result['percent'].tolist(), [80.16, 80.16])
        self.assertEqual(result['lln'][0], result['lln'][1])
        self.assertEqual(eq.compute(df, P.FEV1_WT, **args)['percent'].isna().tolist(), [False, True])

    def test_required_weight_argument_still_needs_the_column(self):
        class Weighted(PEREIRA_2007):
            def lln(self, sex, age, height, weight, parameter=None):
                return weight

        df = pd.DataFrame({'sex': [1], 'age': [45], 'height': [175]})
        with self.assertRaises(ValueError):
            Weighted().compute(df, PEREIRA_2007.Parameters.FEV1, metrics=('lln',))


class TestSchulzWeight(unittest.TestCase):

    def setUp(self):
        self.eq, self.P = SCHULZ_2013(), SCHULZ_2013.Parameters

    def test_weight_is_needed_per_sex_and_percentile(self):
        # Table S1: percentile equations with a weight coefficient
        needs = {(1, 'R10'): 'p', (1, 'R15'): 'lp', (1, 'R25'): 'p', (1, 'R35'): 'p',
                 (1, 'X10'): 'p', (1, 'X20'): 'pu', (1, 'X25'): 'p', (1, 'X35'): '',
                 (0, 'R10'): 'lp', (0, 'R15'): 'lp', (0, 'R25'): 'lp', (0, 'R35'): 'p',
                 (0, 'X10'): 'lpu', (0, 'X20'): 'pu', (0, 'X25'): 'p', (0, 'X35'): ''}
        for (sex, name), letters in needs.items():
            with self.subTest(sex=sex, parameter=name):
                without = self.eq.percentiles(sex, 60, 170, None, self.P[name])
                self.assertEqual(''.join(c for c, v in zip('lpu', without) if v is pd.NA), letters)
                with_weight = self.eq.percentiles(sex, 60, 170, 80, self.P[name])
                for a, b in zip(without, with_weight):
                    if a is not pd.NA:
                        self.assertEqual(a, b)

    def test_limits_need_neither_value_nor_weight(self):
        self.assertAlmostEqual(self.eq.lln(1, 45, 175, parameter=self.P.R10), 0.1808553, places=6)
        self.assertEqual(self.eq.lln(1, 45, 175, NAN, self.P.R10), self.eq.lln(1, 45, 175, 80, self.P.R10))


class TestSilence(unittest.TestCase):

    def _output(self, eq):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            eq.percent(1, 85, 178, parameter=eq.Parameters.TLC, value=5.1)
            eq.compute(pd.DataFrame({'sex': [1], 'age': [85.0], 'height': [178.0]}), eq.Parameters.TLC,
                       metrics=('lln',))
        return out.getvalue()

    def test_closest_is_silent_by_default_and_on_request(self):
        eq = GLI_2021()
        eq.set_strategy('closest')
        self.assertEqual(self._output(eq), '')
        eq.set_silence(False)
        self.assertEqual(self._output(eq).count('Set age to 80.00 from 85.00'), 2)
        eq.set_silence(True)
        self.assertEqual(self._output(eq), '')


if __name__ == '__main__':
    unittest.main()
