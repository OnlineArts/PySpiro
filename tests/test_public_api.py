"""
The API shared by all reference equations and classifiers: argument names,
age_range(), units and info(), the 'predicted' and 'lms' metrics, the check of
the scale of measured ratios, and the class attributes of the classifiers.
"""

import inspect
import math
import unittest
import warnings

import numpy as np
import pandas as pd

import pyspiro
from pyspiro import (ALQEREM_2019, BOWERMAN_2022, CALOGERO_2013, Classifier, CRAPO_1981, GLI_2012, GLI_2021, GOLD,
                     KUSTER_2008, LMSReference, LOELOE_2025, Reference, RegressionReference, SCHULZ_2013,
                     UnitWarning, compare_equations)

CHILDREN = ('ALQEREM_2021', 'CALOGERO_2013', 'HSU_1979', 'POLGAR_1971', 'QUANJER_1995', 'WANG_1993',
            'WARWICK_1980', 'ZAPLETAL_1987')


def _concrete(base):
    for name in sorted(dir(pyspiro)):
        cls = getattr(pyspiro, name)
        if inspect.isclass(cls) and issubclass(cls, base) and not inspect.isabstract(cls):
            yield name, cls


EQUATIONS = {name: cls() for name, cls in _concrete(Reference)}


def _patient(name):
    return dict(sex=1, age=10.0, height=130.0) if name in CHILDREN else dict(sex=1, age=52.0, height=170.0)


class TestCommonArguments(unittest.TestCase):

    def test_every_metric_accepts_the_base_class_arguments(self):
        for name, eq in EQUATIONS.items():
            for parameter in eq.Parameters:
                value = {'%': 80.0, 'fraction': 0.8}.get(eq.unit(parameter), 3.0)
                for metric in ('percent', 'zscore', 'lln', 'uln', 'predicted'):
                    if name == 'KUSTER_2008' and metric == 'percent' and parameter.name.endswith('_LLN'):
                        continue
                    with self.subTest(equation=name, parameter=parameter.name, metric=metric):
                        getattr(eq, metric)(**_patient(name), ethnicity=1, parameter=parameter, value=value)

    def test_limits_and_predicted_need_no_value(self):
        for name, eq in EQUATIONS.items():
            parameter = list(eq.Parameters)[0]
            ethnicity = {} if eq.Ethnicity is None else {'ethnicity': 1}
            for metric in ('lln', 'uln', 'predicted'):
                with self.subTest(equation=name, metric=metric):
                    call = dict(_patient(name), parameter=parameter, **ethnicity)
                    a, b = getattr(eq, metric)(**call), getattr(eq, metric)(**call, value=3.0)
                    self.assertTrue(a == b if pd.notna(a) else pd.isna(b))

    def test_positional_ethnicity_is_not_mistaken_for_the_parameter(self):
        for eq in (LOELOE_2025(), ALQEREM_2019(), CALOGERO_2013(), GLI_2021()):
            with self.assertRaises(TypeError):
                eq.percent(1, 50, 170, 1, list(eq.Parameters)[0], 3.0)

    def test_unknown_keywords_are_rejected(self):
        for eq in (GLI_2021(), CRAPO_1981()):
            with self.assertRaises(TypeError):
                eq.percent(sex=1, age=50, height=170, parameter=list(eq.Parameters)[0], value=3.0, hight=1)


class TestKusterLLN(unittest.TestCase):

    def test_lln_of_a_parameter_is_its_published_lln_equation(self):
        k, P = KUSTER_2008(), KUSTER_2008.Parameters
        pairs = [(P.FVC, P.FVC_LLN), (P.FEV1, P.FEV1_LLN), (P.MEF75, P.MEF75_LLN), (P.MEF50, P.MEF50_LLN),
                 (P.MEF25, P.MEF25_LLN), (P.FEV1_FVC_PCT, P.FEV1_FVC_LLN), (P.PEF, P.PEF_LLN)]
        self.assertEqual({p for pair in pairs for p in pair}, set(P))
        for parameter, limit in pairs:
            for sex in (0, 1):
                self.assertEqual(k.lln(sex, 45, 170, parameter=parameter), k.lln(sex, 45, 170, parameter=limit))
                self.assertLess(k.lln(sex, 45, 170, parameter=parameter), k.predicted(sex, 45, 170, parameter=parameter))
        df = pd.DataFrame({'sex': [1], 'age': [45], 'height': [175], 'v': [4.5]})
        result = k.compute(df, P.FVC, value_col='v')
        self.assertEqual(result['lln'][0], k.lln(1, 45, 175, parameter=P.FVC_LLN))


class TestAgeRange(unittest.TestCase):

    def test_every_equation_declares_a_range(self):
        for name, eq in EQUATIONS.items():
            with self.subTest(equation=name):
                overall = eq.age_range()
                self.assertIsInstance(overall, tuple)
                self.assertLess(overall[0], overall[1])
                self.assertEqual(tuple(map(float, overall)), tuple(map(float, eq._age_range)))
                for parameter in eq.Parameters:
                    for sex in (0, 1):
                        low, high = eq.age_range(sex, parameter)
                        self.assertTrue(overall[0] <= low < high <= overall[1])

    def test_ranges_by_sex_and_parameter(self):
        a = ALQEREM_2019()
        self.assertEqual((a.age_range(), a.age_range(0), a.age_range(1)), ((18, 83), (18, 78), (18, 83)))
        g = GLI_2012()
        self.assertEqual(g.age_range(1, g.Parameters.FEF75), (3, 90))
        self.assertEqual(g.age_range(1, g.Parameters.FEV1), (3, 95))
        self.assertEqual(g.age_range(1, g.Parameters.FEV075), (3, 7))


class TestInfo(unittest.TestCase):

    def test_info_of_every_equation(self):
        domains = {'spirometry', 'volumes', 'diffusion', 'oscillometry', 'mbw'}
        models = {'LMS', 'regression', 'centile lookup', 'predicted value only'}
        for name, eq in EQUATIONS.items():
            with self.subTest(equation=name):
                info = type(eq).info()
                self.assertEqual(info['equation'], name)
                self.assertIn(info['domain'], domains)
                self.assertIn(info['model'], models)
                self.assertEqual(list(info['units']), [p.name for p in eq.Parameters])
        with_ethnicity = {n for n, eq in EQUATIONS.items() if eq.info()['ethnicity']}
        self.assertEqual(with_ethnicity, {'GLI_2012', 'HANKINSON_1999', 'HSU_1979', 'LOUW_1996', 'WANG_1993'})

    def test_units_fit_the_predicted_values(self):
        plausible = {'%': (10, 100), 'fraction': (0.5, 1), 'L': (0.8, 9), 'L/s': (0.4, 13), 'L/min': (30, 200),
                     's': (1, 5), 'Hz': (5, 30), 'mmol/min/kPa': (5, 15), 'mL/min/mmHg': (15, 45),
                     'mmol/min/kPa/L': (1, 2.5), 'mL/min/mmHg/L': (3, 6), 'kPa*s/L': (-0.1, 0.4),
                     'hPa*s/L': (-6, 10), 'hPa/L': (5, 40), 'turnovers': (5, 9)}
        for name, eq in EQUATIONS.items():
            for parameter in eq.Parameters:
                extra = {'weight': 75.0} if eq.info()['weight_parameters'] else {}
                eq.set_strategy('closest')
                predicted = eq.predicted(**_patient(name), ethnicity=1, parameter=parameter, **extra)
                eq.set_strategy('ignore')
                if pd.isna(predicted):
                    self.assertTrue(name == 'KUSTER_2008' and parameter.name.endswith('_LLN'), (name, parameter))
                    continue
                low, high = plausible[eq.unit(parameter)]
                self.assertTrue(low <= predicted <= high, (name, parameter.name, predicted, eq.unit(parameter)))


class TestRatioScale(unittest.TestCase):

    def _warnings(self, fn):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            fn()
        self.assertTrue(all(w.filename == __file__ for w in caught))
        return [str(w.message) for w in caught if w.category is UnitWarning]

    def test_wrong_scale_warns_in_every_equation_with_a_ratio(self):
        checked = 0
        for name, eq in EQUATIONS.items():
            for parameter in eq.Parameters:
                if eq._quantity(parameter) not in eq._VOLUME_RATIOS or parameter.name.endswith('_LLN'):
                    continue
                right, wrong = (80.0, 0.8) if eq.unit(parameter) == '%' else (0.8, 80.0)
                call = dict(_patient(name), ethnicity=1, parameter=parameter)
                if name in ('GLI_2012',) and parameter.name == 'FEV075FVC':
                    call['age'] = 6.0
                extra = {'weight': 75.0} if eq.info()['weight_parameters'] else {}
                with self.subTest(equation=name, parameter=parameter.name):
                    self.assertEqual(self._warnings(lambda: eq.percent(**call, value=right, **extra)), [])
                    messages = self._warnings(lambda: eq.percent(**call, value=wrong, **extra))
                    self.assertEqual(len(messages), 1)
                    self.assertIn('%s: %s is expected' % (name, parameter.name), messages[0])
                    checked += 1
        self.assertGreater(checked, 20)

    def test_messages(self):
        g, P = GLI_2021(), GLI_2021.Parameters
        self.assertEqual(self._warnings(lambda: g.zscore(1, 45, 175, P.RV_TLC, 0.42)),
                         ['GLI_2021: RV_TLC is expected in percent (0-100), got 0.42'])
        df = pd.DataFrame({'sex': 1, 'age': 45.0, 'height': 175.0, 'v': [0.42, 40.0, 0.38, np.nan]})
        self.assertEqual(self._warnings(lambda: g.compute(df, P.RV_TLC, value_col='v')),
                         ['GLI_2021: RV_TLC is expected in percent (0-100), got 0.42 (2 values)'])
        self.assertEqual(self._warnings(lambda: g.compute(df, P.RV_TLC, metrics=('lln',))), [])
        b = BOWERMAN_2022()
        self.assertEqual(self._warnings(lambda: b.percent(1, 45, 175, b.Parameters.FEV1FVC, 78.0)),
                         ['BOWERMAN_2022: FEV1FVC is expected as a fraction (0-1), got 78'])
        self.assertEqual(self._warnings(lambda: b.percent(1, 45, 175, b.Parameters.FEV1, 1.2)), [])


class TestPredictedAndLmsMetrics(unittest.TestCase):

    def test_percent_is_relative_to_predicted(self):
        for name, eq in EQUATIONS.items():
            for parameter in eq.Parameters:
                extra = {'weight': 75.0} if eq.info()['weight_parameters'] else {}
                if name == 'SCHULZ_2013' or (name == 'KUSTER_2008' and parameter.name.endswith('_LLN')):
                    continue
                call = dict(_patient(name), ethnicity=1, parameter=parameter, **extra)
                predicted = eq.predicted(**call)
                if pd.isna(predicted) or parameter.name.startswith('Xrs'):
                    continue
                self.assertAlmostEqual(eq.percent(**call, value=float(predicted)), 100.0, places=2)

    def test_lms_columns(self):
        df = pd.DataFrame({'sex': [1, 0, 1], 'age': [40.0, 50.0, 3.0], 'height': [175.0, 165.0, 90.0]})
        for eq, parameter in ((GLI_2021(), GLI_2021.Parameters.TLC), (ALQEREM_2019(), ALQEREM_2019.Parameters.FEF50),
                              (CRAPO_1981(), CRAPO_1981.Parameters.FVC), (SCHULZ_2013(), SCHULZ_2013.Parameters.R10)):
            result = eq.compute(df, parameter, metrics=('lln', 'lms'))
            self.assertEqual(list(result.columns), ['lln', 'L', 'M', 'S'])
            for i, row in df.iterrows():
                expected = eq.lms(int(row['sex']), row['age'], row['height'], parameter=parameter)
                for column, value in zip('LMS', expected):
                    got = result[column][i]
                    self.assertTrue(pd.isna(got) if pd.isna(value) else math.isclose(got, value, rel_tol=1e-12))

    def test_empty_frame(self):
        empty = pd.DataFrame({'sex': [], 'age': [], 'height': []})
        for eq in (GLI_2021(), CRAPO_1981()):
            result = eq.compute(empty, list(eq.Parameters)[0], metrics=('predicted', 'lms'))
            self.assertEqual((list(result.columns), len(result)), (['predicted', 'L', 'M', 'S'], 0))


class TestClassifierAttributes(unittest.TestCase):

    def test_levels_are_readable_from_the_class(self):
        for name, cls in _concrete(Classifier):
            with self.subTest(classifier=name):
                self.assertIsInstance(cls.levels, tuple)
                self.assertGreater(len(cls.levels), 1)
                self.assertIs(cls.experimental, name == 'PCD_SEVERITY')
                self.assertEqual(list(cls.levels), cls().get_order())


class TestSetOrder(unittest.TestCase):

    def test_changes_this_instance_only(self):
        for name, cls in _concrete(Classifier):
            with self.subTest(classifier=name):
                classifier, reverse = cls(), list(reversed(cls.levels))
                classifier.set_order(reverse)
                self.assertEqual(classifier.get_order(), reverse)
                self.assertEqual(cls().get_order(), list(cls.levels))

    def test_order_is_independent_of_the_callers_lists(self):
        gold, order = GOLD(), [4, 3, 2, 1]
        gold.set_order(order)
        order.append(5)
        gold.get_order().append(6)
        self.assertEqual(gold.get_order(), [4, 3, 2, 1])
        GOLD().get_order().append(5)
        self.assertEqual(GOLD().get_order(), [1, 2, 3, 4])

    def test_rejects_other_stages(self):
        gold = GOLD()
        for order in ([1, 2, 3], [1, 2, 3, 4, 5], [1, 2, 3, 3], ['Mild'], []):
            with self.assertRaises(ValueError):
                gold.set_order(order)
        self.assertEqual(gold.get_order(), [1, 2, 3, 4])


class TestPackage(unittest.TestCase):

    def test_version(self):
        self.assertRegex(pyspiro.__version__, r'^\d+\.\d+\.\d+')

    def test_base_classes_are_exported(self):
        self.assertTrue(issubclass(GLI_2012, LMSReference))
        self.assertTrue(issubclass(CRAPO_1981, RegressionReference))

    def test_compare_equations_asks_for_ethnicity_only_where_it_is_used(self):
        patient = {'sex': 1, 'age': 45, 'height': 175, 'FEV1': 3.5}
        result = compare_equations(patient, GLI_2012.Parameters.FEV1, [GLI_2012(), KUSTER_2008()])
        self.assertEqual(result['applicable'].tolist(), [False, True])


if __name__ == '__main__':
    unittest.main()
