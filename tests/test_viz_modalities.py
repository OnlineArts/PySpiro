"""Centile plots for every equation class: spirometry, volumes, diffusion, oscillometry, MBW."""
import inspect
import unittest
import warnings

import numpy as np
import pandas as pd

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import scipy  # noqa: F401
    plotting_available = True
except ImportError:
    plotting_available = False

import pyspiro
from pyspiro import (CALOGERO_2013, CHHABRA_2014, CHOI_2005, GLI_2012, GLI_2017, GLI_2021, KNOX_BROWN_2026,
                     PRATA_2018, SCHULZ_2013)
from pyspiro.src.viz import plot_centile_curves, plot_quotient_centiles

EQUATIONS = {name: cls for name, cls in vars(pyspiro).items()
             if inspect.isclass(cls) and issubclass(cls, pyspiro.Reference) and not inspect.isabstract(cls)}


def _curves(fig):
    """{percentile label: y values} of the centile curves of a chart."""
    return {line.get_label().split()[0]: line.get_ydata() for line in fig.axes[0].get_lines()
            if line.get_label().endswith('percentile')}


@unittest.skipUnless(plotting_available, "matplotlib or scipy not installed")
class TestEveryEquation(unittest.TestCase):

    def tearDown(self):
        plt.close('all')

    def test_curves_are_the_lln_predicted_value_and_uln(self):
        """5th, 50th and 95th percentile equal lln(), predicted() and uln(), and are drawn whenever these exist."""
        # the limits are at z = -/+1.645, the 5th and 95th percentile at 1.64485
        from scipy import stats
        low, high = (100 * stats.norm.cdf(z) for z in (-1.645, 1.645))
        for name, cls in EQUATIONS.items():
            equation = cls()
            equation.set_silence(True)
            for parameter in cls.Parameters:
                with self.subTest(equation=name, parameter=parameter.name):
                    age_range = equation.age_range(1, parameter)
                    patient = dict(sex=1, height=170.0 if age_range[1] >= 25 else 130.0, parameter=parameter,
                                   ethnicity=None if cls.Ethnicity is None else 1, weight=70.0)
                    fig, ax = plt.subplots(figsize=(2, 2))
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore')
                        plot_centile_curves(equation, ax=ax, percentiles=[low, 50, high], **patient)
                    curves = _curves(fig)
                    self.assertIn(equation.unit(parameter).replace('*', '\u00b7'), ax.get_ylabel())
                    ages = np.linspace(age_range[0], age_range[1], 100)
                    self.assertIn(f'{low}th' if parameter.name.endswith('_LLN') else '50th', curves)
                    for label, method in ((f'{low}th', 'lln'), ('50th', 'predicted'), (f'{high}th', 'uln')):
                        for i in (0, 20, 50, 80, 99):
                            kwargs = dict(patient, age=ages[i])
                            if 'weight' not in inspect.signature(getattr(equation, method)).parameters:
                                del kwargs['weight']
                            expected = getattr(equation, method)(**kwargs)
                            drawn = curves[label][i] if label in curves else np.nan
                            if pd.isna(expected):
                                self.assertTrue(np.isnan(drawn), (label, ages[i], drawn))
                            else:
                                self.assertAlmostEqual(drawn, expected, delta=6e-5)     # CALOGERO rounds to 4 digits
                    plt.close(fig)


@unittest.skipUnless(plotting_available, "matplotlib or scipy not installed")
class TestPlotOptions(unittest.TestCase):

    def tearDown(self):
        plt.close('all')

    def test_axis_label_names_parameter_and_unit(self):
        for cls, parameter, label in ((GLI_2012, 'FEV1', 'FEV1 (L)'), (GLI_2012, 'FEF75', 'FEF75 (L/s)'),
                                      (GLI_2017, 'KCO_SI', 'KCO (mmol/min/kPa/L)'), (GLI_2021, 'RV_TLC', 'RV/TLC (%)'),
                                      (CALOGERO_2013, 'Rrs8', 'Rrs8 (hPa\u00b7s/L)')):
            for parameter in (cls.Parameters[parameter], cls.Parameters[parameter].value):
                fig = plot_centile_curves(cls(), 1, 150, parameter, percentiles=[50],
                                          ethnicity=None if cls.Ethnicity is None else 1)
                self.assertEqual(fig.axes[0].get_ylabel(), label)

    def test_all_standard_percentiles_of_a_regression_are_ordered(self):
        for parameter in CALOGERO_2013.Parameters:
            with self.subTest(parameter=parameter.name):
                curves = _curves(plot_centile_curves(CALOGERO_2013(), 1, 130, parameter))
                self.assertEqual(list(curves), ['5th', '25th', '50th', '75th', '95th'])
                self.assertTrue((np.diff(list(curves.values()), axis=0) > 0).all())

    def test_unavailable_percentiles_are_left_out_with_a_warning(self):
        for cls, parameter, drawn, missing in ((SCHULZ_2013, 'R10', ['5th', '50th', '95th'], '25th, 75th'),
                                               (PRATA_2018, 'FVC', ['5th', '50th'], '25th, 75th, 95th')):
            with self.subTest(equation=cls.__name__), self.assertWarnsRegex(UserWarning, missing):
                fig = plot_centile_curves(cls(), 1, 170, cls.Parameters[parameter], weight=70)
                self.assertEqual(list(_curves(fig)), drawn)

    def test_weight(self):
        with self.assertWarnsRegex(UserWarning, 'may need weight='):
            fig = plot_centile_curves(CHHABRA_2014(), 1, 170, CHHABRA_2014.Parameters.FVC)
        self.assertEqual(_curves(fig), {})
        fig = plot_centile_curves(CHHABRA_2014(), 1, 170, CHHABRA_2014.Parameters.FVC, weight=70)
        self.assertEqual(len(_curves(fig)), 5)
        self.assertIn('70 kg', fig.axes[0].get_title())
        fig = plot_centile_curves(CHHABRA_2014(), 1, 170, CHHABRA_2014.Parameters.FEV1, weight=70)
        self.assertNotIn('kg', fig.axes[0].get_title())

    def test_single_and_unusual_percentiles(self):
        fig = plot_centile_curves(GLI_2021(), 1, 170, GLI_2021.Parameters.TLC, percentiles=[10])
        self.assertEqual(list(_curves(fig)), ['10th'])
        fig = plot_centile_curves(GLI_2021(), 1, 170, GLI_2021.Parameters.TLC, percentiles=[1, 2.5, 3, 11, 97.5])
        self.assertEqual(list(_curves(fig)), ['1st', '2.5th', '3rd', '11th', '97.5th'])

    def test_missing_ethnicity(self):
        with self.assertRaisesRegex(TypeError, 'ethnicity='):
            plot_centile_curves(GLI_2012(), 1, 170, GLI_2012.Parameters.FEV1)

    def test_quotient_axis_converts_percent_to_the_quotients_fraction(self):
        equation, quotient = CHOI_2005(), KNOX_BROWN_2026()
        fig = plot_quotient_centiles(equation, quotient, 1, 170, equation.Parameters.FEV1FVC, percentiles=[50])
        expected = quotient.quotient(quotient.Parameters.FEV1FVC,
                                     equation.predicted(1, equation.age_range(1)[0], 170,
                                                        parameter=equation.Parameters.FEV1FVC) / 100, sex=1)
        self.assertAlmostEqual(_curves(fig)['50th'][0], expected, delta=0.00501)     # quotient() rounds to 2 digits


if __name__ == '__main__':
    unittest.main()
