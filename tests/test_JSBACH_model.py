import os
import shutil
import unittest
import numpy as np
import pandas as pd
import xarray as xr
import rioxarray  # noqa: F401  (registers the .rio accessor used below)
from collections import namedtuple
from scipy.integrate import solve_ivp
from soil_diskin.age_dist_utils import calc_age_dist_cdf
from soil_diskin.compartmental_models import JSBACH
from soil_diskin.constants import DAYS_PER_YEAR, SECS_PER_DAY, T_MELT
from soil_diskin.data_wrangling import jsbach_forcing, jsbach_site_forcing
import subprocess

from notebooks.experimental.monthly_orbit import YearlyOrbit, monthly_operators

from tests.conftest import require_inputs

JSBACH_FORCING_DIR = 'data/model_params/JSBACH'
JSBACH_FORCING_FILES = [f'{JSBACH_FORCING_DIR}/JSBACH_S3_{v}.nc'
                        for v in ('tas', 'pr', 'npp')]

# The Fortran reference is the unmodified JSBACH yasso routine, built on demand.
# Neither the sources nor the compiler are in git, so the comparison is skipped
# where they are unavailable.
JSBACH_FORTRAN_DIR = 'tests/test_data/jsbach'
JSBACH_FORTRAN_RUNNER = f'{JSBACH_FORTRAN_DIR}/testing_src/run_yasso_test.sh'
JSBACH_FORTRAN_OUTPUT = f'{JSBACH_FORTRAN_DIR}/yasso_output.csv'

# days_per_year in mo_carbon_constants.f90; yasso steps with 1/365.25 of a year,
# which differs from the 365 that DAYS_PER_YEAR uses elsewhere in this project.
JSBACH_DAYS_PER_YEAR = 365.25

class TestJSBACH(unittest.TestCase):
    """Test suite for JSBACH compartmental model."""

    def setUp(self):
        """Set up minimal config and environment data for testing."""
        JSBACHConfig = namedtuple('JSBACHConfig', ['placeholder'])
        self.config = JSBACHConfig(placeholder=True)
        
        JSBACHEnv = namedtuple('JSBACHEnv', ['I', 'T', 'P', 'd'])
        self.env_params = JSBACHEnv(
            I=np.ones(12),
            T=np.random.rand(12) * 20 + 10,  # Temperature 10-30°C
            P=np.random.rand(12) * 100 + 50,  # Precipitation 50-150mm
            d=0.1  # CWD diameter
        )

    def test_initialization(self):
        """Test that JSBACH can be instantiated."""
        model = JSBACH(self.config, self.env_params)
        self.assertIsInstance(model, JSBACH)
        self.assertIsNotNone(model.A)
        self.assertIsNotNone(model.K)
        self.assertIsNotNone(model.u)

    @unittest.skipUnless(
        os.path.exists(JSBACH_FORTRAN_RUNNER)
        and shutil.which(os.environ.get('FC', 'gfortran')),
        f"needs {JSBACH_FORTRAN_RUNNER} and a Fortran compiler"
    )
    def test_comparison_with_fortran(self):
        """Test JSBACH output against Fortran implementation.

        Both sides take one daily Euler step from pools of 1 mol(C)/m2 under a
        constant 25 C / 1 m-per-year climate, for the non-woody litter pools.

        The step uses JSBACH's own year length rather than DAYS_PER_YEAR, so
        that the two discretisations are identical and any difference is a real
        difference in the model. Under that setup the implementations agree to
        ~2e-16; at DAYS_PER_YEAR = 365 the year-length mismatch alone costs
        3e-5, which is coarse enough to hide a 1% error in a transfer
        coefficient.
        """
        # Parameters from JSBACH documentation in
        # from https://pure.mpg.de/rest/items/item_3279802_26/component/file_3316522/content#page=107.51 and 
        # https://gitlab.dkrz.de/icon/icon-model/-/blob/release-2024.10-public/externals/jsbach/src/carbon/mo_carbon_process.f90
        a_i = np.array([0.72, 5.9, 0.28, 0.031])
        a_h = 0.0016
        b1 = 9.5e-2
        b2 = -1.4e-3
        gamma = -1.21
        phi1 = -1.71
        phi2 = 0.86
        r = -0.306

        # Create JSBACH config
        JSBACH_config = namedtuple('Config', ['a_i', 'a_h', 'b1', 'b2', 'gamma', 'phi1', 'phi2', 'r'])
        config = JSBACH_config(a_i = a_i, a_h = a_h, b1 = b1, b2 = b2, gamma = gamma, phi1 = phi1, phi2 = phi2, r = r)
        
        # Create environment parameters. The annual litter input is one day's
        # worth per day, so that the Euler step below sees an input of 1.
        one_vec = np.ones(12)
        JSBACH_env_params = namedtuple('EnvParams', ['I', 'T', 'P', 'd'])
        env_params = JSBACH_env_params(one_vec * JSBACH_DAYS_PER_YEAR, 25 * one_vec, one_vec, 4)

        # Instantiate model and compute output
        model = JSBACH(config=config, env_params=env_params)
        output = model._dX(t=0, X=np.ones(18))[:9]

        # Compile and run the unmodified Fortran yasso routine; the driver that
        # sets up this same experiment is in testing_src/test_yasso_call.f90.
        subprocess.run([JSBACH_FORTRAN_RUNNER], check=True,
                       capture_output=True, text=True)

        # Load Fortran output
        fortran_output = pd.read_csv(JSBACH_FORTRAN_OUTPUT)

        # Assert outputs are almost equal
        expected = output * (1/JSBACH_DAYS_PER_YEAR) + np.ones(9)
        actual = fortran_output['Value'].values[:9]
        for i in range(len(expected)):
            self.assertAlmostEqual(actual[i], expected[i], places=12)

def test_a_site_on_a_gap_in_the_jsbach_forcing_takes_the_nearest_cell_with_data(tmp_path, monkeypatch):
    """Found on oort: Reunion's nearest JSBACH cell is ocean, and the age-distribution figure, which
    sampled the forcing without the pipeline's gap filling, gave it a NaN JSBACH curve and stopped.
    Pipeline and figure now sample through one function. Here a two-cell-wide sea: a site whose own
    cell is sea takes the nearest land cell, a land site its own cell."""
    from soil_diskin import data_wrangling
    from notebooks.experimental import fig_age_distributions_fnew_quintiles as quintiles
    lat, lon = np.array([-22., -21., -20.]), np.array([54., 55., 56., 57.])
    time = pd.date_range('2000-01-01', periods=24, freq='MS')
    cell = np.arange(lat.size * lon.size, dtype=float).reshape(lat.size, lon.size)
    for name, unit in (('tas', 1.), ('pr', 1e-5), ('npp', 1e-8)):
        values = np.broadcast_to(280 + cell, (time.size, *cell.shape)).copy() * unit
        values[:, :, 1:3] = np.nan  # the sea: longitudes 55 and 56
        xr.DataArray(values, dims=('time', 'latitude', 'longitude'), name=name,
                     coords={'time': time, 'latitude': lat, 'longitude': lon}).to_netcdf(tmp_path / f'{name}.nc')
    monkeypatch.setattr(data_wrangling, 'JSBACH_FORCING', str(tmp_path / '{}.nc'))
    forcing = data_wrangling.jsbach_forcing()
    _, T, P = data_wrangling.jsbach_site_forcing(forcing, -21.14, 55.77)  # nearest cell (-21, 56) is sea
    np.testing.assert_allclose(T, 280 + cell[1, 3] - T_MELT)  # from (-21, 57), the nearest land
    _, T, _ = data_wrangling.jsbach_site_forcing(forcing, -20.1, 54.2)  # the control, on land
    np.testing.assert_allclose(T, 280 + cell[2, 0] - T_MELT)
    site = pd.Series({'Latitude': -21.14, 'Longitude': 55.77})
    operator, inputs = quintiles.jsbach_operator(site, *quintiles.load_jsbach_drivers())
    assert np.isfinite(operator).all() and np.isfinite(inputs).all()


class TestJSBACHFnewAccuracy(unittest.TestCase):
    """Check the analytical F_new for JSBACH against a tracer simulation.

    JSBACH's state equation is linear, dX/dt = I(t) u + (A K(t)) X, so its
    steady-state age CDF follows the same analytical form used for CLM4.5:

        F_new(a) = 1 - 1^T expm(M a) eta,   M = A K_bar,  eta = X_ss / sum(X_ss)

    evaluated by soil_diskin.age_dist_utils.calc_age_dist_cdf, which derives
    X_ss = -M^-1 I_bar internally.

    Ground truth is a labeled/unlabeled tracer pair in the style of
    notebooks/experimental/clm_tracer_test.ipynb. Two versions are compared, which
    separate the two error sources:

      * against a tracer on the same annual-mean operator -> tests the
        analytical solution itself (agreement ~1e-11);
      * against a tracer driven by the model's own _dX, i.e. the real
        monthly-varying forcing -> additionally absorbs the cost of replacing
        that forcing with its annual mean. _dX switches its forcing at each
        calendar month (soil_diskin.compartmental_models.month_index), so the
        seasons are real; see test_analytical_matches_monthly_forced_tracer for
        what the annual mean costs.

    The scheduled predictions (notebooks/04_JSBACH_model_predictions.py) use the
    annual-mean operator. What that costs them across the Balesdent records is
    measured separately (note 0007 part 5); this class checks one site.

    The monthly-forced tracers are solved at rtol = atol = 1e-8. At LSODA's
    default tolerance (rtol 1e-3) the labeled and the unlabeled runs, solved
    apart, each carried an error that did not cancel: their sum fell 0.9% to
    2.1% below steady state, and F_new moved by up to 1.7e-2 (item 84, oort
    jobs j_myxctl and j_ahbpzm). The spin-up keeps the default (2 s on oort;
    17 s at 1e-8). Those failures were under the old 144-a-year month index.
    With the calendar month the default-tolerance solve passes the physics
    bounds below too (item 84 review, job j_ggwuap), so they cannot vouch for
    the integration: test_tracer_solves_match_a_tighter_reference does, against
    the same solves at 1e-11 from the same spun-up state.

    Ages are capped at 200 yr because JSBACH's slowest mode has an e-folding
    time of only ~167 yr, so F_new saturates at 1.0 well before then; beyond
    ~1000 yr the comparison would be trivially satisfied. 92 of the 101
    Balesdent records have labeling durations within this informative range.
    """

    # Same grid cell as the CLM4.5 F_new test (Balesdent site 19, Amazon).
    LAT, LON = -7.516667, -63.033333
    AGES = np.array([5., 10., 25., 50., 100., 200.])
    SPINUP_TAU_MULTIPLE = 15

    @classmethod
    def setUpClass(cls):
        require_inputs(*JSBACH_FORCING_FILES)
        # The forcing as notebooks/04_JSBACH_model_predictions.py samples it.
        I, T, P = jsbach_site_forcing(jsbach_forcing(), cls.LAT, cls.LON)

        config = namedtuple('Config', ['a_i'])(np.array([0.72, 5.9, 0.28, 0.031]))
        EnvParams = namedtuple('EnvParams', ['I', 'T', 'P', 'd'])
        cls.model = JSBACH(config, EnvParams(I, T, P, 4))
        # Zeroed input drives the unlabeled pool, which only decays.
        cls.model_no_input = JSBACH(config, EnvParams(np.zeros_like(I), T, P, 4))

        cls.M = cls.model.A @ cls.model.K.mean(axis=0)
        cls.I_bar = np.asarray(cls.model.I).mean() * cls.model.u
        cls.X_ss = np.linalg.solve(-cls.M, cls.I_bar)
        n = cls.M.shape[0]

        real_eigs = np.linalg.eigvals(cls.M).real
        cls.tau_slow = -1.0 / real_eigs[real_eigs < 0].max()
        # A whole number of years, so the spun-up state is the yearly orbit at
        # January, the month the tracers below start in.
        t_spin = np.ceil(cls.SPINUP_TAU_MULTIPLE * cls.tau_slow)

        cls.fnew_analytical = np.asarray(
            calc_age_dist_cdf(cls.M, cls.I_bar, cls.AGES)
        ).reshape(-1)

        # (a) tracer on the annual-mean operator
        lab = solve_ivp(lambda t, X: cls.I_bar + cls.M @ X, (0, cls.AGES[-1]),
                        np.zeros(n), method='LSODA', rtol=1e-10, atol=1e-12,
                        t_eval=cls.AGES)
        unl = solve_ivp(lambda t, X: cls.M @ X, (0, cls.AGES[-1]), cls.X_ss,
                        method='LSODA', rtol=1e-10, atol=1e-12, t_eval=cls.AGES)
        cls.fnew_mean_op = lab.y.sum(axis=0) / (lab.y.sum(axis=0) + unl.y.sum(axis=0))

        # (b) tracer on the model's own monthly-varying forcing. t_eval keeps
        # only the requested times; without it solve_ivp retains every internal
        # step, and _dX changes its forcing 12 times a year.
        spin = solve_ivp(cls.model._dX, (0, t_spin), np.zeros(n),
                         method='LSODA', t_eval=[t_spin])
        cls.X_spun = spin.y[:, -1]
        lab_m = solve_ivp(cls.model._dX, (0, cls.AGES[-1]), np.zeros(n),
                          method='LSODA', rtol=1e-8, atol=1e-8, t_eval=cls.AGES)
        unl_m = solve_ivp(cls.model_no_input._dX, (0, cls.AGES[-1]), cls.X_spun,
                          method='LSODA', rtol=1e-8, atol=1e-8, t_eval=cls.AGES)
        cls.labeled_C = lab_m.y.sum(axis=0)
        cls.unlabeled_C = unl_m.y.sum(axis=0)
        cls.fnew_monthly = cls.labeled_C / (cls.labeled_C + cls.unlabeled_C)
        # (c) the same two solves, tighter, from the same start: the numerical control.
        lab_r = solve_ivp(cls.model._dX, (0, cls.AGES[-1]), np.zeros(n),
                          method='LSODA', rtol=1e-11, atol=1e-11, t_eval=cls.AGES).y.sum(axis=0)
        unl_r = solve_ivp(cls.model_no_input._dX, (0, cls.AGES[-1]), cls.X_spun,
                          method='LSODA', rtol=1e-11, atol=1e-11, t_eval=cls.AGES).y.sum(axis=0)
        cls.total_reference = lab_r + unl_r
        cls.fnew_reference = lab_r / cls.total_reference
        # (d) the same two runs with no solver: each month's map composed exactly, from the same start.
        orbit = YearlyOrbit(*monthly_operators(cls.model._dX, cls.model_no_input._dX, n))
        orbit0 = YearlyOrbit(np.zeros_like(orbit.b), orbit.M)
        lab_x = np.array([orbit.propagate(np.zeros(n), a).sum() for a in cls.AGES])
        unl_x = np.array([orbit0.propagate(cls.X_spun, a).sum() for a in cls.AGES])
        cls.total_exact = lab_x + unl_x
        cls.fnew_exact = lab_x / cls.total_exact

    def test_fnew_is_informative_over_the_tested_ages(self):
        """Guard against a vacuous comparison: F_new must not be pinned at 0 or 1."""
        self.assertLess(self.fnew_analytical[0], 0.5)
        self.assertGreater(self.fnew_analytical[-1], 0.5)
        self.assertLess(self.fnew_analytical[-1], 1.0)

    def test_analytical_matches_mean_operator_tracer(self):
        """Analytical CDF reproduces a tracer run on the same operator."""
        np.testing.assert_allclose(self.fnew_analytical, self.fnew_mean_op,
                                   rtol=1e-6)

    def test_analytical_matches_monthly_forced_tracer(self):
        """Analytical CDF survives the model's real monthly-varying forcing.

        Measured on oort with the calendar month, as this test runs (item 84,
        note 0007 part 5, job j_fvz0jn): at most 8.5e-4 over the tested ages.
        The exact yearly orbit (notebooks/experimental/monthly_orbit.py, no
        solver, job j_kuw7e8) puts the real cost of the annual-mean
        approximation here at 1.6e-4 to 7.9e-4, the largest at 5 yr; the old
        144-a-year month index hid it (2e-5 under it). 2e-3 leaves over 2x
        headroom. Across the 101 Balesdent records the cost at each labeling
        duration has median 1.0e-3 and at most 9.2e-3 (job j_h2bkbp). (This
        test once allowed 2.5e-2, crediting a gap of 1.5e-2 at 200 yr to the
        annual-mean approximation; that gap was the default-tolerance solve,
        under the old month index. With the calendar month a default solve
        stays inside 2e-3 (j_ggwuap); test_tracer_solves_match_a_tighter_reference
        checks the solve.)
        """
        np.testing.assert_allclose(self.fnew_analytical, self.fnew_monthly,
                                   atol=2e-3)

    def test_spinup_total_carbon_matches_analytical_steady_state(self):
        """Monthly-forced spin-up lands on sum(X_ss), the F_new denominator.

        The monthly-forced system settles onto a yearly orbit rather than a
        fixed point, and the spun-up state is one phase of that orbit, on 1
        January: its total lands 0.09% from sum(X_ss) (item 84, note 0007
        part 5, j_fvz0jn).
        """
        np.testing.assert_allclose(self.X_spun.sum(), self.X_ss.sum(), rtol=2e-2)

    def test_total_carbon_is_conserved_during_labeling(self):
        """labeled + unlabeled stays near steady state, so F_new's denominator holds.

        The system is linear, so the sum is the full model run from the spun-up
        state, and it differs from sum(X_ss) by the orbit's phase, the spin-up's
        own error and the solver's: measured within 0.13% over the tested ages
        (item 84, note 0007 part 5, j_fvz0jn). 5e-3 leaves over 3x
        headroom. At LSODA's default tolerance and under the old month index the
        two runs fell up to 2.1% below and failed the 2e-2 this test once
        allowed; with the calendar month they pass it (j_ggwuap), so the
        numerical control below is what checks the solve.
        """
        total = self.labeled_C + self.unlabeled_C
        np.testing.assert_allclose(total, self.X_ss.sum(), rtol=5e-3)

    def test_tracer_solves_match_a_tighter_reference(self):
        """Numerical control: the 1e-8 tracer solves against the same solves at 1e-11, from the same start.

        The physics bounds above leave room for the solver's error, so on the
        calendar month a default-tolerance solve passes them too. This checks
        the integration itself. Measured (item 84 review, oort job j_jc9whx):
        at 1e-8, F_new within 3.7e-8 of the reference and the total within
        6.7e-8; at the default tolerance, 1.4e-3 and 2.2e-3. The reference
        itself is within 2.1e-9 of a 1e-10 solve and 3.2e-10 of a 1e-12 one.
        1e-6 leaves 15x headroom and fails the default solve by over 1000x.
        """
        np.testing.assert_allclose(self.fnew_monthly, self.fnew_reference, rtol=0, atol=1e-6)
        np.testing.assert_allclose(self.labeled_C + self.unlabeled_C, self.total_reference, rtol=1e-6)

    def test_tracer_solves_match_the_exact_monthly_solve(self):
        """Numerical control with no solver: the 1e-8 solves and the 1e-11 reference against the exact monthly maps.

        An adaptive solve can step over a whole month without evaluating it
        (JSBACH.pA did, item 84 review 2), and a tighter solve of the same
        system can step over the same month, so the control above cannot see
        it. Here each month's map is composed exactly
        (notebooks/experimental/monthly_orbit.py), from the same spun-up start.
        Measured (item 84, oort job j_qkgipy,
        docs/decisions/0007-month-skips.py): the 1e-8 solves evaluate every
        one of the 2,400 months and their F_new is within 3.8e-8 of the exact
        one, the reference's within 3.6e-10. At the default tolerance the
        unlabeled run never evaluates 474 of the 2,400 months and F_new is
        1.4e-3 off, which this fails.
        """
        for fnew in (self.fnew_monthly, self.fnew_reference):
            np.testing.assert_allclose(fnew, self.fnew_exact, rtol=0, atol=1e-6)
        np.testing.assert_allclose(self.labeled_C + self.unlabeled_C, self.total_exact, rtol=1e-6)
