from glob import glob
from os import path
import os
import unittest

import numpy as np
import pandas as pd
import xarray as xr

from scipy.io import loadmat
from scipy.integrate import solve_ivp
from soil_diskin.age_dist_utils import calc_age_dist_cdf
from soil_diskin.compartmental_models import CLM5
from soil_diskin.compartmental_models import ConfigParams, GlobalData
from soil_diskin.constants import DAYS_PER_YEAR, SECS_PER_DAY
from itertools import product
from joblib import Parallel, delayed

from notebooks.experimental.monthly_orbit import YearlyOrbit, monthly_operators
from tqdm import tqdm

from tests.conftest import require_inputs

# Helper function to run the model for a single grid cell
# Defined at module level to be picklable for joblib.Parallel
def run_model_for_cell(lat, lon, config, global_data, empty_gridcell):
    """Run CLM5 model for a single grid cell."""
    ldd = global_data.make_ldd(lat, lon)
    if np.isnan(ldd.w[0,0]):
        res = empty_gridcell.copy()
        res['y'] = lat
        res['x'] = lon
        return res.expand_dims('y').expand_dims('x').stack(cell=('y', 'x'))
    CLM_model = CLM5(config, ldd)
    CLM_model.I = CLM_model.I / DAYS_PER_YEAR / SECS_PER_DAY  # Convert inputs to per second
    res = CLM_model.run(timesteps=range(11), dt= SECS_PER_DAY * 30, tres='M').expand_dims('y').expand_dims('x').stack(cell=('y', 'x'))
    return res


# The soil profile CLM's matrices use. This tracked copy has the same bytes as the downloaded
# data/CLM5_global_simulation/soildepth.mat (rule download_CLM45_conf), so no test here needs that download.
SOILDEPTH = 'tests/test_data/CLM45/tridiag_positive_examples/soildepth.mat'
GLOBAL_INPUT = 'data/CLM5_global_simulation/global_demo_in.nc'


# Helper functions to create CLM5 config and global data
# TODO: the configuration and parameterization of this class is 
# quite obtuse as evidenced by my copying this function from 
# from the script that runs CLM5. Simplify and better document
# the configuration and parameterization of this class.
def make_CLM_config():
    """CLM5 config in seconds, from tracked files only."""
    mat = loadmat(SOILDEPTH)
    zisoi = mat['zisoi'].squeeze()
    zsoi = mat['zsoi'].squeeze()
    dz = mat['dz'].squeeze()
    dz_node = mat['dz_node'].squeeze()

    # define model parameters
    CLM_params = xr.open_dataset('data/CLM5_global_simulation/clm5_params.c171117.nc')
    taus = np.array([CLM_params['tau_cwd'],
                    CLM_params['tau_l1'],
                    CLM_params['tau_l2_l3'],
                    CLM_params['tau_l2_l3'],
                    CLM_params['tau_s1'],
                    CLM_params['tau_s2'],
                    CLM_params['tau_s3']]).squeeze()
    
    taus = taus * DAYS_PER_YEAR * SECS_PER_DAY # Rates are given per year, we convert to per second
    Gamma_soil = 1e-4 / (SECS_PER_DAY * DAYS_PER_YEAR) #TODO: test this
    F_soil = 0

    # create global configuration parameters
    return ConfigParams(decomp_depth_efolding=0.5, taus=taus, Gamma_soil=Gamma_soil, F_soil=F_soil,
                        zsoi=zsoi, zisoi=zisoi, dz=dz, dz_node=dz_node, nlevels=10, npools=7)


def make_global_data():
    """The gridded inputs, initial values and environmental variables (a download)."""
    require_inputs(GLOBAL_INPUT)
    global_da = xr.open_dataset(GLOBAL_INPUT)
    global_da = global_da.rename({'LON':'x','LAT':'y'})
    # def fix_lon(ds):
    #     ds['x'] = xr.where(ds['x']>=180,ds['x']-360,ds['x'])
    #     return ds.sortby('x')

    # global_da = fix_lon(global_da)
    global_da = global_da.rio.write_crs("EPSG:4326", inplace=True)
    return GlobalData(global_da)


class TestCLM5Matrices(unittest.TestCase):
    """CLM5's matrices against the MATLAB examples; tracked inputs only."""

    def setUp(self):
        self.config = make_CLM_config()

    def test_tri_diag_matrix(self):
        """Test CLM4.5 tri-diagonal matrix construction against gold standard examples and failing examples."""
        
        SOILDEPTH_FILE = path.join('tests/test_data/CLM45/tridiag_positive_examples/soildepth.mat')
        GOLD_EXAMPLE_FILES = glob(path.join('tests/test_data/CLM45/tridiag_positive_examples/', 'test_example*.mat'))
        FAILING_EXAMPLE_FILES = glob(path.join('tests/test_data/CLM45/tridiag_negative_examples/', 'test_example*.mat'))
        
        # test that we have some example files
        self.assertGreater(len(GOLD_EXAMPLE_FILES), 0)

        def test_file(fname):
            """Test a single file."""
            # load example data
            example_data = loadmat(fname)

            # get example parameters and create the V matrix
            Gamma_soil, F_soil, npools, nlevels = example_data['example'].squeeze()
            result = CLM5.make_V_matrix(Gamma_soil, F_soil, int(npools), int(nlevels),
                    self.config.dz, self.config.dz_node, self.config.zsoi, self.config.zisoi)

            # get the expected result from the matlab code
            expected = example_data['result'].squeeze()
            
            return result, expected
        
        # run test for gold standard examples
        for fname in GOLD_EXAMPLE_FILES:
            result, expected = test_file(fname)
            np.testing.assert_allclose(result, expected)

        # run test for failing examples
        for fname in FAILING_EXAMPLE_FILES:
            result, expected = test_file(fname)
            np.testing.assert_raises(AssertionError, np.testing.assert_allclose, result, expected)
    

    def test_A_matrix(self):
        """Test CLM4.5 A matrix construction against gold standard examples."""
        
        GOLD_EXAMPLE_FILES = glob(path.join('tests/test_data/CLM45/A_matrix_positive_examples/', 'test_*.mat'))
        
        # test that we have some example files
        self.assertGreater(len(GOLD_EXAMPLE_FILES), 0)

        for fname in GOLD_EXAMPLE_FILES:
            # load example data
            example_data = loadmat(fname)

            # get example parameters and create the A matrix
            sand_content = example_data['sand_content_vec'].squeeze()
            result = CLM5.make_A_matrix(sand_content, self.config.nlevels)

            # get the expected result from the matlab code
            expected = example_data['result'].squeeze()
            
            np.testing.assert_allclose(result, expected)

    def test_K_matrix(self):
        """Test CLM4.5 K matrix construction against gold standard examples."""
        
        SOILDEPTH_FILE = path.join('tests/test_data/CLM45/K_matrix_positive_examples/soildepth.mat')
        GOLD_EXAMPLE_FILES = glob(path.join('tests/test_data/CLM45/K_matrix_positive_examples/', 'test_*.mat'))
        
        # test that we have some example files
        self.assertGreater(len(GOLD_EXAMPLE_FILES), 0)

        for fname in GOLD_EXAMPLE_FILES:
            # load example data
            example_data = loadmat(fname)

            # get example parameters and create the K matrix
            inputs = example_data['example'].squeeze()
            decomp_depth_efolding = example_data['decomp_depth_efolding'].squeeze()
            
            w_scalar = inputs[0,:]
            t_scalar = inputs[1,:]
            o_scalar = inputs[2,:]
            n_scalar = inputs[3,:]

            # taus = self.config.taus * DAYS_PER_YEAR * SECS_PER_DAY #TODO: I'm not sure why I need to multiply by these constants here. But this works and if I don't do this the test fails.
            result = CLM5.make_K_matrix(self.config.taus, self.config.zsoi, w_scalar, t_scalar, o_scalar,
                                   n_scalar, decomp_depth_efolding, self.config.nlevels)

            # get the expected result from the matlab code
            expected = example_data['result'].squeeze()
            
            np.testing.assert_allclose(result, expected)
            

class TestCLM5(unittest.TestCase):
    """CLM5 on the global gridded inputs."""

    def setUp(self):
        """Set up config and environment data for testing."""
        self.config, self.global_data = make_CLM_config(), make_global_data()
        lat, lng = -26.58333333, 151.83333333333334
        self.env_params = self.global_data.make_ldd(lat, lng)

    def test_initialization(self):
        """Test that CLM4.5 can be instantiated."""
        model = CLM5(self.config, self.env_params)
        self.assertIsInstance(model, CLM5)
        self.assertIsNotNone(model.A)
        self.assertIsNotNone(model.V)
        self.assertIsNotNone(model.K_ts)

    def test_global_run(self):
        """Test a global run of CLM4.5 against gold standard netCDF output."""
     

        GOLD_EXAMPLE_FILES = glob(path.join('tests/test_data/CLM45/global_run_positive_examples/', '*nc'))

        self.assertGreater(len(GOLD_EXAMPLE_FILES), 0)

        # load the expected results
        expected = xr.open_dataarray(GOLD_EXAMPLE_FILES[0], decode_times=False)
        df = expected.sum(dim='time').to_dataframe()
        df = df[df>0].dropna()
        latlons = df.index.tolist()



        empty_gridcell = xr.concat([xr.full_like(self.global_data.make_ldd(-90, 0).X0, fill_value=np.nan)]*12, dim = 'TIME')

        # Run the model in parallel over all grid cells with a progress bar
        # Using module-level function for picklability
        results = Parallel(n_jobs=-1, verbose=10)(
            delayed(run_model_for_cell)(lat, lon, self.config, self.global_data, empty_gridcell) 
            for lat, lon in tqdm(latlons)
        )

        # Merge the results into a single xarray dataset
        global_result_da = xr.concat(results, dim='cell').unstack().transpose('TIME','y', 'x','pools','LEVDCMP1_10')
        
        # Calculate the depth integrated C content
        global_tot_C = (global_result_da * self.config.dz[:self.config.nlevels]).sum(dim=['pools','LEVDCMP1_10'])
        global_tot_C = global_tot_C.where(global_tot_C > 0)

        for i, (lat, lon) in enumerate(latlons):
            try:
                np.testing.assert_allclose(global_tot_C.sel(y=lat, x=lon).fillna(0), expected.sel(latitude = lat, longitude = lon).fillna(0), rtol=1e-2, atol=1e-1)
            except AssertionError as e:
                print(f"Assertion failed for cell {i} lat: {lat}, lon: {lon}")
                raise e

def make_CLM_config_years():
    """CLM4.5 config in YEAR units, as used by the F_new prediction pipeline.

    Distinct from make_CLM_config() above, which converts taus and Gamma_soil to
    seconds. Mirrors notebooks/04_CLM45_model_predictions.py so the analytical
    F_new is tested against the same parameterization the predictions use.
    """
    require_inputs(GLOBAL_INPUT)
    mat = loadmat(SOILDEPTH)
    zisoi, zsoi = mat['zisoi'].squeeze(), mat['zsoi'].squeeze()
    dz, dz_node = mat['dz'].squeeze(), mat['dz_node'].squeeze()

    global_da = xr.open_dataset(GLOBAL_INPUT)
    global_da = global_da.rename({'LON': 'x', 'LAT': 'y'})
    global_da['x'] = xr.where(global_da['x'] >= 180, global_da['x'] - 360, global_da['x'])
    global_da = global_da.sortby('x')

    CLM_params = xr.open_dataset('data/CLM5_global_simulation/clm5_params.c171117.nc')
    taus = np.array([CLM_params['tau_cwd'],
                     CLM_params['tau_l1'],
                     CLM_params['tau_l2_l3'],
                     CLM_params['tau_l2_l3'],
                     CLM_params['tau_s1'],
                     CLM_params['tau_s2'],
                     CLM_params['tau_s3']]).squeeze()

    config = ConfigParams(decomp_depth_efolding=0.5, taus=taus, Gamma_soil=1e-4,
                          F_soil=0, zsoi=zsoi, zisoi=zisoi, dz=dz, dz_node=dz_node,
                          nlevels=10, npools=7)
    return config, GlobalData(global_da)


class TestCLM45FnewAccuracy(unittest.TestCase):
    """Check the analytical F_new against a direct labeled/unlabeled tracer run.

    The analytical F_new (soil_diskin.age_dist_utils.calc_age_dist_cdf, used by
    notebooks/experimental/04_CLM45_model_predictions_sasu.py) claims that

        F_new(a) = 1 - 1^T expm(M a) eta,   eta = X_ss / sum(X_ss)

    is the fraction of soil carbon younger than age `a`. The ground truth here
    is the definition of that quantity, simulated directly in the style of
    notebooks/clm_tracer_test.ipynb: carry a labeled and an unlabeled
    pool and take F_new = labeled / (labeled + unlabeled).

    Both are evaluated on the annual-mean operator M = A K_bar - V, so this
    isolates the accuracy of the analytical solution. The separate question of
    whether the annual mean stands in for the model's monthly-varying forcing is
    covered by TestCLM45FnewAccuracyMonthlyForcing below and by
    notebooks/experimental/compare_sasu_fnew_methods.py: with the calendar
    month, F_new at each record's labeling duration moves by a median 1.6e-3
    and at most 2.1e-2 across the 101 Balesdent records (item 84, note 0007
    part 5, job j_1mf3nv).
    """

    # Balesdent (2018) site 19: Amazon, and one of the longest labeling
    # durations in the data set (4000 yr), which exercises the slow passive SOM
    # pool rather than only the fast litter turnover. make_ldd() snaps to the
    # nearest grid cell, so these rounded coordinates select the same cell.
    LAT, LON = -7.516667, -63.033333
    DURATION_LABELING = 4000.0

    # Integrate the spin-up for this many multiples of the slowest e-folding
    # time. 15 leaves a relative residual of about exp(-15) ~ 3e-7.
    SPINUP_TAU_MULTIPLE = 15

    @classmethod
    def setUpClass(cls):
        config, global_data = make_CLM_config_years()
        model = CLM5(config, global_data.make_ldd(cls.LAT, cls.LON))

        with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
            cls.M = model.A @ model.K_ts.mean(axis=0) - model.V
        cls.I_bar = np.asarray(model.I).mean(axis=0)
        cls.n = cls.M.shape[0]

        # Slowest mode of the system sets how long spin-up has to run.
        real_eigs = np.linalg.eigvals(cls.M).real
        cls.tau_slow = -1.0 / real_eigs[real_eigs < 0].max()

        # Spin up numerically from bare soil, rather than seeding with the
        # analytical steady state, so the ground truth stays independent of the
        # solution under test.
        t_spin = cls.SPINUP_TAU_MULTIPLE * cls.tau_slow
        # t_eval keeps only the final state; without it solve_ivp retains every
        # internal step, which matters a lot for the monthly-forced variant of
        # this test (see TestCLM45FnewAccuracyMonthlyForcing).
        spin = solve_ivp(lambda t, X: cls.I_bar + cls.M @ X, (0, t_spin),
                         np.zeros(cls.n), method='LSODA', rtol=1e-10, atol=1e-8,
                         t_eval=[t_spin])
        cls.X_spun = spin.y[:, -1]

        # Labeling experiment: at t=0 all incoming carbon becomes labeled while
        # the standing stock decays unlabeled.
        cls.ages = np.array([10.0, 100.0, 1000.0, cls.DURATION_LABELING])
        labeled = solve_ivp(lambda t, X: cls.I_bar + cls.M @ X,
                            (0, cls.ages[-1]), np.zeros(cls.n), method='LSODA',
                            rtol=1e-10, atol=1e-8, t_eval=cls.ages)
        unlabeled = solve_ivp(lambda t, X: cls.M @ X,
                              (0, cls.ages[-1]), cls.X_spun, method='LSODA',
                              rtol=1e-10, atol=1e-8, t_eval=cls.ages)
        cls.labeled_C = labeled.y.sum(axis=0)
        cls.unlabeled_C = unlabeled.y.sum(axis=0)
        cls.fnew_simulated = cls.labeled_C / (cls.labeled_C + cls.unlabeled_C)

        cls.fnew_analytical = np.asarray(
            calc_age_dist_cdf(cls.M, cls.I_bar, cls.ages)
        ).reshape(-1)

    def test_spinup_reaches_the_analytical_steady_state(self):
        """Numerical spin-up must land on the semi-analytical steady state.

        Validates X_ss = -(A K_bar - V)^-1 I_bar, which sets the F_new
        denominator, without assuming it.
        """
        X_ss = np.linalg.solve(-self.M, self.I_bar)
        np.testing.assert_allclose(self.X_spun, X_ss, rtol=1e-4)

    def test_total_carbon_is_conserved_during_labeling(self):
        """Started at steady state, labeled + unlabeled must stay constant.

        If this drifts, the simulated F_new denominator is moving and the
        comparison below would be meaningless.
        """
        total = self.labeled_C + self.unlabeled_C
        np.testing.assert_allclose(total, total[0], rtol=1e-6)

    def test_analytical_fnew_matches_tracer_simulation(self):
        """The analytical age CDF must reproduce labeled / total carbon."""
        np.testing.assert_allclose(self.fnew_analytical, self.fnew_simulated,
                                   rtol=1e-5)

    def test_analytical_fnew_at_the_labeling_duration(self):
        """Spot-check at the site's actual labeling duration (4000 yr)."""
        idx = int(np.argmin(np.abs(self.ages - self.DURATION_LABELING)))
        simulated = self.fnew_simulated[idx]
        analytical = self.fnew_analytical[idx]

        # A meaningful check needs F_new to be informative, not pinned at 0 or 1.
        self.assertGreater(simulated, 0.5)
        self.assertLess(simulated, 1.0)
        self.assertAlmostEqual(analytical, simulated, places=6)


@unittest.skipUnless(
    os.environ.get('RUN_SLOW_TESTS') == '1',
    "slow (~10 min): spins up 350+ kyr through the model's monthly forcing. "
    "Set RUN_SLOW_TESTS=1 to run."
)
class TestCLM45FnewAccuracyMonthlyForcing(unittest.TestCase):
    """Same check as TestCLM45FnewAccuracy, but driven by the model's own _dX.

    TestCLM45FnewAccuracy integrates the annual-mean operator M = A K_bar - V,
    which isolates the accuracy of the analytical solution. This version instead
    integrates CLM5._dX directly, so the ground truth carries the model's
    monthly-varying environmental scalars. It therefore tests something
    stronger and different: that the annual-mean analytical F_new is still right
    when the underlying system is actually driven by time-varying forcing.

    Cost: _dX switches its forcing 12 times a year, at each calendar month
    (soil_diskin.compartmental_models.month_index), so the stiff solver takes
    millions of steps to cover a 350 kyr spin-up: about 6 minutes on oort, which
    is why this is opt-in via RUN_SLOW_TESTS=1. The numerical control adds about
    a minute. Until item 84 the month index
    ran through the twelve months inside every month, 144 switches a year; that
    hid the seasons and took about 20 minutes.

    The tolerance here is set by physics: replacing the monthly forcing with its
    annual mean shifts F_new by 1.3e-4 at this site when the spin-up and the
    tracers are both solved at 1e-8, and by 1.3e-4 too on the exact orbit
    (notebooks/experimental/monthly_orbit.py, job j_kosupf), so rtol=1e-3 leaves
    headroom while still catching a genuinely wrong analytical solution. That
    holds only if the tracers are solved well inside it. The labeled and
    unlabeled runs are solved apart, so their errors add: at LSODA's defaults
    (rtol 1e-3, atol 1e-6) and under the old month index F_new missed the
    analytical one by up to 1.6e-3. (With the calendar month the default solve
    passes these physics bounds, so test_tracer_solves_match_a_tighter_reference
    checks the solve against a tighter one from the same start.) At
    rtol = atol = 1e-8, with the spin-up at its defaults as here, F_new misses by
    at most 6.4e-4 and the total drifts at most 3.7e-4 (measured on oort, note
    0007 part 5, job j_fvz0jn, scipy 1.15.3).

    This site's cost is among the smallest. Across the 101 Balesdent records the
    annual-mean approximation moves F_new at the labeling duration by a median
    1.6e-3 and at most 2.1e-2 for CLM4.5, and by a median 1.0e-3 and at most
    9.2e-3 for JSBACH (exact orbit, job j_h2bkbp). The scheduled predictions
    (notebooks/04_CLM45_model_predictions.py) use the annual-mean operator; what
    this costs them is measured separately.
    """

    LAT, LON = TestCLM45FnewAccuracy.LAT, TestCLM45FnewAccuracy.LON
    DURATION_LABELING = TestCLM45FnewAccuracy.DURATION_LABELING
    SPINUP_TAU_MULTIPLE = 15

    @classmethod
    def setUpClass(cls):
        config, global_data = make_CLM_config_years()
        ldd = global_data.make_ldd(cls.LAT, cls.LON)

        # Model carrying the real carbon input, used for spin-up and for the
        # labeled pool.
        cls.model = CLM5(config, ldd)

        # A copy with the input zeroed drives the unlabeled pool, which only
        # decays. Assigning .I goes through the CLM5 property setter, so the
        # ndarray cache _dX reads stays in sync.
        cls.model_no_input = CLM5(config, ldd)
        cls.model_no_input.I = np.zeros_like(np.asarray(cls.model_no_input.I))

        with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
            cls.M = cls.model.A @ cls.model.K_ts.mean(axis=0) - cls.model.V
        cls.I_bar = np.asarray(cls.model.I).mean(axis=0)

        real_eigs = np.linalg.eigvals(cls.M).real
        cls.tau_slow = -1.0 / real_eigs[real_eigs < 0].max()

        n = cls.model.X_size
        # A whole number of years, so the spun-up state is the yearly orbit at
        # January, the month the tracers below start in.
        t_spin = np.ceil(cls.SPINUP_TAU_MULTIPLE * cls.tau_slow)
        # t_eval is essential here, not cosmetic: _dX changes its forcing 12
        # times a year, so over 350 kyr the stiff solver takes millions of
        # internal steps, and without t_eval solve_ivp keeps the state at every
        # one (~70 floats each). Only the last year is kept, 96 times: the
        # spin-up checks compare its end with its start, and its mean with X_ss.
        cls.last_year = solve_ivp(cls.model._dX, (0, t_spin), np.zeros(n),
                                  method='LSODA',
                                  t_eval=t_spin - 1 + np.arange(97) / 96).y
        cls.X_spun = cls.last_year[:, -1]

        cls.ages = np.array([10.0, 100.0, 1000.0, cls.DURATION_LABELING])
        # Tight tracer solves: see the class docstring.
        labeled = solve_ivp(cls.model._dX, (0, cls.ages[-1]), np.zeros(n),
                            method='LSODA', rtol=1e-8, atol=1e-8, t_eval=cls.ages)
        unlabeled = solve_ivp(cls.model_no_input._dX, (0, cls.ages[-1]),
                              cls.X_spun, method='LSODA', rtol=1e-8, atol=1e-8,
                              t_eval=cls.ages)

        cls.labeled_C = labeled.y.sum(axis=0)
        cls.unlabeled_C = unlabeled.y.sum(axis=0)
        cls.fnew_simulated = cls.labeled_C / (cls.labeled_C + cls.unlabeled_C)
        cls.fnew_analytical = np.asarray(
            calc_age_dist_cdf(cls.M, cls.I_bar, cls.ages)
        ).reshape(-1)
        # The same two solves, tighter, from the same start: the numerical
        # control (about 1 minute more on oort).
        lab_r = solve_ivp(cls.model._dX, (0, cls.ages[-1]), np.zeros(n),
                          method='LSODA', rtol=1e-10, atol=1e-10,
                          t_eval=cls.ages).y.sum(axis=0)
        unl_r = solve_ivp(cls.model_no_input._dX, (0, cls.ages[-1]), cls.X_spun,
                          method='LSODA', rtol=1e-10, atol=1e-10,
                          t_eval=cls.ages).y.sum(axis=0)
        cls.total_reference = lab_r + unl_r
        cls.fnew_reference = lab_r / cls.total_reference
        # The same two runs with no solver: each month's map composed exactly,
        # from the same start.
        orbit = YearlyOrbit(*monthly_operators(cls.model._dX, cls.model_no_input._dX, n))
        orbit0 = YearlyOrbit(np.zeros_like(orbit.b), orbit.M)
        lab_x = np.array([orbit.propagate(np.zeros(n), a).sum() for a in cls.ages])
        unl_x = np.array([orbit0.propagate(cls.X_spun, a).sum() for a in cls.ages])
        cls.total_exact = lab_x + unl_x
        cls.fnew_exact = lab_x / cls.total_exact

    def test_tracer_solves_match_a_tighter_reference(self):
        """Numerical control: the 1e-8 tracer solves against the same solves at 1e-10, from the same start.

        The physics bounds here leave room for the solver's error: on the
        calendar month a default-tolerance tracer misses the reference by only
        2.3e-4 in F_new, inside the 1e-3 bound. This checks the integration
        itself. Measured (item 84 review, oort job j_smfqtj): at 1e-8, F_new
        within 4.8e-8 of a 1e-11 solve and the total within 5.1e-8; at the
        default tolerance, 2.3e-4 and 4.9e-4. The 1e-10 reference is within
        7.9e-10 of a 1e-12 solve. 1e-6 leaves 20x headroom and fails the
        default solve by over 200x.
        """
        np.testing.assert_allclose(self.fnew_simulated, self.fnew_reference, rtol=0, atol=1e-6)
        np.testing.assert_allclose(self.labeled_C + self.unlabeled_C, self.total_reference, rtol=1e-6)

    def test_tracer_solves_match_the_exact_monthly_solve(self):
        """Numerical control with no solver: the 1e-8 solves and the 1e-10 reference against the exact monthly maps.

        An adaptive solve can step over a whole month without evaluating it
        (JSBACH.pA did, item 84 review 2), and a tighter solve of the same
        system can step over the same month, so the control above cannot see
        it. Here each month's map is composed exactly
        (notebooks/experimental/monthly_orbit.py), from the same spun-up start.
        Measured (item 84, oort job j_qkgipy,
        docs/decisions/0007-month-skips.py): the 1e-8 solves evaluate every
        one of the 48,000 months and their F_new is within 4.8e-8 of the exact
        one, the reference's within 8.0e-10. At the default tolerance the
        unlabeled run never evaluates 8,465 of the 48,000 months and F_new is
        2.3e-4 off, which this fails.
        """
        for fnew in (self.fnew_simulated, self.fnew_reference):
            np.testing.assert_allclose(fnew, self.fnew_exact, rtol=0, atol=1e-6)
        np.testing.assert_allclose(self.labeled_C + self.unlabeled_C, self.total_exact, rtol=1e-6)

    def test_spinup_total_carbon_matches_analytical_steady_state(self):
        """Total spun-up carbon must match sum(X_ss), which sets F_new's denominator.

        The monthly-forced system settles onto a yearly orbit rather than a
        fixed point, so individual pools swing about the annual-mean steady
        state (see the yearly-mean test below). The total, which is the
        quantity F_new is normalized by, is far steadier: the spun-up total lands
        3.3e-4 from sum(X_ss) (item 84, note 0007 part 5, j_fvz0jn), so 5e-3
        holds a wide margin.
        """
        X_ss = np.linalg.solve(-self.M, self.I_bar)
        np.testing.assert_allclose(self.X_spun.sum(), X_ss.sum(), rtol=5e-3)

    def test_spinup_has_reached_its_yearly_orbit(self):
        """Spun up: each pool ends the spin-up where it stood one year before.

        The monthly-forced system settles onto a yearly orbit, not a fixed
        point, so the spun-up state is one phase of that orbit and is compared
        with the same phase a year earlier. Measured on the correct month at the
        spin-up's default tolerance (item 84, note 0007 part 5, oort job
        j_hpcksh): every pool within 2.0e-3 of its value a year before, the
        largest in Litter1. With the spin-up at 1e-8 the same check gives
        1.7e-8, so the 2.0e-3 is the solver's. 1e-2 leaves 5x headroom.
        A slow pool still drifting barely moves in one year, so this check
        catches a state off its orbit; the yearly-mean check below catches a
        state off the steady state.
        """
        np.testing.assert_allclose(self.last_year[:, -1], self.last_year[:, 0],
                                   rtol=1e-2)

    def test_spinup_yearly_mean_sits_near_the_analytical_steady_state(self):
        """Each pool's mean over the last spun-up year is within 10% of X_ss.

        One phase of the orbit cannot be compared with X_ss: with real seasons
        the fastest pool, Litter1, swings 24% over a year (42% in its worst
        layer), so one phase measures the season, not the spin-up. Its mean
        over the year, sampled 96 times, is what X_ss stands for. The check is
        on each of the 70 single layer-pool cells. Measured (item 84,
        j_hpcksh): every cell's yearly mean within 2.1% of X_ss, the largest in
        a Litter1 layer, the rest within 0.6%; the exact orbit
        (notebooks/experimental/monthly_orbit.py) gives the same 2.1% (1.1% for
        Litter1 summed over its layers). The 10% is the bound this test had for
        the single phase under the old 144-a-year forcing, kept, and it is set
        for this site. It does not hold at every site (note 0007 part 5): across
        the 101 Balesdent records some single cell is more than 10% from X_ss at
        59 records, and those cells hold 0.0995% of the stock at the median
        record and at most 4.86%. Summed over layers, Litter1 is more than 10%
        off at 50 records (up to 110%; Litter2 and Litter3 at 10 and 12), and
        the pools over 10% hold 0% of the stock at the median record and at
        most 5.30%.
        """
        X_ss = np.linalg.solve(-self.M, self.I_bar)
        np.testing.assert_allclose(self.last_year[:, :-1].mean(axis=1), X_ss,
                                   rtol=1e-1)

    def test_total_carbon_is_conserved_during_labeling(self):
        """labeled + unlabeled stays put, so the F_new denominator is stable.

        The two are one linear system split in two, so their sum is one full run
        from the spun-up state. With tight tracer solves it moves at most 3.7e-4
        from its age-10 value (j_fvz0jn); at the solver's defaults and under the
        old month index it moved 1.7e-3, which 1e-3 catches.
        """
        total = self.labeled_C + self.unlabeled_C
        np.testing.assert_allclose(total, total[0], rtol=1e-3)

    def test_analytical_fnew_matches_monthly_forced_simulation(self):
        """Analytical F_new survives the model's real time-varying forcing."""
        np.testing.assert_allclose(self.fnew_analytical, self.fnew_simulated,
                                   rtol=1e-3)

    def test_analytical_fnew_at_the_labeling_duration(self):
        """Spot-check at the site's actual labeling duration (4000 yr)."""
        idx = int(np.argmin(np.abs(self.ages - self.DURATION_LABELING)))
        simulated = self.fnew_simulated[idx]

        self.assertGreater(simulated, 0.5)
        self.assertLess(simulated, 1.0)
        np.testing.assert_allclose(self.fnew_analytical[idx], simulated, rtol=1e-3)


if __name__ == '__main__':
    unittest.main()

