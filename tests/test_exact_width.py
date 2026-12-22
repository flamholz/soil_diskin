"""soil_diskin.exact_width: every exact width a grid resolves, and the broadest kept."""
import numpy as np
import pytest

from soil_diskin.exact_width import exact_roots, pick, within


def error(x):  # zeros at 1.05 and 1.15, both inside the grid step [1, 1.25], and at 3.1
    return (x - 1.05) * (x - 1.15) * (x - 3.1)


GRID = np.arange(0., 5.01, .25)
TOL = 1e-12


def test_every_root_is_found_also_two_inside_one_grid_step():
    assert np.sign(error(1.)) == np.sign(error(1.25))  # no sign change shows the pair
    roots = exact_roots(error, GRID, tol=TOL)
    np.testing.assert_allclose([r.x for r in roots], [1.05, 1.15, 3.1], rtol=1e-11)
    assert all(r.lo <= r.x <= r.hi for r in roots)
    assert roots[1].hi <= roots[2].lo  # each bracket holds one root


def test_a_grid_point_on_a_root_and_a_tie_between_neighbours_count_each_root_once():
    np.testing.assert_allclose([r.x for r in exact_roots(lambda x: x - 2., GRID, tol=TOL)], [2.])
    # Positive at every grid point and equal at 1.125 and 1.375: both are extrema, and their steps overlap.
    tied = exact_roots(lambda x: (x - 1.24) * (x - 1.26), np.r_[1., 1.125, 1.375, 1.5], tol=TOL)
    np.testing.assert_allclose([r.x for r in tied], [1.24, 1.26], rtol=1e-11)


def test_pick_keeps_a_fit_only_on_the_broadest_root():
    roots = exact_roots(error, GRID, tol=TOL)
    assert pick(roots, [(1.05, True, 0.), (1.15, True, 0.)]) is None  # both narrower: the broadest root wins
    assert pick(roots, [(1.15, True, 0.), (3.1 + 1e-9, True, 1e-20), (3.1, True, 1e-22)]) == 2
    assert pick(roots, [(3.1, False, 1e-3)]) is None  # not exact
    assert pick([], [(1., False, .3), (2., False, .1)]) == 1  # no exact width: the lowest objective
    assert pick([], []) is None


def test_within_reaches_the_edge_of_the_allowed_interval():
    points = within(GRID, lambda x: 0.6 <= x <= 3.3)
    np.testing.assert_allclose(points[[0, -1]], [.6, 3.3], atol=1e-11)
    np.testing.assert_array_equal(points[1:-1], GRID[(GRID > .6) & (GRID < 3.3)])
    assert len(within(GRID, lambda x: False)) == 0


def test_a_flat_run_is_not_searched():
    """Past ~1e18 years of width the power law's Fm no longer changes: a run of equal errors holds no root, and
    searching each of its points cost the error-map scan twice its time (item 67). Only the grid is evaluated."""
    calls = []

    def error(x):
        calls.append(x)
        return -.9 - np.exp(-x)  # nears zero only to a constant -0.9 in floating point: no root

    grid = np.r_[np.arange(0., 5., .5), np.geomspace(10., 1e30, 30)]
    assert exact_roots(error, grid, tol=TOL) == []
    assert len(calls) == len(grid)


def test_a_jump_across_zero_is_not_a_root():
    """The error may jump across zero between nearby widths (the exact Fm's adaptive quadrature, item 67): Brent's
    method then ends at the jump, where the error is not near zero. Only the true zero in the same step is kept."""
    def jumpy(x):
        return (x - 1.2) * (x - 3.1) + (1. if 2. < x < 2.6 else 0.)  # zeros at 1.2 and 3.1; jumps at 2 and 2.6

    assert jumpy(2.) < 0 < jumpy(2.5) and jumpy(2.75) < 0  # two sign changes that are jumps, no zero between
    found = exact_roots(jumpy, np.r_[0., 2., 2.5, 2.75, 5.], tol=TOL)
    np.testing.assert_allclose([r.x for r in found], [1.2, 3.1], rtol=1e-11)
    assert exact_roots(lambda x: np.sign(x - 2.6), GRID, tol=TOL) == []  # a step across zero and nothing else


def test_a_zero_on_the_grid_does_not_hide_a_twin_in_either_step_beside_it():
    """A grid point whose error is exactly zero has no sign; a twin in a step beside it changes no sign at the
    step's ends (item 67 review). Both orientations: the grid point is the narrow root, or the broad one."""
    narrow_on_grid = exact_roots(lambda x: (x - 1.) * (x - 1.15), np.r_[.5, 1., 1.25, 2.], tol=TOL)
    np.testing.assert_allclose([r.x for r in narrow_on_grid], [1., 1.15], rtol=1e-11)
    assert narrow_on_grid[0].hi <= narrow_on_grid[1].lo
    assert pick(narrow_on_grid, [(1., True, 0.)]) is None  # the narrow grid root is not the broadest's value
    broad_on_grid = exact_roots(lambda x: (x - 1.1) * (x - 1.25), np.r_[.5, 1., 1.25, 2.], tol=TOL)
    np.testing.assert_allclose([r.x for r in broad_on_grid], [1.1, 1.25], rtol=1e-11)
    assert 1.1 < broad_on_grid[1].lo < 1.25
    assert pick(broad_on_grid, [(1.1, True, 0.)]) is None  # nor is the narrow twin the broad grid root's value
    assert pick(broad_on_grid, [(1.25, True, 0.)]) == 0
    single = exact_roots(lambda x: x - 1., np.r_[.5, 1., 1.25, 2.], tol=TOL)  # a lone zero: nothing beside it
    np.testing.assert_allclose([r.x for r in single], [1.])



# Item 67 review round 2: two consecutive grid points that are both roots used to skip each other, so the narrower's
# interval reached the broader's width and pick kept the narrower.
PAIR_GRID = np.r_[.5, 1., 1.25, 2.]


def test_neighbouring_grid_roots_part_at_the_turn_between_them():
    pair = exact_roots(lambda x: (x - 1.) * (x - 1.25), PAIR_GRID, tol=TOL)
    np.testing.assert_allclose([r.x for r in pair], [1., 1.25])
    assert pair[0].hi == pair[1].lo == pytest.approx(1.125, abs=1e-9)


@pytest.mark.parametrize('width, kept', [(1., None), (1.25, 0)])
def test_of_two_neighbouring_grid_roots_only_the_broader_candidate_is_kept(width, kept):
    pair = exact_roots(lambda x: (x - 1.) * (x - 1.25), PAIR_GRID, tol=TOL)
    assert pick(pair, [(width, True, 0.)]) == kept  # None: the broadest root is taken instead


def test_a_run_of_grid_zeros_parts_at_the_midpoints():
    flat = exact_roots(lambda x: 0. if 1. <= x <= 1.5 else (x - 1.) * (x - 1.5), np.r_[.5, 1., 1.25, 1.5, 2.],
                       tol=TOL)
    assert [r.x for r in flat] == [1., 1.25, 1.5]
    assert [(r.lo, r.hi) for r in flat] == [(.5, 1.125), (1.125, 1.375), (1.375, 2.)]
    assert pick(flat, [(1.25, True, 0.)]) is None


def test_a_lone_grid_root_keeps_both_its_steps():
    [lone] = exact_roots(lambda x: (x - 1.) * (x - 3.), PAIR_GRID, tol=TOL)
    assert (lone.x, lone.lo, lone.hi) == (1., .5, 1.25)
    assert pick([lone], [(1., True, 0.)]) == 0
