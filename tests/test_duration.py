"""Tests for extend_pulsar_duration and shorten_pulsar_duration."""
import copy
from pathlib import Path

import numpy as np
import pytest
from astropy.time import Time

from pta_replicator import simulate, white_noise

ROOT = Path(__file__).resolve().parent.parent
FLAGGED = (ROOT / 'test_partim' / 'par' / 'B1855+09.par', ROOT / 'test_partim' / 'tim' / 'B1855+09.tim')
SMALL_PAR = ROOT / 'test_partim_small' / 'par' / 'JPSR00.par'


@pytest.fixture(scope='module')
def flagged_pulsar():
    """A real NANOGrav pulsar: flags on every TOA, many frequencies, pulse numbers."""
    return simulate.load_pulsar(str(FLAGGED[0]), str(FLAGGED[1]))


@pytest.fixture(scope='module')
def flagless_pulsar():
    """A simulated pulsar with no flags, one site and one frequency."""
    return simulate.simulate_pulsar(str(SMALL_PAR), obstimes=np.arange(53000, 53000 + 5 * 365.25, 14.0),
                                    toaerr=0.5)


@pytest.fixture(scope='module')
def two_site_pulsar():
    """A simulated pulsar observed from two sites at different frequencies."""
    psr = simulate.simulate_pulsar(str(SMALL_PAR), obstimes=np.arange(53000, 54800, 14.0), toaerr=0.5,
                                   freq=1400.0, observatory='gbt')
    other = simulate.simulate_pulsar(str(SMALL_PAR), obstimes=np.arange(53007, 54800, 14.0), toaerr=1.0,
                                     freq=430.0, observatory='arecibo')
    psr.toas.merge(other.toas)
    psr.update_residuals()
    return psr


def extended(psr, days=200.0, rng=1):
    """A copy of psr extended by `days`, and the number of TOAs it had."""
    out = copy.deepcopy(psr)
    simulate.extend_pulsar_duration(out, extend_by_mjd=days, rng=rng)
    return out, psr.toas.ntoas


@pytest.mark.parametrize('name', ['flagged_pulsar', 'flagless_pulsar', 'two_site_pulsar'])
def test_extend_copies_existing_toas(name, request):
    psr = request.getfixturevalue(name)
    out, nold = extended(psr)
    new = slice(nold, None)
    assert out.toas.ntoas > nold

    # the new TOAs are later than the old ones and stop before the end date
    new_mjds = out.toas.get_mjds()[new].value
    assert np.all(new_mjds > psr.toas.last_MJD.value)
    assert np.all(new_mjds < psr.toas.last_MJD.value + 200.0)
    # each takes a real site, frequency, error and flags from an existing TOA
    assert set(out.toas.get_obss()[new]) <= set(psr.toas.get_obss())
    assert set(out.toas.get_freqs()[new].value) <= set(psr.toas.get_freqs().value)
    assert set(out.toas.get_errors()[new].value) <= set(psr.toas.get_errors().value)
    old_flag_sets = {frozenset(k for k in fl if k != 'clkcorr') for fl in psr.toas.table['flags']}
    assert all(frozenset(k for k in fl if k != 'clkcorr') in old_flag_sets for fl in out.toas.table['flags'][new])
    # the merged pulsar has finite residuals, and pulse numbers if the old TOAs had them
    assert np.all(np.isfinite(out.residuals.time_resids.value))
    if 'pulse_number' in psr.toas.table.colnames:
        assert not np.any(np.isnan(out.toas.table['pulse_number']))


def test_extend_keeps_each_site_with_its_frequency(two_site_pulsar):
    out, nold = extended(two_site_pulsar, days=400.0)
    sites, freqs = out.toas.get_obss()[nold:], out.toas.get_freqs()[nold:].value
    assert set(sites) == {'gbt', 'arecibo'}
    assert np.all(freqs[sites == 'gbt'] == 1400.0) and np.all(freqs[sites == 'arecibo'] == 430.0)


def test_extend_is_reproducible(flagless_pulsar):
    first, _ = extended(flagless_pulsar, rng=5)
    again, _ = extended(flagless_pulsar, rng=5)
    assert np.array_equal(first.toas.get_mjds().value, again.toas.get_mjds().value)

    # rng=None draws from the global state, as a RandomState with the same seed does
    np.random.seed(9)
    global_draw, _ = extended(flagless_pulsar, rng=None)
    legacy_draw, _ = extended(flagless_pulsar, rng=np.random.RandomState(9))
    assert np.array_equal(global_draw.toas.get_mjds().value, legacy_draw.toas.get_mjds().value)
    assert np.array_equal(global_draw.toas.get_errors().value, legacy_draw.toas.get_errors().value)


def test_extend_after_adding_signals_raises(flagless_pulsar):
    psr = copy.deepcopy(flagless_pulsar)
    simulate.make_ideal(psr)
    white_noise.add_measurement_noise(psr, efac=1.0, seed=1)
    with pytest.raises(ValueError):
        simulate.extend_pulsar_duration(psr, extend_by_mjd=100.0)


@pytest.mark.parametrize('name', ['flagged_pulsar', 'flagless_pulsar', 'two_site_pulsar'])
def test_extend_then_shorten_restores_the_toas(name, request):
    psr = request.getfixturevalue(name)
    out, _ = extended(psr)
    end = psr.toas.last_MJD

    cut = simulate.shorten_pulsar_duration(out, end_mjd=end, make_new=True)
    assert out.toas.ntoas > psr.toas.ntoas                      # make_new leaves the input alone
    simulate.shorten_pulsar_duration(out, end_mjd=Time(end, format='mjd'))
    for short in (cut, out):
        assert np.array_equal(short.toas.get_mjds().value, psr.toas.get_mjds().value)
        assert np.array_equal(short.toas.get_errors().value, psr.toas.get_errors().value)


def test_shorten_cuts_added_signals(flagless_pulsar):
    psr = copy.deepcopy(flagless_pulsar)
    simulate.make_ideal(psr)
    white_noise.add_measurement_noise(psr, efac=1.0, seed=1)
    end = psr.toas.get_mjds()[psr.toas.ntoas // 2].value

    new = simulate.shorten_pulsar_duration(psr, end_mjd=end, make_new=True)
    assert set(new.added_signals) == set(psr.added_signals)
    for name, delay in new.added_signals_time.items():
        assert len(delay) == new.toas.ntoas
        assert np.array_equal(delay, psr.added_signals_time[name][:new.toas.ntoas])

    simulate.shorten_pulsar_duration(psr, end_mjd=end)
    assert np.array_equal(psr.toas.get_mjds().value, new.toas.get_mjds().value)
    assert all(len(delay) == psr.toas.ntoas for delay in psr.added_signals_time.values())


def test_shorten_with_nothing_to_cut(flagless_pulsar):
    end = flagless_pulsar.toas.last_MJD.value + 10
    new = simulate.shorten_pulsar_duration(flagless_pulsar, end_mjd=end, make_new=True)
    assert new is not flagless_pulsar
    assert np.array_equal(new.toas.get_mjds().value, flagless_pulsar.toas.get_mjds().value)
    assert simulate.shorten_pulsar_duration(copy.deepcopy(flagless_pulsar), end_mjd=end) is None
