"""
Code to make simulated PTA datasets with PINT
Created by Bence Becsy, Jeff Hazboun, Aaron Johnson
With code adapted from libstempo (Michele Vallisneri)

"""
import copy
import glob
import os
from dataclasses import dataclass
from astropy.time import TimeDelta
from astropy.time.core import Time
import astropy.units as u
import numpy as np

from pint.phase import Phase
from pint.residuals import Residuals
import pint.toa as toa
from pint import models
from pint.simulation import make_fake_toas_fromMJDs
import pint.fitter
import tqdm

from enterprise.pulsar import Pulsar



@dataclass
class SimulatedPulsar:
    """
    Class to hold properties of a simulated pulsar
    """
    ephem: str = 'DE440'
    model: models.TimingModel = None
    toas: toa.TOAs = None
    residuals: Residuals = None
    name: str = None
    loc: dict = None
    added_signals: dict = None
    added_signals_time: dict = None

    def __repr__(self):
        return f"SimulatedPulsar({self.name})"

    def update_residuals(self):
        """Method to take the current TOAs and model and update the residuals with them"""
        self.residuals = Residuals(self.toas, self.model)

    def fit(self, fitter='auto', **fitter_kwargs):
        """
        Refit the timing model and update everything

        Parameters
        ----------
        fitter : str
            Type of fitter to use [auto]
        fitter_kwargs :
            Kwargs to pass onto fit_toas. Can be useful to set parameters such as max_chi2_increase, min_lambda, etc.
        """
        if fitter == 'wls':
            self.f = pint.fitter.WLSFitter(self.toas, self.model)
        elif fitter == 'gls':
            self.f = pint.fitter.GLSFitter(self.toas, self.model)
        elif fitter == 'downhill':
            self.f = pint.fitter.DownhillGLSFitter(self.toas, self.model)
        elif fitter == 'auto':
            self.f = pint.fitter.Fitter.auto(self.toas, self.model)
        else:
            err = f"{fitter=} must be one of 'wls', 'gls', 'downhill' or 'auto'"
            raise ValueError(err)
        
        self.f.fit_toas(**fitter_kwargs)
        self.model = self.f.model
        self.update_residuals()

    def write_partim(self, outpar: str, outtim: str, tempo2: bool = False):
        """Format for either PINT or Tempo2"""
        self.model.write_parfile(outpar)
        if tempo2:
            self.toas.write_TOA_file(outtim, format='Tempo2')
        else:
            self.toas.write_TOA_file(outtim)

    def update_added_signals(self, signal_name, param_dict, dt=None):
        """
        Update the timing model with a new signal
        """
        if self.added_signals is None: #this is first set to None and then to empty dict if make_ideal() is called - so good way to check if that was done
            raise ValueError("make_ideal() must be called on SimulatedPulsar before adding new signals.")
        if signal_name in self.added_signals:
            raise ValueError(f"{signal_name} already exists in the model.")
        self.added_signals[signal_name] = param_dict
        if dt is not None:
            self.added_signals_time[signal_name] = dt

    def to_enterprise(self, ephem='DE440'):
        """
        Convert to enterprise PintPulsar object
        """
        return Pulsar(self.toas, self.model, ephem=ephem, timing_package='pint')


def simulate_pulsar(parfile: str, obstimes, toaerr, freq=1440.0, observatory="AXIS", flags=None, ephem:str = 'DE440') -> SimulatedPulsar:
    """
    Create a SimulatedPulsar object from a par file and a list of toas

    Parameters
    ----------
    parfile : str
        Path to par file
    obstimes : array
        List of observation times [MJD]
    toaerr : float or array
        Measurement error - either a common error, or a list of errors of the same length as obstimes [us]
    freq : float or array, optional
        Observation frequency - either a common value or a list [MHz]
    observatory : str, optional
        Observatory for fake toas
    """
    if not os.path.isfile(parfile):
        raise FileNotFoundError("par file does not exist.")

    model = models.get_model(parfile)
    toas = make_fake_toas_fromMJDs(obstimes, model,
                                   freq=freq * u.MHz,
                                   obs=observatory,
                                   flags=flags,
                                   error=toaerr * u.us)
    residuals = Residuals(toas, model)
    name = model.PSR.value

    if hasattr(model, 'RAJ') and hasattr(model, 'DECJ'):
        loc = {'RAJ': model.RAJ.value, 'DECJ': model.DECJ.value}
    elif hasattr(model, 'ELONG') and hasattr(model, 'ELAT'):
        loc = {'ELONG': model.ELONG.value, 'ELAT': model.ELAT.value}
    else:
        raise AttributeError("No pulsar location information (RAJ/DECJ or ELONG/ELAT) in parfile.")
    

    return SimulatedPulsar(ephem=ephem, model=model, toas=toas, residuals=residuals, name=name, loc=loc)


def load_pulsar(parfile: str, timfile: str, ephem:str = 'DE440') -> SimulatedPulsar:
    """
    Load a SimulatedPulsar object from a par and tim file

    Parameters
    ----------
    parfile : str
        Path to par file
    timfile : str
        Path to tim file
    """
    if not os.path.isfile(parfile):
        raise FileNotFoundError("par file does not exist.")
    if not os.path.isfile(timfile):
        raise FileNotFoundError("tim file does not exist.")

    model = models.get_model(parfile)
    toas = toa.get_TOAs(timfile, ephem=ephem, planets=True)
    residuals = Residuals(toas, model)
    name = model.PSR.value

    if hasattr(model, 'RAJ') and hasattr(model, 'DECJ'):
        loc = {'RAJ': model.RAJ.value, 'DECJ': model.DECJ.value}
    elif hasattr(model, 'ELONG') and hasattr(model, 'ELAT'):
        loc = {'ELONG': model.ELONG.value, 'ELAT': model.ELAT.value}
    else:
        raise AttributeError("No pulsar location information (RAJ/DECJ or ELONG/ELAT) in parfile.")
    

    return SimulatedPulsar(ephem=ephem, model=model, toas=toas, residuals=residuals, name=name, loc=loc)


def load_from_directories(pardir: str, timdir: str, ephem:str = 'DE440', num_psrs: int = None, debug=False) -> list:
    """
    Takes a directory of par files and a directory of tim files and
    loads them into a list of SimulatedPulsar objects
    """
    if not os.path.isdir(pardir):
        raise FileNotFoundError("par directory does not exist.")
    if not os.path.isdir(timdir):
        raise FileNotFoundError("tim directory does not exist.")
    unfiltered_pars = sorted(glob.glob(pardir + "/*.par"))
    filtered_pars = [p for p in unfiltered_pars if ".t2" not in p]
    unfiltered_tims = sorted(glob.glob(timdir + "/*.tim"))
    combo_list = list(zip(filtered_pars, unfiltered_tims))
    psrs = []
    for par, tim in combo_list:
        if num_psrs:
            if len(psrs) >= num_psrs:
                break
        if debug: print(f"loading {par=}, {tim=}")
        psrs.append(load_pulsar(par, tim, ephem=ephem))
    return psrs


def make_ideal(psr: SimulatedPulsar, iterations: int = 2):
    """
    Takes a pint.TOAs and pint.TimingModel object and effectively zeros out the residuals.
    """
    for ii in range(iterations):
        residuals = Residuals(psr.toas, psr.model)
        psr.toas.adjust_TOAs(TimeDelta(-1.0*residuals.time_resids))
    psr.added_signals = {}
    psr.added_signals_time = {}
    psr.update_residuals()



def generate_new_toas(old_mjds, old_errors, start_mjd, end_mjd, drop_extrema=True, rng=None):
    """ Generate new observation times (MJDs) and errors, drawn from the previous intervals
    between observations and from the previous TOAs.

    Parameters
    ----------
    old_mjds : astropy.units.quantity.Quantity object
        mjds of all past TOAs, in days
    old_errors : astropy.units.quantity.Quantity object
        the errors of all past TOAs, usually in us
    start_mjd : float or astropy.time.core.Time object
        starting observation (old toas.last_MJD) float, in days
    end_mjd : float or astropy.time.core.Time
        new final observation date, in days
    drop_extrema : bool
        Whether or not to drop the lowest and highest observing time intervals
    rng : None, int, numpy.random.Generator or numpy.random.RandomState
        Source of the random draws. None uses the global numpy.random state, as set by
        np.random.seed; an int seeds a new numpy.random.default_rng.

    Returns
    -------
    new_mjds : astropy.units.quantity.Quantity
        TOA MJD of each new observation, in days
    new_errors : astropy.units.quantity.Quantity
        TOA error of each new observation, in same units as old_errors, usually us
    source_idx : numpy.ndarray of int
        Index of the past TOA each new TOA takes its error from
        (extend_pulsar_duration also copies its observatory, frequency and flags)

    """
    if rng is None:
        rng = np.random
    elif isinstance(rng, (int, np.integer)):
        rng = np.random.default_rng(rng)

    # get start and end as floats
    if isinstance(end_mjd, Time):
        end_mjd = end_mjd.value
    if isinstance(start_mjd, Time):
        start_mjd = start_mjd.value

    # intervals between consecutive observations; a .tim file need not be in time order
    old_mjd_intervals = np.diff(np.sort(old_mjds)).value
    if drop_extrema:
        old_mjd_intervals = np.sort(old_mjd_intervals)[1:-1] # drop longest and shortest

    new_mjds = []
    source_idx = []
    # generate a new observation, with a time difference from the current one drawn from previous time differences
    cur_mjd = start_mjd + rng.choice(old_mjd_intervals)
    # draw the past TOA whose error the new observation takes; choice(n) makes the same
    # draw as choosing directly from the n errors
    cur_idx = rng.choice(len(old_errors))

    while (cur_mjd < end_mjd): # if this new observation is before our end date
        # append the current observation
        new_mjds.append(cur_mjd)
        source_idx.append(cur_idx)
        # generate next observation
        cur_mjd = cur_mjd + rng.choice(old_mjd_intervals)
        cur_idx = rng.choice(len(old_errors))
    source_idx = np.array(source_idx, dtype=int)
    new_errors = old_errors[source_idx]
    new_mjds = np.array(new_mjds, dtype=float) * old_mjds.unit
    return new_mjds, new_errors, source_idx


def extend_pulsar_duration(psr: SimulatedPulsar, end_mjd=None, extend_by_mjd=None, drop_extrema=True,
                           rng=None):
    """ Generate new toas and add them to the pulsar, until some end date.

    Parameters
    ----------
    psr : pta_replicator.simulate.SimulatedPulsar object
        simulated pulsar, to have toas added to it
    end_mjd : float or Time object
        new date to end observations, in MJDs
    extend_by_mjd : float or Time object
        number of MJDs to extend beyond latest
    drop_extrema : bool
        Whether or not to drop the lowest and highest observing time intervals
    rng : None, int, numpy.random.Generator or numpy.random.RandomState
        Source of the random draws (see generate_new_toas); None uses the global numpy.random state

    Only provide one of end_mjd or extend_by_mjd.
    The intervals between new TOAs are drawn from the existing ones, and each new TOA copies
    the error, observatory, frequency and flags of an existing TOA drawn at random, so a
    pulsar keeps its own cadence, backends and errors.
    Extend before adding signals: the new TOAs do not carry them. The new residuals will be
    wacky until you make ideal and re-inject noise.

    """
    if end_mjd is not None and extend_by_mjd is not None:
        err = f"Only provide one of {end_mjd=} and {extend_by_mjd=}"
        raise ValueError(err)
    elif end_mjd is None:
        if extend_by_mjd is None:
            err = f"Must provide one of {end_mjd=} or {extend_by_mjd=}"
            raise ValueError(err)
        else:
            end_mjd = psr.toas.last_MJD.value + extend_by_mjd
    if psr.added_signals:
        raise ValueError("extend_pulsar_duration adds TOAs without the signals already added; "
                         "extend first, then call make_ideal() and add signals")

    old_toas = psr.toas
    # get new mjds and errors, and the old TOA each new one copies
    new_mjds, new_errors, source_idx = generate_new_toas(
        old_mjds=old_toas.get_mjds(), old_errors=old_toas.get_errors(),
        start_mjd=old_toas.last_MJD, end_mjd=end_mjd, drop_extrema=drop_extrema, rng=rng)
    if not len(new_mjds):
        return

    freqs = old_toas.get_freqs()[source_idx]
    sites = old_toas.get_obss()[source_idx]
    # copy each source TOA's flags, less PINT's per-TOA bookkeeping: clock corrections are
    # applied afresh to the new times, and pulse numbers are computed below
    flags = [{key: value for key, value in old_toas.table['flags'][idx].items()
              if key not in ('clkcorr', 'pn', 'padd')} for idx in source_idx]

    # make the TOA objects, one set per observatory since get_TOAs_array takes one
    clock = old_toas.clock_corr_info
    new_sets = []
    for site in dict.fromkeys(sites):
        sel = np.flatnonzero(sites == site)
        new_toas = toa.get_TOAs_array(
            new_mjds[sel], obs=site, errors=new_errors[sel], freqs=freqs[sel],
            flags=[flags[ii] for ii in sel], planets=old_toas.planets, ephem=old_toas.ephem,
            include_bipm=clock.get('include_bipm', True),
            **({'bipm_version': clock['bipm_version']} if 'bipm_version' in clock else {}))
        new_toas.obliquity = old_toas.obliquity # use same obliquity ig
        new_sets.append(new_toas)

    # PINT caches flag values as table columns when it selects TOAs by flag (JUMPs,
    # noise parameters) and rebuilds them on every use; drop them so the tables stack
    flag_keys = set().union(*old_toas.table['flags'])
    cached = [col for col in old_toas.table.colnames
              if col in flag_keys and col not in new_sets[0].table.colnames]
    old_toas.table.remove_columns(cached)

    # combine the new custom toas with the old ones; merge adds the derived columns the
    # old TOAs have (positions, ecliptic velocities, TDBs), and NaN pulse numbers
    old_toas.merge(*new_sets)
    if 'pulse_number' in old_toas.table.colnames:
        missing = np.isnan(old_toas.table['pulse_number'])
        phase = psr.model.phase(old_toas, abs_phase=True) + Phase(old_toas.table['delta_pulse_number'])
        old_toas.table['pulse_number'][missing] = phase.int[missing]

    # update the residuals to include all the new ones
    psr.update_residuals()


def shorten_pulsar_duration(psr: SimulatedPulsar, end_mjd, make_new = False, debug=False):
    """ Remove toas that are after the end date.

    Parameters
    ----------
    psr : pta_replicator.simulate.SimulatedPulsar object
        simulated pulsar, to have toas removed from it
    end_mjd : float or Time object
        MJD for new end of observations, in days; TOAs on it are kept
    make_new : boolean
        Whether to return a new pulsar and leave psr unchanged, otherwise modify psr in place
        and return None
    debug : boolean
        Whether to print debugging info

    The record of each added signal (added_signals_time) is cut with the TOAs.
    The new residuals will be wacky until you make ideal and re-inject noise.

    """

    if isinstance(end_mjd, Time):
        end_mjd = end_mjd.value

    cur_first_mjd = psr.toas.first_MJD.value
    cur_last_mjd = psr.toas.last_MJD.value

    if cur_first_mjd > end_mjd:
        err = f"Pulsar data starts at {cur_first_mjd}, no data before {end_mjd=}."
        raise ValueError(err)

    # a new pulsar is a full copy (model, TOAs, added signals), cut in place below
    if make_new:
        psr = copy.deepcopy(psr)
    if cur_last_mjd <= end_mjd:
        if debug: print(f"{cur_last_mjd=} already before {end_mjd=}")
        return psr if make_new else None

    # limit the toas
    keep = psr.toas.get_mjds() <= (end_mjd*u.d)
    psr.toas = psr.toas[keep]
    # each added signal's per-TOA record follows the TOAs it was added to
    if psr.added_signals_time:
        for name, delay in psr.added_signals_time.items():
            psr.added_signals_time[name] = delay[keep]
    # update the residuals to include all the new ones
    psr.update_residuals()
    return psr if make_new else None
