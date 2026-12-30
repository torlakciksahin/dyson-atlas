"""Code of the paper Dyson Atlas I: selection, vetting, occurrence limits and figures."""
import warnings

# wavelength bins without data give an empty mean, which the fits leave out
warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)
warnings.filterwarnings("ignore", "invalid value encountered in (scalar )?divide", RuntimeWarning, module=r"numpy\._?core")
