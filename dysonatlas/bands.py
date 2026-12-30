"""Blackbodies and WISE pass-bands. Fluxes are in mJy, wavelengths in micron."""
import numpy as np
from .config import data

ZERO_POINT = dict(w1=309540.0, w2=171787.0, w3=31674.0, w4=8363.0)
WAVELENGTH = dict(w1=3.3526, w2=4.6028, w3=11.5608, w4=22.0883)
K_ZERO_POINT, K_WAVELENGTH = 666800.0, 2.159
GRID = np.geomspace(1.55, 30, 900)
W4_SHIFT = 1.033  # Brown, Jarrett & Cluver (2014): W4 responds 3.3 per cent further to the red


def blackbody(wavelength, temperature):
    """Planck function per unit frequency, arbitrary scale."""
    return wavelength**-3.0 / np.expm1(np.minimum(14387.77 / (wavelength * temperature), 500))


class Bands:
    """WISE responses on GRID. The zero points belong to a flat spectrum, F_nu = constant (column 2 of table 1 in section IV.4.h of the
    WISE Explanatory Supplement), so the quoted flux of any spectrum is its plain mean over the response."""

    def __init__(self, shift_w4=True):
        self.zero_point, self.wavelength = dict(ZERO_POINT), dict(WAVELENGTH)
        self.response = {b: self._read(b) for b in ZERO_POINT}
        if shift_w4:
            self.response["w4"] = np.interp(GRID / W4_SHIFT, GRID, self.response["w4"], left=0, right=0)
            self.wavelength["w4"] *= W4_SHIFT
            self.zero_point["w4"] /= W4_SHIFT**2

    @staticmethod
    def _read(band):
        w, r = np.loadtxt(data(f"wise_response/RSR-{band.upper()}.txt"), usecols=(0, 1)).T
        ok = np.isfinite(r) & (r > 0) & (w > 0)
        x = np.interp(GRID, w[ok], r[ok], 0, 0) / GRID * np.gradient(GRID)
        return x / x.sum()

    def flux(self, spectrum, band):
        """Quoted WISE flux density of a spectrum given on GRID."""
        return (spectrum * self.response[band]).sum()
