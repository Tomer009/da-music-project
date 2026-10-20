"""GERES Seismic Array geometry and slowness-parameterized steering vectors.

Provides `GERESArray` implementing the 25-station layout of the German Experimental
Seismic System (GERES / IMS PS19) located in the Bavarian Forest, Germany.
Eliminates legacy modeling bugs (double-projection and hardcoded elevation) by implementing
direct horizontal apparent slowness delay computation:
    tau_m = r_m · s = x_m * p_x + y_m * p_y
"""

from typing import Optional, Union, List, Tuple, Literal, Dict
import math
import torch
from .base import BaseArray


# Official BGR / IMS PS19 station coordinates for the canonical 25-station GERES array
# Relative East-North-Up (ENU) coordinates in meters relative to central station GEA0 (0, 0, 0)
# Derived from BGR EIDA FDSN station catalog:
# Station GEA0 (Center): Lat 48.835994° N, Lon 13.700943° E, Alt 1021.0 m
GERES_CANONICAL_STATIONS: Dict[str, Tuple[float, float, float]] = {
    # Central Reference Element
    "GEA0": (0.000, 0.000, 0.000),
    # Ring A (~200m radius)
    "GEA1": (147.361, -53.833, -7.000),
    "GEA2": (-1.689, 201.983, 45.000),
    "GEA3": (-141.928, -197.312, 3.000),
    # Ring B (~430m radius)
    "GEB1": (408.014, 235.351, 4.000),
    "GEB2": (-241.783, 300.973, 82.000),
    "GEB3": (-442.964, 20.688, 42.000),
    "GEB4": (-227.099, -439.781, -19.000),
    "GEB5": (298.613, -241.802, -37.000),
    # Ring C (~925m radius)
    "GEC1": (584.965, 495.616, 23.000),
    "GEC2": (-23.202, 924.163, 129.000),
    "GEC3": (-748.112, 619.186, 126.000),
    "GEC4": (-1046.505, -186.190, 84.000),
    "GEC5": (-455.299, -800.927, -29.000),
    "GEC6": (511.541, -1112.689, -102.000),
    "GEC7": (922.346, -142.812, -48.000),
    # Ring D (~2000m radius, aperture ~4 km)
    "GED1": (944.006, 1735.768, 3.000),
    "GED2": (-423.139, 1846.992, -58.000),
    "GED3": (-1474.564, 1077.319, -102.000),
    "GED4": (-1632.865, 197.868, 20.000),
    "GED5": (-1560.469, -1357.382, 58.000),
    "GED6": (-390.833, -1915.729, 55.000),
    "GED7": (1033.288, -1779.256, -88.000),
    "GED8": (1770.020, -406.414, -89.000),
    "GED9": (1565.535, 735.860, -45.000),
}


class GERESArray(BaseArray):
    """GERES (German Experimental Seismic System) 25-station regional array.

    Models the canonical IMS PS19 array located in the Bavarian Forest (Bayerischer Wald,
    Germany). Provides seismologically sound wavefront parameterization via horizontal
    apparent slowness vectors $\\mathbf{s} = [p_x, p_y]^T$ or polar back-azimuth and
    slowness magnitude $(\\theta, u)$.

    Fixes Forensic Audit Defects:
    -----------------------------
    1. **Eliminated Slowness Double-Projection**:
       Previous reference code mistakenly divided $v = 1/s$ and multiplied by $\\sin\\theta$,
       effectively multiplying by $\\sin^2\\theta$. Here, physical plane wave arrival
       delays are computed directly:
       $$\\tau_m = \\mathbf{r}_m \\cdot \\mathbf{s} = x_m p_x + y_m p_y$$
    2. **Removed Arbitrary Elevation Angle**:
       Eliminates the legacy hardcoded $-45^\\circ$ elevation angle, correctly treating
       the array response in horizontal slowness coordinates.
    3. **Canonical 25-Station Reference & 18-Station TVT23 Subset**:
       Supports full 25 stations or the exact 18-station subset utilized in the TVT23
       Soreq benchmark.

    Parameters
    ----------
    stations : int or list of str, optional
        - If None or 25: uses all 25 canonical stations.
        - If 18: uses the first 18 stations (reproducing TVT23 Soreq setup).
        - If list of str: selects custom subset of station codes (e.g., `["GEA0", "GEA1"]`).
    reference_frequency : float, default=1.0
        Reference frequency $f_0$ in Hz for narrowband processing (typical seismic P-wave band).
    custom_coordinates : dict of str -> tuple of (float, float, float), optional
        Optional custom dictionary overriding station ENU coordinates.
    """

    def __init__(
        self,
        stations: Optional[Union[int, List[str]]] = None,
        reference_frequency: float = 1.0,
        custom_coordinates: Optional[Dict[str, Tuple[float, float, float]]] = None,
    ) -> None:
        coords_dict = custom_coordinates or GERES_CANONICAL_STATIONS
        all_station_names = list(coords_dict.keys())

        if stations is None or stations == len(all_station_names):
            selected_names = all_station_names
        elif isinstance(stations, int):
            if stations < 2 or stations > len(all_station_names):
                raise ValueError(
                    f"Number of stations must be between 2 and {len(all_station_names)}, got {stations}."
                )
            selected_names = all_station_names[:stations]
        elif isinstance(stations, list):
            selected_names = stations
            for s in selected_names:
                if s not in coords_dict:
                    raise KeyError(f"Station '{s}' not found in GERES coordinate catalog.")
        else:
            raise TypeError(f"Invalid type for stations: {type(stations)}.")

        positions_list = [coords_dict[s] for s in selected_names]
        positions_tensor = torch.tensor(positions_list, dtype=torch.float32)

        # For seismic propagation, c = lambda * f0.
        # We set reference_frequency f0 and nominal seismic velocity c = 5000 m/s (5 km/s)
        # so wavelength lambda = c / f0.
        nominal_c = 5000.0  # nominal P-wave velocity in crust (m/s)
        self.reference_frequency = float(reference_frequency)
        nominal_wavelength = nominal_c / self.reference_frequency

        super().__init__(
            positions=positions_tensor,
            wavelength=nominal_wavelength,
            c=nominal_c,
        )

        self.station_names = selected_names

    @staticmethod
    def slowness_from_azimuth_magnitude(
        azimuth: torch.Tensor,
        slowness_mag: torch.Tensor,
        convention: Literal["seismic", "cartesian"] = "seismic",
    ) -> torch.Tensor:
        """Converts polar azimuth and slowness magnitude into slowness vector $\\mathbf{s} = [p_x, p_y]$.

        Parameters
        ----------
        azimuth : torch.Tensor
            Azimuth angle in radians of shape `(*batch)`.
        slowness_mag : torch.Tensor
            Horizontal slowness magnitude $u = \\|\\mathbf{s}\\|$ of shape `(*batch)`.
        convention : Literal["seismic", "cartesian"], default="seismic"
            - `"seismic"`: $\\theta$ is back-azimuth measured clockwise from North (+y).
              Then $p_x = u \\sin\\theta$ (East), $p_y = u \\cos\\theta$ (North).
            - `"cartesian"`: $\\psi$ is measured counter-clockwise from East (+x).
              Then $p_x = u \\cos\\psi$, $p_y = u \\sin\\psi$.

        Returns
        -------
        s : torch.Tensor
            Slowness vector of shape `(*batch, 2)`: `[..., 0]` is $p_x$, `[..., 1]` is $p_y$.
        """
        if not isinstance(azimuth, torch.Tensor):
            azimuth = torch.tensor(azimuth, dtype=torch.float32)
        if not isinstance(slowness_mag, torch.Tensor):
            slowness_mag = torch.tensor(slowness_mag, dtype=azimuth.dtype, device=azimuth.device)

        if convention == "seismic":
            # Back-azimuth: 0 = North, 90 = East
            px = slowness_mag * torch.sin(azimuth)
            py = slowness_mag * torch.cos(azimuth)
        elif convention == "cartesian":
            px = slowness_mag * torch.cos(azimuth)
            py = slowness_mag * torch.sin(azimuth)
        else:
            raise ValueError(f"Unknown convention '{convention}'. Use 'seismic' or 'cartesian'.")

        return torch.stack([px, py], dim=-1)

    @staticmethod
    def azimuth_magnitude_from_slowness(
        slowness: torch.Tensor,
        convention: Literal["seismic", "cartesian"] = "seismic",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Converts slowness vector $[p_x, p_y]$ to polar azimuth and slowness magnitude.

        Parameters
        ----------
        slowness : torch.Tensor
            Slowness tensor of shape `(*batch, 2)`.
        convention : Literal["seismic", "cartesian"], default="seismic"
            Convention for azimuth definition.

        Returns
        -------
        azimuth : torch.Tensor
            Azimuth in radians in $[0, 2\\pi)$ of shape `(*batch)`.
        slowness_mag : torch.Tensor
            Slowness magnitude $u = \\sqrt{p_x^2 + p_y^2}$ of shape `(*batch)`.
        """
        px = slowness[..., 0]
        py = slowness[..., 1]
        mag = torch.sqrt(px**2 + py**2)

        if convention == "seismic":
            # theta = atan2(East, North) = atan2(px, py)
            azimuth = torch.atan2(px, py) % (2.0 * math.pi)
        elif convention == "cartesian":
            azimuth = torch.atan2(py, px) % (2.0 * math.pi)
        else:
            raise ValueError(f"Unknown convention '{convention}'.")

        return azimuth, mag

    def delays(
        self,
        slowness: torch.Tensor,
        slowness_unit: Literal["s/km", "s/m"] = "s/km",
        include_elevation: bool = False,
    ) -> torch.Tensor:
        """Computes true physical time delays $\\tau_m = \\mathbf{r}_m \\cdot \\mathbf{s}$ in seconds.

        Parameters
        ----------
        slowness : torch.Tensor
            Horizontal slowness tensor of shape `(*batch, 2)`: `[..., 0]` is $p_x$, `[..., 1]` is $p_y$.
        slowness_unit : Literal["s/km", "s/m"], default="s/km"
            Units of the input slowness tensor.
            - If `"s/km"`, automatically scaled by $10^{-3}$ to convert to SI s/m.
            - If `"s/m"`, used directly.
        include_elevation : bool, default=False
            If True and vertical slowness $p_z$ is zero/omitted, topography $z_m$ is ignored.

        Returns
        -------
        tau : torch.Tensor
            Arrival delays $\\tau_m$ in seconds for each sensor, shape `(*batch, M)`.
        """
        if not isinstance(slowness, torch.Tensor):
            slowness = torch.tensor(slowness, dtype=torch.float32, device=self.positions.device)

        if slowness.shape[-1] != 2:
            raise ValueError(f"Expected slowness vector of shape (*batch, 2), got {slowness.shape}.")

        scale = 1e-3 if slowness_unit == "s/km" else 1.0
        s_si = slowness * scale  # in s/m

        # Sensor horizontal positions r_xy: (M, 2) [East, North]
        r_xy = self.positions[:, :2]  # (M, 2)

        # tau_m = r_m · s = s @ r_xy.T
        # slowness: (*batch, 2), r_xy: (M, 2) -> tau: (*batch, M)
        tau = torch.matmul(s_si, r_xy.T)
        return tau

    def steering_vector(
        self,
        slowness: torch.Tensor,
        freqs: Optional[Union[float, torch.Tensor]] = None,
        slowness_unit: Literal["s/km", "s/m"] = "s/km",
    ) -> torch.Tensor:
        """Computes GERES steering vector from slowness vector $\\mathbf{s} = [p_x, p_y]$.

        $$a_m(\\mathbf{s}, f) = \\exp(-j 2\\pi f \\tau_m) = \\exp(-j 2\\pi f (\\mathbf{r}_m \\cdot \\mathbf{s}))$$

        Parameters
        ----------
        slowness : torch.Tensor
            Horizontal slowness vector of shape `(*batch, 2)`.
        freqs : float or torch.Tensor, optional
            Frequency in Hz. If None, uses `self.reference_frequency` (default 1.0 Hz).
        slowness_unit : Literal["s/km", "s/m"], default="s/km"
            Units of `slowness`.

        Returns
        -------
        a : torch.Tensor
            Complex steering vector of shape `(*batch, M)` or `(*batch, F, M)`.
        """
        delays = self.delays(slowness=slowness, slowness_unit=slowness_unit)
        f = self.reference_frequency if freqs is None else freqs
        return self.steering_vector_from_delays(delays=delays, freqs=f)

    def steering_vector_from_azimuth_slowness(
        self,
        azimuth: torch.Tensor,
        slowness_mag: torch.Tensor,
        freqs: Optional[Union[float, torch.Tensor]] = None,
        convention: Literal["seismic", "cartesian"] = "seismic",
        slowness_unit: Literal["s/km", "s/m"] = "s/km",
    ) -> torch.Tensor:
        """Convenience method to compute steering vector from polar $(\\theta, u)$ coordinates.

        Parameters
        ----------
        azimuth : torch.Tensor
            Azimuth angle in radians `(*batch)`.
        slowness_mag : torch.Tensor
            Horizontal apparent slowness magnitude `(*batch)`.
        freqs : float or torch.Tensor, optional
            Frequency in Hz.
        convention : Literal["seismic", "cartesian"], default="seismic"
            Azimuth angle convention.
        slowness_unit : Literal["s/km", "s/m"], default="s/km"
            Units of `slowness_mag`.

        Returns
        -------
        a : torch.Tensor
            Complex steering vector of shape `(*batch, M)` or `(*batch, F, M)`.
        """
        s_vec = self.slowness_from_azimuth_magnitude(
            azimuth=azimuth,
            slowness_mag=slowness_mag,
            convention=convention,
        )
        return self.steering_vector(slowness=s_vec, freqs=freqs, slowness_unit=slowness_unit)
