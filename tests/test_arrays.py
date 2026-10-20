"""Unit tests and mathematical verification for the array physics module.

Verifies:
1. Tensor shapes and broadcasting rules (narrowband, broadband, multi-batch).
2. Phase differences across adjacent elements matching theoretical formulas.
3. Orthogonality and beam patterns peaking at steer direction.
4. PyTorch autograd differentiability matching analytical derivatives and passing gradcheck.
5. Physical array properties (aperture, min sensor distance, coordinate layout).
6. GERES seismic array slowness parameterization and absence of double-projection bug.
7. Broadband frequency scaling and angle domain consistency.
8. Robust error handling for invalid configurations.
"""

import math
import pytest
import torch
import torch.nn as nn

from src.arrays import (
    BaseArray,
    UniformLinearArray,
    PlanarArray,
    UniformCircularArray,
    GERESArray,
    GERES_CANONICAL_STATIONS,
)


class TestUniformLinearArray:
    """Test suite for UniformLinearArray (ULA)."""

    def test_initialization_defaults(self):
        """Test default parameters: d = wavelength / 2, c = 343, M = 8."""
        ula = UniformLinearArray(num_sensors=8, wavelength=2.0)
        assert ula.num_sensors == 8
        assert ula.M == 8
        assert ula.wavelength == 2.0
        assert math.isclose(ula.d, 1.0, rel_tol=1e-6)
        assert ula.positions.shape == (8, 3)

        # First element at origin by default
        assert torch.allclose(ula.positions[0], torch.zeros(3))
        # Last element at (M-1)*d along x
        expected_last = torch.tensor([7.0, 0.0, 0.0])
        assert torch.allclose(ula.positions[-1], expected_last)

    def test_aperture_and_min_distance(self):
        """Test physical aperture and min sensor distance calculations."""
        M = 10
        d = 0.5
        ula = UniformLinearArray(num_sensors=M, d=d)
        expected_aperture = (M - 1) * d
        assert math.isclose(ula.aperture.item(), expected_aperture, rel_tol=1e-5)
        assert math.isclose(ula.min_sensor_distance.item(), d, rel_tol=1e-5)

    def test_centered_origin(self):
        """Test symmetric array centered at origin."""
        ula = UniformLinearArray(num_sensors=5, d=1.0, center_origin=True)
        assert torch.allclose(ula.center, torch.zeros(3), atol=1e-6)
        expected_x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
        assert torch.allclose(ula.positions[:, 0], expected_x)

    def test_broadcasting_shapes_narrowband(self):
        """Verify tensor shapes match broadcasting rules for various input ranks."""
        M = 8
        ula = UniformLinearArray(num_sensors=M)

        # 0D (scalar tensor)
        sv_0d = ula.steering_vector(torch.tensor(0.3))
        assert sv_0d.shape == (M,)
        assert sv_0d.is_complex()

        # 1D batch of angles (B,)
        B = 32
        angles_1d = torch.linspace(-math.pi / 3, math.pi / 3, B)
        sv_1d = ula.steering_vector(angles_1d)
        assert sv_1d.shape == (B, M)

        # 2D batch of angles (B, D) e.g., multi-source DoA
        D = 3
        angles_2d = torch.randn(B, D) * (math.pi / 4)
        sv_2d = ula.steering_vector(angles_2d)
        assert sv_2d.shape == (B, D, M)

        # 3D arbitrary batch (B1, B2, B3)
        angles_3d = torch.randn(4, 5, 6)
        sv_3d = ula.steering_vector(angles_3d)
        assert sv_3d.shape == (4, 5, 6, M)

    def test_broadcasting_shapes_broadband(self):
        """Verify broadband steering vector shapes with frequency grid."""
        M = 8
        B = 16
        F = 12
        ula = UniformLinearArray(num_sensors=M, c=340.0)

        angles = torch.linspace(-math.pi / 4, math.pi / 4, B)
        freqs = torch.linspace(500.0, 2000.0, F)

        # 1D angles + 1D freqs -> (B, F, M)
        sv_bb = ula.steering_vector(angles, freqs=freqs)
        assert sv_bb.shape == (B, F, M)
        assert sv_bb.is_complex()

        # Scalar freq -> (B, M)
        sv_single_f = ula.steering_vector(angles, freqs=1000.0)
        assert sv_single_f.shape == (B, M)

    def test_broadband_frequency_scaling(self):
        """Verify that phase shifts scale linearly with frequency f."""
        M = 6
        d = 0.5
        c = 340.0
        ula = UniformLinearArray(num_sensors=M, d=d, c=c)

        psi = torch.tensor([0.3])
        f1 = 500.0
        f2 = 1000.0  # double frequency

        sv_f1 = ula.steering_vector(psi, freqs=f1)
        sv_f2 = ula.steering_vector(psi, freqs=f2)

        # Phase at sensor 1
        phi1 = -torch.angle(sv_f1[0, 1]).item()
        phi2 = -torch.angle(sv_f2[0, 1]).item()
        assert math.isclose(phi2, 2.0 * phi1, rel_tol=1e-5)

    def test_phase_difference_theoretical(self):
        """Verify phase difference across adjacent elements matches 2*pi*(d/lambda)*sin(psi)."""
        M = 6
        d = 0.5
        wavelength = 1.0
        ula = UniformLinearArray(num_sensors=M, d=d, wavelength=wavelength)

        test_angles = torch.tensor([-0.6, -0.2, 0.0, 0.35, 0.7])
        sv = ula.steering_vector(test_angles)  # (B, M)

        # a_m = exp(-j * phi_m) with phi_m = 2*pi*(d/lambda)*m*sin(psi)
        # a_m * a_{m+1}^* = exp(j * delta_phi) where delta_phi = 2*pi*(d/lambda)*sin(psi)
        for i, psi in enumerate(test_angles):
            expected_dphi = 2.0 * math.pi * (d / wavelength) * math.sin(psi.item())
            for m in range(M - 1):
                ratio = sv[i, m] * sv[i, m + 1].conj()
                measured_angle = torch.angle(ratio).item()
                diff = (measured_angle - expected_dphi + math.pi) % (2.0 * math.pi) - math.pi
                assert abs(diff) < 1e-5, f"Phase mismatch at angle {psi}: diff={diff}"

    def test_angle_domain_equivalence(self):
        """Verify broadside angle psi and azimuth angle theta equivalence: sin(psi) = cos(theta)."""
        ula = UniformLinearArray(num_sensors=8, d=0.5, wavelength=1.0)
        # When broadside psi = 30 deg, broadside is normal to array (+y).
        # In azimuth from +x, theta = 60 deg gives cos(60 deg) = sin(30 deg) = 0.5.
        psi = torch.tensor([math.pi / 6.0])
        theta = torch.tensor([math.pi / 3.0])

        sv_broadside = ula.steering_vector(psi, angle_domain="broadside")
        sv_azimuth = ula.steering_vector(theta, angle_domain="azimuth")

        assert torch.allclose(sv_broadside, sv_azimuth, atol=1e-6)

    def test_beam_pattern_peak(self):
        """Verify beam pattern peaks at the steered angle: a^H(psi_steer) a(psi_scan) <= 1."""
        ula = UniformLinearArray(num_sensors=12, d=0.5, wavelength=1.0)

        steer_angle = torch.tensor([0.25])
        sv_steer = ula.steering_vector(steer_angle)  # (1, M)

        # Exact self-steer response is identically 1.0
        self_response = ula.beam_pattern(sv_steer, sv_steer)
        assert torch.isclose(self_response, torch.tensor([1.0]), atol=1e-6)

        # Across scan grid, maximum is at steer_angle
        scan_angles = torch.linspace(-math.pi / 2, math.pi / 2, 500)
        scan_with_steer, _ = torch.sort(torch.cat([scan_angles, steer_angle]))
        sv_scan = ula.steering_vector(scan_with_steer)

        pattern = ula.beam_pattern(sv_steer, sv_scan)  # (501,)
        max_val, max_idx = pattern.max(dim=0)
        assert math.isclose(max_val.item(), 1.0, rel_tol=1e-5)
        peak_angle = scan_with_steer[max_idx].item()
        assert abs(peak_angle - 0.25) < 1e-5

    def test_differentiability_and_analytical_grad(self):
        """Verify PyTorch autograd gradients dL/d(psi) match analytical derivatives."""
        M = 8
        d = 0.5
        wavelength = 1.0
        ula = UniformLinearArray(num_sensors=M, d=d, wavelength=wavelength)

        # Double precision for exact comparison
        ula = ula.to(torch.float64)
        angles = torch.tensor([0.15, -0.35, 0.42], dtype=torch.float64, requires_grad=True)

        # Forward
        sv = ula.steering_vector(angles)  # (3, M) complex128
        # Loss function: real + imag sum
        loss = sv.real.sum() + sv.imag.sum()
        loss.backward()

        # Analytical gradient derivation:
        # a_m(psi) = exp(-j * phase_m) = cos(phase_m) - j * sin(phase_m)
        # where phase_m = 2*pi*(d/lambda)*m*sin(psi)
        # Real part: cos(phase_m), Imag part: -sin(phase_m)
        # d/d(psi) [cos(phase) - sin(phase)] = [-sin(phase) - cos(phase)] * (d phase / d psi)
        # d phase / d psi = 2*pi*(d/lambda)*m*cos(psi)
        m = ula.element_indices.to(torch.float64)
        sin_psi = torch.sin(angles.detach()).unsqueeze(1)
        cos_psi = torch.cos(angles.detach()).unsqueeze(1)
        phase = 2.0 * math.pi * (d / wavelength) * m.unsqueeze(0) * sin_psi
        dphase_dpsi = 2.0 * math.pi * (d / wavelength) * m.unsqueeze(0) * cos_psi

        d_re_im = -torch.sin(phase) - torch.cos(phase)
        analytical_grad = (d_re_im * dphase_dpsi).sum(dim=1)

        assert torch.allclose(angles.grad, analytical_grad, atol=1e-8)

    def test_autograd_gradcheck(self):
        """Verify PyTorch autograd gradcheck against finite differences."""
        ula = UniformLinearArray(num_sensors=5, d=0.5, wavelength=1.0).to(torch.float64)

        def func(angles):
            sv = ula.steering_vector(angles)
            return sv.real.sum() + sv.imag.sum()

        angles = torch.tensor([0.18, -0.25], dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(func, angles, eps=1e-6, atol=1e-5)

    def test_invalid_parameters(self):
        """Test exceptions on invalid configurations."""
        with pytest.raises(ValueError, match="at least 2 sensors"):
            UniformLinearArray(num_sensors=1)
        with pytest.raises(ValueError, match="Invalid axis"):
            UniformLinearArray(num_sensors=4, axis="w")


class TestPlanarAndCircularArray:
    """Test suite for PlanarArray and UniformCircularArray (UCA)."""

    def test_planar_array_arbitrary_2d(self):
        """Test PlanarArray constructed with custom 2D sensor coordinates."""
        # 4 sensors in a square of side 1m
        coords = torch.tensor([
            [-0.5, -0.5],
            [0.5, -0.5],
            [0.5, 0.5],
            [-0.5, 0.5]
        ])
        planar = PlanarArray(positions=coords, wavelength=1.0)
        assert planar.num_sensors == 4
        assert planar.positions.shape == (4, 3)
        assert torch.allclose(planar.positions[:, 2], torch.zeros(4))

        # Check aperture: diagonal distance is sqrt(2)
        assert math.isclose(planar.aperture.item(), math.sqrt(2.0), rel_tol=1e-5)
        # Min distance: side length is 1.0
        assert math.isclose(planar.min_sensor_distance.item(), 1.0, rel_tol=1e-5)

    def test_planar_array_with_elevation(self):
        """Test 3D DoA with azimuth and elevation angles."""
        coords = torch.randn(6, 3)
        planar = PlanarArray(positions=coords, wavelength=1.0)

        azimuth = torch.tensor([0.2, 0.8])
        elevation = torch.tensor([0.1, -0.3])

        sv = planar.steering_vector(azimuth=azimuth, elevation=elevation)
        assert sv.shape == (2, 6)
        assert sv.is_complex()

    def test_uca_geometry_and_beam_pattern(self):
        """Test UniformCircularArray geometry and beam pattern peaking."""
        M = 8
        radius = 1.0
        uca = UniformCircularArray(num_sensors=M, radius=radius, wavelength=1.0)

        # Aperture of even-M UCA is 2*R
        assert math.isclose(uca.aperture.item(), 2.0 * radius, rel_tol=1e-5)

        # Steer at azimuth 45 degrees (pi/4)
        steer_az = torch.tensor([math.pi / 4.0])
        sv_steer = uca.steering_vector(steer_az)

        # Self response is 1.0
        self_resp = uca.beam_pattern(sv_steer, sv_steer)
        assert torch.isclose(self_resp, torch.tensor([1.0]), atol=1e-6)

        scan_az = torch.linspace(0, 2.0 * math.pi, 360)
        scan_with_steer, _ = torch.sort(torch.cat([scan_az, steer_az]))
        sv_scan = uca.steering_vector(scan_with_steer)

        pattern = uca.beam_pattern(sv_steer, sv_scan)
        max_val, max_idx = pattern.max(dim=0)
        assert math.isclose(max_val.item(), 1.0, rel_tol=1e-5)
        assert abs(scan_with_steer[max_idx].item() - math.pi / 4.0) < 1e-5

    def test_uca_gradcheck(self):
        """Verify UCA differentiability via gradcheck."""
        uca = UniformCircularArray(num_sensors=6, radius=1.0, wavelength=1.0).to(torch.float64)

        def func(az):
            sv = uca.steering_vector(az)
            return sv.real.sum() + sv.imag.sum()

        az = torch.tensor([0.4, 1.8], dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(func, az, eps=1e-6, atol=1e-5)

    def test_uca_invalid_params(self):
        """Test UCA validation exceptions."""
        with pytest.raises(ValueError, match="at least 3 sensors"):
            UniformCircularArray(num_sensors=2, radius=1.0)
        with pytest.raises(ValueError, match="strictly positive"):
            UniformCircularArray(num_sensors=4, radius=-1.0)


class TestGERESArray:
    """Test suite for GERESArray seismic array geometry and slowness processing."""

    def test_canonical_25_station_properties(self):
        """Test canonical 25-station GERES array initialization and dimensions."""
        geres = GERESArray()
        assert geres.num_sensors == 25
        assert len(geres.station_names) == 25
        assert geres.station_names[0] == "GEA0"

        # Central element GEA0 should be at origin
        assert torch.allclose(geres.positions[0], torch.zeros(3))

        # Check total aperture is ~4.1 km
        assert 3900.0 < geres.aperture.item() < 4300.0
        # Min distance between adjacent sensors is ~150-250 m
        assert 140.0 < geres.min_sensor_distance.item() < 250.0

    def test_tvt23_18_station_subset(self):
        """Test TVT23 Soreq 18-station subset selection."""
        geres18 = GERESArray(stations=18)
        assert geres18.num_sensors == 18
        assert geres18.positions.shape == (18, 3)
        assert geres18.station_names == list(GERES_CANONICAL_STATIONS.keys())[:18]

    def test_custom_station_selection(self):
        """Test selecting specific ring elements by name."""
        subset = ["GEA0", "GEA1", "GEB1", "GEC1", "GED1"]
        geres_sub = GERESArray(stations=subset)
        assert geres_sub.num_sensors == 5
        assert geres_sub.station_names == subset

    def test_unknown_station_name(self):
        """Test error when requesting non-existent station."""
        with pytest.raises(KeyError, match="Station 'INVALID' not found"):
            GERESArray(stations=["GEA0", "INVALID"])

    def test_slowness_azimuth_conversions(self):
        """Test bidirectional conversion between polar (theta, u) and slowness vector."""
        azimuth = torch.tensor([0.0, math.pi / 4.0, math.pi / 2.0, math.pi])
        u_mag = torch.tensor([0.25, 0.3, 0.2, 0.35])  # s/km

        # Seismic convention: 0 is North (+y), pi/2 is East (+x)
        s_vec = GERESArray.slowness_from_azimuth_magnitude(azimuth, u_mag, convention="seismic")
        assert s_vec.shape == (4, 2)

        # When theta=0 (North): px=0, py=u
        assert torch.isclose(s_vec[0, 0], torch.tensor(0.0), atol=1e-6)
        assert torch.isclose(s_vec[0, 1], u_mag[0], atol=1e-6)

        # When theta=pi/2 (East): px=u, py=0
        assert torch.isclose(s_vec[2, 0], u_mag[2], atol=1e-6)
        assert torch.isclose(s_vec[2, 1], torch.tensor(0.0), atol=1e-6)

        # Round-trip recovery
        az_rec, u_rec = GERESArray.azimuth_magnitude_from_slowness(s_vec, convention="seismic")
        assert torch.allclose(u_rec, u_mag, atol=1e-6)
        assert torch.allclose(az_rec, azimuth, atol=1e-5)

    def test_clean_delay_computation_no_double_projection(self):
        """Verify tau_m = r_m · s is exact without the double-projection bug."""
        geres = GERESArray(stations=4)
        # Slowness of 0.2 s/km along East: px = 0.2 s/km = 0.0002 s/m, py = 0
        s = torch.tensor([[0.2, 0.0]])  # (1, 2) in s/km

        delays = geres.delays(s, slowness_unit="s/km")  # (1, 4) in seconds

        # For GEA0 at (0, 0): delay should be exactly 0
        assert torch.isclose(delays[0, 0], torch.tensor(0.0))

        # For sensor m, delay must equal x_m * 0.0002
        for m in range(4):
            expected = geres.positions[m, 0].item() * 0.0002
            assert math.isclose(delays[0, m].item(), expected, rel_tol=1e-5)

    def test_geres_steering_vector_beam_pattern(self):
        """Verify GERES steering vector and slowness beam pattern peak at true slowness."""
        geres = GERESArray()

        s_true = torch.tensor([[0.15, -0.10]])  # (1, 2) in s/km
        sv_true = geres.steering_vector(s_true)

        # Self-response is 1.0
        self_resp = geres.beam_pattern(sv_true, sv_true)
        assert torch.isclose(self_resp, torch.tensor([1.0]), atol=1e-6)

        # Grid of test slownesses that explicitly includes s_true
        px_grid = torch.linspace(-0.3, 0.3, 31)
        py_grid = torch.linspace(-0.3, 0.3, 31)
        px_mesh, py_mesh = torch.meshgrid(px_grid, py_grid, indexing="xy")
        s_mesh = torch.stack([px_mesh.flatten(), py_mesh.flatten()], dim=-1)  # (961, 2)
        s_all = torch.cat([s_mesh, s_true], dim=0)

        sv_grid = geres.steering_vector(s_all)  # (962, 25)
        pattern = geres.beam_pattern(sv_true, sv_grid)  # (962,)

        max_val, max_idx = pattern.max(dim=0)
        assert math.isclose(max_val.item(), 1.0, rel_tol=1e-5)
        best_s = s_all[max_idx]
        assert torch.allclose(best_s, s_true.squeeze(0), atol=1e-5)

    def test_geres_gradcheck(self):
        """Verify GERES slowness autograd via gradcheck."""
        geres = GERESArray(stations=6).to(torch.float64)

        def func(s):
            sv = geres.steering_vector(s)
            return sv.real.sum() + sv.imag.sum()

        s = torch.tensor([[0.1, -0.2], [-0.05, 0.15]], dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(func, s, eps=1e-6, atol=1e-5)

    def test_device_migration(self):
        """Verify .to(device/dtype) correctly moves buffers and preserves calculations."""
        geres = GERESArray(stations=8)
        assert geres.positions.dtype == torch.float32

        # Convert to double precision
        geres_double = geres.to(torch.float64)
        assert geres_double.positions.dtype == torch.float64

        s = torch.tensor([0.2, 0.1], dtype=torch.float64)
        sv = geres_double.steering_vector(s)
        assert sv.dtype == torch.complex128
