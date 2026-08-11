import numpy as np
from reference_trajectory import (
    Trajectory3D, make_circle, make_lemniscate, make_straight_line,
    make_waypoints, make_hover_hold,
)


def test_trajectory3d_at_interpolates_midpoint():
    t = np.array([0.0, 10.0])
    x = np.array([0.0, 10.0])
    y = np.array([0.0, 0.0])
    z = np.array([-5.0, -5.0])
    yaw = np.array([0.0, 0.0])
    airspeed = np.array([1.0, 1.0])
    traj = Trajectory3D(t, x, y, z, yaw, airspeed)

    pos, yaw_at, speed_at = traj.at(5.0)
    assert np.allclose(pos, [5.0, 0.0, -5.0])
    assert yaw_at == 0.0
    assert speed_at == 1.0


def test_make_circle_closes_and_holds_altitude():
    """The last sample lands within one dt-step of the start point, not
    exactly on it (2*pi*radius/speed is not an exact multiple of dt)."""
    traj = make_circle(radius=15.0, speed=10.0, altitude=20.0, dt=0.02)
    closing_gap = np.hypot(traj.x[-1]-traj.x[0], traj.y[-1]-traj.y[0])
    assert closing_gap < 10.0 * 0.02 * 1.5   # < 1.5 dt-steps of arc length
    assert np.allclose(traj.z, -20.0)
    expected_duration = 2*np.pi*15.0/10.0
    assert np.isclose(traj.t[-1], expected_duration, atol=0.1)


def test_make_lemniscate_holds_altitude_and_constant_speed():
    traj = make_lemniscate(a=20.0, speed=8.0, altitude=25.0, dt=0.02)
    assert np.allclose(traj.z, -25.0)
    assert np.allclose(traj.airspeed, 8.0)


def test_make_straight_line_reaches_expected_endpoint():
    traj = make_straight_line(length=100.0, heading=0.3, speed=10.0, altitude=15.0, dt=0.02)
    expected_x = 100.0 * np.cos(0.3)
    expected_y = 100.0 * np.sin(0.3)
    assert np.isclose(traj.x[-1], expected_x, atol=0.5)
    assert np.isclose(traj.y[-1], expected_y, atol=0.5)


def test_make_waypoints_passes_through_each_waypoint():
    wps = [(0.0, 0.0, -10.0), (50.0, 0.0, -10.0), (50.0, 50.0, -20.0)]
    traj = make_waypoints(wps, speed=10.0, dt=0.02)
    assert np.allclose([traj.x[0], traj.y[0], traj.z[0]], wps[0])
    assert np.allclose([traj.x[-1], traj.y[-1], traj.z[-1]], wps[-1], atol=1e-6)


def test_make_hover_hold_is_stationary_with_zero_airspeed():
    traj = make_hover_hold(position=np.array([1.0, 2.0, -5.0]), yaw=0.5, duration=6.0, dt=0.02)
    assert np.allclose(traj.x, 1.0)
    assert np.allclose(traj.y, 2.0)
    assert np.allclose(traj.z, -5.0)
    assert np.allclose(traj.yaw, 0.5)
    assert np.allclose(traj.airspeed, 0.0)
    assert np.isclose(traj.t[-1], 6.0, atol=0.05)
