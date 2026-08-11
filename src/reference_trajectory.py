"""
Reference trajectory generators for VTOL simulation.
3D analogs of the USV project's generators, plus a VTOL-only hover_hold.
Position is in NED (z negative = above ground).
"""

import numpy as np


def _angle_wrap(a):
    return (a + np.pi) % (2*np.pi) - np.pi


class Trajectory3D:
    """Container: time series of desired (x, y, z, yaw, airspeed)."""

    def __init__(self, t, x, y, z, yaw, airspeed):
        self.t = t
        self.x = x
        self.y = y
        self.z = z
        self.yaw = yaw
        self.airspeed = airspeed

    def at(self, t_query):
        """Linearly interpolate the reference at arbitrary time.
        Returns (pos (3,), yaw, airspeed)."""
        idx = np.searchsorted(self.t, t_query) - 1
        idx = np.clip(idx, 0, len(self.t) - 2)
        alpha = (t_query - self.t[idx]) / (self.t[idx+1] - self.t[idx] + 1e-12)

        def lerp(arr):
            return arr[idx] + alpha*(arr[idx+1] - arr[idx])

        pos = np.array([lerp(self.x), lerp(self.y), lerp(self.z)])
        yaw = self.yaw[idx] + alpha*_angle_wrap(self.yaw[idx+1] - self.yaw[idx])
        airspeed = lerp(self.airspeed)
        return pos, yaw, airspeed


def make_circle(radius=15.0, speed=10.0, altitude=20.0, dt=0.02):
    """Circular trajectory at constant altitude, centred on the start point."""
    omega = speed / radius
    T_full = 2*np.pi / omega
    t = np.arange(0, T_full + dt, dt)
    x = radius * np.sin(omega * t)
    y = -radius * (1 - np.cos(omega * t))
    z = np.full_like(t, -altitude)
    yaw = np.array([_angle_wrap(p) for p in omega * t])
    airspeed = np.full_like(t, speed)
    return Trajectory3D(t, x, y, z, yaw, airspeed)


def make_lemniscate(a=20.0, speed=10.0, altitude=20.0, dt=0.02):
    """Figure-8 (Bernoulli lemniscate) trajectory at constant altitude."""
    N_pts = 2000
    s = np.linspace(0, 2*np.pi, N_pts)
    xp = a * np.sin(s)
    yp = a * np.sin(s) * np.cos(s)

    dx = np.diff(xp); dy = np.diff(yp)
    ds = np.sqrt(dx**2 + dy**2)
    arc = np.concatenate([[0], np.cumsum(ds)])
    total_arc = arc[-1]
    T_full = total_arc / speed
    t = np.arange(0, T_full + dt, dt)

    arc_query = (t / T_full) * total_arc
    x_ref = np.interp(arc_query, arc, xp)
    y_ref = np.interp(arc_query, arc, yp)
    z_ref = np.full_like(t, -altitude)

    yaw_ref = np.zeros_like(t)
    for i in range(len(t)-1):
        yaw_ref[i] = np.arctan2(y_ref[i+1]-y_ref[i], x_ref[i+1]-x_ref[i])
    yaw_ref[-1] = yaw_ref[-2]

    airspeed = np.full_like(t, speed)
    return Trajectory3D(t, x_ref, y_ref, z_ref, yaw_ref, airspeed)


def make_straight_line(length=100.0, heading=0.0, speed=10.0, altitude=20.0, dt=0.02):
    """Straight-line trajectory at constant altitude."""
    T_full = length / speed
    t = np.arange(0, T_full + dt, dt)
    x = speed * np.cos(heading) * t
    y = speed * np.sin(heading) * t
    z = np.full_like(t, -altitude)
    yaw = np.full_like(t, heading)
    airspeed = np.full_like(t, speed)
    return Trajectory3D(t, x, y, z, yaw, airspeed)


def make_waypoints(wps, speed=10.0, dt=0.02):
    """Smooth trajectory through 3D waypoints (x, y, z) in NED."""
    wps = np.array(wps, dtype=float)
    segments = [np.linalg.norm(wps[i+1]-wps[i]) for i in range(len(wps)-1)]
    total = sum(segments)
    T_full = total / speed

    t_list = [0.0]
    x_list = [wps[0, 0]]
    y_list = [wps[0, 1]]
    z_list = [wps[0, 2]]
    yaw_list = [0.0]
    t_acc = 0.0

    for i in range(len(wps)-1):
        seg_len = segments[i]
        seg_t = seg_len / speed
        heading = np.arctan2(wps[i+1, 1]-wps[i, 1], wps[i+1, 0]-wps[i, 0])
        n_steps = max(int(seg_t / dt), 1)
        for k in range(1, n_steps+1):
            frac = k / n_steps
            t_list.append(t_acc + frac*seg_t)
            x_list.append(wps[i, 0] + frac*(wps[i+1, 0]-wps[i, 0]))
            y_list.append(wps[i, 1] + frac*(wps[i+1, 1]-wps[i, 1]))
            z_list.append(wps[i, 2] + frac*(wps[i+1, 2]-wps[i, 2]))
            yaw_list.append(heading)
        t_acc += seg_t

    t = np.array(t_list)
    airspeed = np.full_like(t, speed)
    return Trajectory3D(t, np.array(x_list), np.array(y_list), np.array(z_list),
                         np.array(yaw_list), airspeed)


def make_hover_hold(position=None, yaw=0.0, duration=8.0, dt=0.02):
    """Constant position/attitude, zero velocity — VTOL-only regime."""
    if position is None:
        position = np.array([0.0, 0.0, -5.0])
    t = np.arange(0, duration + dt, dt)
    x = np.full_like(t, position[0])
    y = np.full_like(t, position[1])
    z = np.full_like(t, position[2])
    yaw_arr = np.full_like(t, yaw)
    airspeed = np.zeros_like(t)
    return Trajectory3D(t, x, y, z, yaw_arr, airspeed)
