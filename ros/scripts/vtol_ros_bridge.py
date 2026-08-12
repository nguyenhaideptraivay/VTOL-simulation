#!/usr/bin/env python3
"""
Frame conversion between the simulation core and ROS.

The simulation core (`vtol_model.VTOLModel`) is NED:
  world  x=North, y=East, z=Down
  body   x=forward (thrust axis), y=right, z=down   (FRD)
Hover means body +x points up, i.e. world -z in NED.

ROS / Gazebo is ENU:
  world  x=East, y=North, z=Up
  body   x=forward, y=left, z=up                    (FLU)

Conversion is a pure basis change on the rotation matrix:
    R_enu = T_WORLD @ R_ned @ T_BODY.T

Every ROS node imports these helpers; the conversion is never duplicated.
"""

import os

import numpy as np

# NED world -> ENU world
T_WORLD = np.array([[0.0, 1.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 0.0, -1.0]])

# FRD body -> FLU body
T_BODY = np.array([[1.0, 0.0, 0.0],
                   [0.0, -1.0, 0.0],
                   [0.0, 0.0, -1.0]])


def repo_src_path():
    """Absolute path to the repo's `src/` (the simulation core).

    Resolved relative to this file so the package works from any checkout
    location: <repo>/ros/scripts/ -> <repo>/src

    Uses realpath, not abspath, on purpose. The package is exposed to catkin
    as a SYMLINK (`~/ros_ws/src/vtol_sim -> <repo>/ros`), and catkin's
    generated launcher execs the script with `__file__` set to that symlinked
    path. abspath() does not resolve symlinks, so it would walk up into
    `~/ros_ws/src/src` (nonexistent) and every node would die at import with
    `ModuleNotFoundError: No module named 'vtol_model'`. realpath() resolves
    the link back to the real repo first.
    """
    here = os.path.dirname(os.path.realpath(__file__))
    return os.path.realpath(os.path.join(here, '..', '..', 'src'))


def ned_pos_to_enu(pos_ned):
    """(north, east, down) -> (east, north, up)."""
    p = np.asarray(pos_ned, dtype=float)
    return np.array([p[1], p[0], -p[2]])


def ned_rotation_to_enu(R_ned):
    """Body->world rotation in NED/FRD to body->world rotation in ENU/FLU."""
    return T_WORLD @ np.asarray(R_ned, dtype=float) @ T_BODY.T


def ned_vel_body_to_flu(v_body):
    """Body-frame vector FRD -> FLU (flip y and z)."""
    v = np.asarray(v_body, dtype=float)
    return np.array([v[0], -v[1], -v[2]])


def ned_omega_to_flu(omega_body):
    """Body-frame angular rate FRD -> FLU (flip y and z)."""
    return ned_vel_body_to_flu(omega_body)


def _quat_from_rotation_matrix_xyzw(R):
    """Rotation matrix -> quaternion in ROS [x, y, z, w] order (Shepperd)."""
    tr = np.trace(R)
    if tr > 0.0:
        S = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * S
        x = (R[2, 1] - R[1, 2]) / S
        y = (R[0, 2] - R[2, 0]) / S
        z = (R[1, 0] - R[0, 1]) / S
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / S
        x = 0.25 * S
        y = (R[0, 1] + R[1, 0]) / S
        z = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / S
        x = (R[0, 1] + R[1, 0]) / S
        y = 0.25 * S
        z = (R[1, 2] + R[2, 1]) / S
    else:
        S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / S
        x = (R[0, 2] + R[2, 0]) / S
        y = (R[1, 2] + R[2, 1]) / S
        z = 0.25 * S
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def ned_quat_to_enu(model, q_ned_wxyz):
    """NED/FRD quaternion (model order [w,x,y,z]) -> ROS ENU/FLU [x,y,z,w].

    `model` supplies `rotation_matrix`, so the conversion always matches the
    simulation core's own quaternion convention.
    """
    R_ned = model.rotation_matrix(np.asarray(q_ned_wxyz, dtype=float))
    return _quat_from_rotation_matrix_xyzw(ned_rotation_to_enu(R_ned))
