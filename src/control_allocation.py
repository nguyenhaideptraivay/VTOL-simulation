"""
Wrench -> actuator conversion for the VTOL tailsitter.

A desired body-frame wrench [Fx, Mx, My, Mz] is split into two independent
blocks:
  - Fx, Mz -> T_r, T_l   via the model's own thruster_allocation() (motors).
  - Mx, My -> d_r, d_l   via a linearized inversion of the model's own aero
    moment equations (Cm_delta, Cl_delta), using the CURRENT flow state
    (V, alpha from flow_state()) to freeze dynamic pressure qS for this
    control step. Elevon authority comes from prop-wash induced airflow, so
    this works even at zero airspeed in hover.
"""

import numpy as np


def allocate(model, wrench, v_body):
    """
    wrench: [Fx, Mx, My, Mz] desired body-frame force/moment.
    v_body: current body-frame velocity (3,), used to evaluate flow_state.
    Returns u = [T_r, T_l, d_r, d_l], clipped to the model's actuator limits.
    """
    Fx, Mx, My, Mz = wrench[0], wrench[1], wrench[2], wrench[3]

    T_r, T_l = model.thruster_allocation([Fx, My, Mz])
    thrust_total = T_r + T_l

    V, alpha, _beta = model.flow_state(v_body, thrust_total)
    qS = 0.5 * model.rho * V * V * model.S

    if qS < 1e-9:
        d_r = 0.0
        d_l = 0.0
    else:
        delta_sum = (My / (qS * model.c) - model.Cm0 - model.Cm_alpha * alpha) / model.Cm_delta
        delta_diff = Mx / (qS * model.b * model.Cl_delta)
        d_r = 0.5 * (delta_sum + delta_diff)
        d_l = 0.5 * (delta_sum - delta_diff)

    u = np.array([T_r, T_l, d_r, d_l])
    return model.clip_control(u)
