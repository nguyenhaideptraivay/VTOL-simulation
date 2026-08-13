"""
Main entry point — VTOL multi-controller trajectory tracking simulation.

Usage:
  python3 main.py [--traj circle|lemniscate|straight|waypoints|hover]
                  [--controllers pid,lqr,mpc,mppi]
                  [--animate] [--show] [--dt 0.02]
"""

import sys
import os
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from vtol_model import VTOLModel
from reference_trajectory import (
    make_circle, make_lemniscate, make_straight_line, make_waypoints, make_hover_hold,
)
from controllers import PIDController, LQRController, MPCController, MPPIController
from simulator import run_simulation
from plotting import plot_all, create_animation


def parse_args(argv=None):
    p = argparse.ArgumentParser(description='VTOL Controller Comparison Simulation')
    p.add_argument('--traj', default='lemniscate',
                   choices=['circle', 'lemniscate', 'straight', 'waypoints', 'hover'],
                   help='Reference trajectory shape')
    p.add_argument('--controllers', default='pid,lqr,mpc,mppi',
                   help='Comma-separated list: pid,lqr,mpc,mppi')
    p.add_argument('--animate', action='store_true',
                   help='Generate animation (slow — requires ffmpeg or pillow)')
    p.add_argument('--show', action='store_true',
                   help='Display plots interactively (requires display)')
    p.add_argument('--dt', type=float, default=0.02,
                   help='Simulation time step (s)')
    return p.parse_args(argv)


def build_trajectory(name, dt):
    if name == 'circle':
        return make_circle(radius=15.0, speed=10.0, altitude=20.0, dt=dt)
    elif name == 'lemniscate':
        # a=20/speed=10 needs ~24 m/s^2 centripetal accel at its tightest
        # point -- nearly double this vehicle's ~12.6 m/s^2 thrust budget,
        # so it's dynamically infeasible regardless of controller quality.
        # a=40/speed=6 stays comfortably within budget (~4.8 m/s^2).
        return make_lemniscate(a=40.0, speed=6.0, altitude=20.0, dt=dt)
    elif name == 'straight':
        return make_straight_line(length=100.0, heading=0.2, speed=10.0, altitude=20.0, dt=dt)
    elif name == 'waypoints':
        wps = [(0, 0, -20), (40, 10, -25), (80, -10, -20), (120, 0, -15)]
        return make_waypoints(wps, speed=10.0, dt=dt)
    elif name == 'hover':
        return make_hover_hold(position=[0.0, 0.0, -5.0], yaw=0.0, duration=8.0, dt=dt)
    else:
        raise ValueError(f"Unknown trajectory: {name}")


def build_controllers(names, model):
    ctrl_map = {}
    for name in names:
        n = name.strip().lower()
        if n == 'pid':
            ctrl_map['PID'] = PIDController(model)
        elif n == 'lqr':
            ctrl_map['LQR'] = LQRController(model, cruise_airspeed=12.0)
        elif n == 'mpc':
            ctrl_map['MPC'] = MPCController(model, horizon=15, dt=0.05)
        elif n == 'mppi':
            # K=400 with the constructor's default sigma (thrust std 6.0 N)
            # diverges to NaN on a hover hold: the sampling is far too coarse
            # for station-keeping and too few samples average it out. These
            # are the values validated in the benchmarks.
            ctrl_map['MPPI'] = MPPIController(
                model, horizon=15, dt=0.05, K=3000, lam=1.0,
                sigma=np.array([2.5, 0.09, 0.09, 0.09]))
        else:
            print(f"  Warning: unknown controller '{n}', skipping.")
    return ctrl_map


def main(argv=None, out_dir=None):
    args = parse_args(argv)
    dt = args.dt

    print("=" * 60)
    print("  VTOL Multi-Controller Trajectory Tracking Simulation")
    print("=" * 60)

    model = VTOLModel()

    print(f"\n[1] Building trajectory: {args.traj}")
    traj = build_trajectory(args.traj, dt)
    print(f"    Duration: {traj.t[-1]:.1f} s  |  Points: {len(traj.t)}")

    ctrl_names = args.controllers.split(',')
    print(f"\n[2] Initialising controllers: {ctrl_names}")
    controllers = build_controllers(ctrl_names, model)

    results = {}
    print(f"\n[3] Running simulations (dt={dt} s) ...")
    for name, ctrl in controllers.items():
        print(f"  Running {name} ...")
        log = run_simulation(model, ctrl, traj, dt=dt, controller_name=name, verbose=True)
        results[name] = log

    print("\n[4] Performance Summary")
    print(f"  {'Controller':<10} {'Pos RMSE (m)':>13} {'Att RMSE (deg)':>15} {'Time (s)':>10}")
    print("  " + "-" * 52)
    for name, log in results.items():
        print(f"  {name:<10} {log['pos_rmse']:>13.4f} {log['att_rmse_deg']:>15.4f}"
              f" {log['computation_time']:>10.2f}")

    if out_dir is None:
        out_dir = os.path.join(os.path.dirname(__file__), '..', 'results')
    print(f"\n[5] Generating figures ...")
    plot_all(results, traj, out_dir=out_dir)

    if args.animate:
        print("[6] Generating animation ...")
        anim_path = os.path.join(out_dir, f'animation_{args.traj}.mp4')
        create_animation(results, traj, save_path=anim_path, fps=20, speed_factor=3)

    if args.show:
        import matplotlib
        matplotlib.use('TkAgg')
        import matplotlib.pyplot as plt
        plt.show()

    print("\n[Done] All outputs saved to:", os.path.abspath(out_dir))
    return results


if __name__ == '__main__':
    main()
