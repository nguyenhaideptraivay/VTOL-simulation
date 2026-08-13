"""
CPU vs GPU MPPI benchmark, plus a precision comparison against the other
controllers.

Produces the figures in results/gpu/:
  01_precision_bar.png    position RMSE per controller (precision)
  02_speed_vs_samples.png ms/step vs sample count, CPU and GPU (efficiency)
  03_tracking_error.png   error over time for each controller
  04_dashboard.png        composite summary
  gpu_benchmark.json      every number in the figures

Timing note: every GPU measurement calls mppi_gpu.synchronize() before the
clock stops. CUDA launches are async; timing without it measures queueing,
not compute.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vtol_model import VTOLModel
from reference_trajectory import make_hover_hold
from simulator import run_simulation
from controllers import PIDController, LQRController, MPPIController
import mppi_gpu

COLORS = {
    'PID': '#E63946', 'LQR': '#457B9D', 'MPC': '#2A9D8F',
    'MPPI-CPU': '#E9C46A', 'MPPI-GPU': '#8E44AD',
}
SIGMA = np.array([2.5, 0.09, 0.09, 0.09])
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       '..', 'results', 'gpu')


def _traj(duration, dt):
    return make_hover_hold(position=np.array([0.0, 0.0, -5.0]), yaw=0.0,
                           duration=duration, dt=dt)


def time_per_step(controller, model, trajectory, n_calls=25):
    """Wall-clock seconds per compute() call, GPU-synchronised."""
    state = model.hover_state(position=np.array([0.3, -0.2, -5.0]))
    controller.reset()
    controller.compute(state, trajectory, 0.0, 0.02)   # warm up / JIT
    mppi_gpu.synchronize()

    t0 = time.time()
    for i in range(n_calls):
        controller.compute(state, trajectory, i*0.02, 0.02)
    mppi_gpu.synchronize()
    return (time.time() - t0) / n_calls


def run_speed_sweep(model, sample_counts, duration, dt):
    traj = _traj(duration, dt)
    out = {'K': list(sample_counts), 'cpu_ms': [], 'gpu_ms': []}
    for K in sample_counts:
        cpu = MPPIController(model, horizon=15, dt=0.05, K=K, lam=1.0, sigma=SIGMA)
        out['cpu_ms'].append(time_per_step(cpu, model, traj)*1000.0)
        if mppi_gpu.GPU_AVAILABLE:
            gpu = mppi_gpu.MPPIControllerGPU(model, horizon=15, dt=0.05, K=K,
                                             lam=1.0, sigma=SIGMA, use_gpu=True)
            out['gpu_ms'].append(time_per_step(gpu, model, traj)*1000.0)
        else:
            out['gpu_ms'].append(float('nan'))
        print('  K=%-6d cpu=%8.2f ms  gpu=%8.2f ms'
              % (K, out['cpu_ms'][-1], out['gpu_ms'][-1]))
    return out


def run_precision(model, duration, dt, K, seed):
    traj = _traj(duration, dt)
    results = {}

    def add(name, ctrl):
        np.random.seed(seed)
        log = run_simulation(model, ctrl, traj, dt=dt, controller_name=name,
                             verbose=False)
        results[name] = log
        print('  %-9s pos_RMSE=%.4f m  att_RMSE=%.3f deg  %.2f ms/step'
              % (name, log['pos_rmse'], log['att_rmse_deg'],
                 log['compute_time_per_step_mean']*1000.0))

    add('PID', PIDController(model))
    add('LQR', LQRController(model, cruise_airspeed=12.0))
    try:
        from controllers import MPCController
        add('MPC', MPCController(model, horizon=15, dt=0.05))
    except Exception as exc:
        print('  MPC skipped: %s' % exc)
    add('MPPI-CPU', MPPIController(model, horizon=15, dt=0.05, K=K, lam=1.0,
                                    sigma=SIGMA))
    if mppi_gpu.GPU_AVAILABLE:
        add('MPPI-GPU', mppi_gpu.MPPIControllerGPU(
            model, horizon=15, dt=0.05, K=K, lam=1.0, sigma=SIGMA, use_gpu=True))
    return results


def fig_precision_bar(results, path):
    names = list(results.keys())
    rmse = [results[n]['pos_rmse'] for n in names]
    att = [results[n]['att_rmse_deg'] for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, vals, title, unit in ((axes[0], rmse, 'Position Tracking Error', 'RMSE (m)'),
                                  (axes[1], att, 'Attitude Tracking Error', 'RMSE (deg)')):
        bars = ax.bar(names, vals, color=[COLORS.get(n, 'gray') for n in names],
                      edgecolor='k', linewidth=0.8)
        best = int(np.argmin(vals))
        bars[best].set_hatch('//')
        ax.set_title(title, fontweight='bold')
        ax.set_ylabel(unit)
        ax.grid(axis='y', alpha=0.3)
        ax.tick_params(axis='x', rotation=15)
        for b, v in zip(bars, vals):
            ax.text(b.get_x()+b.get_width()/2, b.get_height(),
                    ' %.4f' % v, ha='center', va='bottom', fontsize=9)
    fig.suptitle('Controller Precision (hatched = best)', fontweight='bold')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print('  Saved: %s' % path)


def fig_speed(sweep, path):
    K = sweep['K']
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(K, sweep['cpu_ms'], 'o-', color=COLORS['MPPI-CPU'],
                 lw=2, label='MPPI CPU (numpy)')
    axes[0].plot(K, sweep['gpu_ms'], 's-', color=COLORS['MPPI-GPU'],
                 lw=2, label='MPPI GPU (CuPy)')
    axes[0].set_xlabel('samples per step (K)')
    axes[0].set_ylabel('compute time (ms/step)')
    axes[0].set_title('Compute cost vs sample count', fontweight='bold')
    axes[0].set_xscale('log'); axes[0].set_yscale('log')
    axes[0].grid(True, which='both', alpha=0.3)
    axes[0].legend()

    speedup = [c/g if g and np.isfinite(g) and g > 0 else np.nan
               for c, g in zip(sweep['cpu_ms'], sweep['gpu_ms'])]
    axes[1].plot(K, speedup, 'd-', color='#2A9D8F', lw=2)
    axes[1].axhline(1.0, color='k', ls='--', lw=1, label='parity')
    axes[1].set_xlabel('samples per step (K)')
    axes[1].set_ylabel('speedup (CPU time / GPU time)')
    axes[1].set_title('GPU speedup', fontweight='bold')
    axes[1].set_xscale('log')
    axes[1].grid(True, which='both', alpha=0.3)
    axes[1].legend()
    for k, s in zip(K, speedup):
        if np.isfinite(s):
            axes[1].annotate('%.1fx' % s, (k, s), textcoords='offset points',
                             xytext=(0, 7), ha='center', fontsize=9)

    fig.suptitle('MPPI efficiency: CPU vs GPU at equal sample count',
                 fontweight='bold')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print('  Saved: %s' % path)


def fig_tracking(results, path):
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for name, log in results.items():
        c = COLORS.get(name, 'gray')
        axes[0].plot(log['t'], log['pos_error_norm'], color=c, lw=1.6, label=name)
        axes[1].plot(log['t'], log['att_error_deg'], color=c, lw=1.6)
    axes[0].set_ylabel('position error (m)')
    axes[0].set_title('Tracking error over time', fontweight='bold')
    axes[0].legend(ncol=3); axes[0].grid(True, alpha=0.3)
    axes[1].set_ylabel('attitude error (deg)')
    axes[1].set_xlabel('time (s)')
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print('  Saved: %s' % path)


def fig_dashboard(results, sweep, path, device):
    fig = plt.figure(figsize=(15, 9))
    gs = fig.add_gridspec(2, 2)

    names = list(results.keys())
    rmse = [results[n]['pos_rmse'] for n in names]
    ax = fig.add_subplot(gs[0, 0])
    ax.bar(names, rmse, color=[COLORS.get(n, 'gray') for n in names], edgecolor='k')
    ax.set_title('Position RMSE (m)'); ax.grid(axis='y', alpha=0.3)
    ax.tick_params(axis='x', rotation=15)

    ms = [results[n]['compute_time_per_step_mean']*1000.0 for n in names]
    ax = fig.add_subplot(gs[0, 1])
    ax.bar(names, ms, color=[COLORS.get(n, 'gray') for n in names], edgecolor='k')
    ax.set_yscale('log'); ax.set_title('Compute (ms/step, log)')
    ax.grid(axis='y', alpha=0.3); ax.tick_params(axis='x', rotation=15)

    ax = fig.add_subplot(gs[1, 0])
    for name, log in results.items():
        ax.plot(log['t'], log['pos_error_norm'], color=COLORS.get(name, 'gray'),
                lw=1.4, label=name)
    ax.set_title('Position error vs time'); ax.set_xlabel('t (s)')
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8, ncol=2)

    ax = fig.add_subplot(gs[1, 1])
    ax.plot(sweep['K'], sweep['cpu_ms'], 'o-', color=COLORS['MPPI-CPU'], label='CPU')
    ax.plot(sweep['K'], sweep['gpu_ms'], 's-', color=COLORS['MPPI-GPU'], label='GPU')
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_title('MPPI ms/step vs K'); ax.set_xlabel('K')
    ax.grid(True, which='both', alpha=0.3); ax.legend()

    fig.suptitle('VTOL MPPI: precision and efficiency  |  GPU: %s' % device,
                 fontweight='bold')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print('  Saved: %s' % path)


def main(argv=None):
    p = argparse.ArgumentParser(description='MPPI CPU vs GPU comparison')
    p.add_argument('--duration', type=float, default=12.0)
    p.add_argument('--dt', type=float, default=0.02)
    p.add_argument('--samples', type=int, default=6000,
                   help='K used for the precision comparison')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--sweep', type=str, default='500,1500,3000,6000,12000,24000')
    p.add_argument('--out', type=str, default=OUT_DIR)
    args = p.parse_args(argv)

    out_dir = os.path.abspath(args.out)
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)

    device = mppi_gpu.gpu_device_name() or 'CPU only (CuPy unavailable)'
    print('=' * 64)
    print('  MPPI CPU vs GPU comparison')
    print('  device: %s' % device)
    print('=' * 64)

    model = VTOLModel()

    print('\n[1] Speed sweep (GPU-synchronised timing)')
    sweep = run_speed_sweep(model, [int(s) for s in args.sweep.split(',')],
                            args.duration, args.dt)

    print('\n[2] Precision comparison (K=%d, %.0f s)' % (args.samples, args.duration))
    results = run_precision(model, args.duration, args.dt, args.samples, args.seed)

    print('\n[3] Figures')
    fig_precision_bar(results, os.path.join(out_dir, '01_precision_bar.png'))
    fig_speed(sweep, os.path.join(out_dir, '02_speed_vs_samples.png'))
    fig_tracking(results, os.path.join(out_dir, '03_tracking_error.png'))
    fig_dashboard(results, sweep, os.path.join(out_dir, '04_dashboard.png'), device)

    payload = {
        'device': device,
        'settings': {'duration_s': args.duration, 'dt': args.dt,
                     'precision_K': args.samples, 'seed': args.seed},
        'speed_sweep': sweep,
        'precision': {
            name: {
                'pos_rmse_m': float(log['pos_rmse']),
                'pos_max_error_m': float(log['pos_max_error']),
                'att_rmse_deg': float(log['att_rmse_deg']),
                'effort_combined_rms': float(log['effort_combined_rms']),
                'compute_ms_per_step': float(log['compute_time_per_step_mean']*1000.0),
            } for name, log in results.items()
        },
    }
    json_path = os.path.join(out_dir, 'gpu_benchmark.json')
    with open(json_path, 'w') as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
    print('  Saved: %s' % json_path)

    best = min(payload['precision'].items(), key=lambda kv: kv[1]['pos_rmse_m'])
    print('\nMost accurate controller: %s (%.4f m RMSE)' % (best[0], best[1]['pos_rmse_m']))
    print('Done. Artifacts in %s' % out_dir)
    return payload


if __name__ == '__main__':
    main()
