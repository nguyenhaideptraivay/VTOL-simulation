"""
Publication-quality plotting and animation for VTOL simulation results.
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.animation as animation

COLOURS = {
    'PID':  '#E63946',
    'LQR':  '#457B9D',
    'MPC':  '#2A9D8F',
    'MPPI': '#E9C46A',
}
DASHES = {'PID': (6, 2), 'LQR': (4, 2, 1, 2), 'MPC': (2, 1), 'MPPI': (1, 0)}

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'legend.fontsize': 10,
    'figure.dpi': 130,
})


def _style(name):
    return COLOURS.get(name, 'gray'), DASHES.get(name, (1, 0))


def _save(fig, save_path):
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"  Saved: {save_path}")


# -----------------------------------------------------------------------
def plot_trajectory(results, trajectory, save_path=None):
    """Top-down XY trajectory + altitude-vs-time (split view — clearer in
    print than a single 3D projection)."""
    fig, (ax_xy, ax_alt) = plt.subplots(1, 2, figsize=(14, 6))

    ax_xy.plot(trajectory.x, trajectory.y, 'k--', lw=2.0, label='Reference', zorder=10)
    ax_xy.plot(trajectory.x[0], trajectory.y[0], 'ko', ms=8, zorder=11)
    for name, log in results.items():
        c, ds = _style(name)
        ax_xy.plot(log['pos'][:, 0], log['pos'][:, 1], color=c, lw=1.8, dashes=ds,
                   label=f"{name}  (RMSE={log['pos_rmse']:.3f} m)")
    ax_xy.set_xlabel('x  (m)'); ax_xy.set_ylabel('y  (m)')
    ax_xy.set_title('Top-Down Trajectory (XY)')
    ax_xy.set_aspect('equal'); ax_xy.grid(True, alpha=0.3); ax_xy.legend(loc='best')

    ax_alt.plot(trajectory.t, -trajectory.z, 'k--', lw=2.0, label='Reference')
    for name, log in results.items():
        c, ds = _style(name)
        ax_alt.plot(log['t'], -log['pos'][:, 2], color=c, lw=1.8, dashes=ds, label=name)
    ax_alt.set_xlabel('t  (s)'); ax_alt.set_ylabel('altitude  (m)')
    ax_alt.set_title('Altitude vs Time')
    ax_alt.grid(True, alpha=0.3); ax_alt.legend(loc='best')

    fig.tight_layout()
    _save(fig, save_path)
    return fig


# -----------------------------------------------------------------------
def plot_tracking_errors(results, save_path=None):
    """Position error, attitude error, body-rate error over time."""
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    ax0, ax1, ax2 = axes

    for name, log in results.items():
        c, ds = _style(name)
        ax0.plot(log['t'], log['pos_error_norm'], color=c, lw=1.8, dashes=ds, label=name)
        ax1.plot(log['t'], log['att_error_deg'], color=c, lw=1.8, dashes=ds)
        ax2.plot(log['t'], log['rate_error_deg_s'], color=c, lw=1.8, dashes=ds)

    ax0.set_ylabel('Position Error (m)'); ax0.set_title('Tracking Performance')
    ax0.legend(loc='upper right'); ax0.grid(True, alpha=0.3)
    ax1.set_ylabel('Attitude Error (deg)'); ax1.grid(True, alpha=0.3)
    ax2.set_ylabel('Body-Rate Norm (deg/s)'); ax2.set_xlabel('Time (s)')
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    _save(fig, save_path)
    return fig


# -----------------------------------------------------------------------
def plot_control_inputs(results, save_path=None):
    """4-channel actuator commands over time."""
    labels = ['T_r (N)', 'T_l (N)', 'd_r (rad)', 'd_l (rad)']
    fig, axes = plt.subplots(4, 1, figsize=(10, 11), sharex=True)

    for name, log in results.items():
        c, ds = _style(name)
        for j, ax in enumerate(axes):
            ax.plot(log['t'][:-1], log['u'][:-1, j], color=c, lw=1.6, dashes=ds, label=name)

    for j, ax in enumerate(axes):
        ax.set_ylabel(labels[j]); ax.grid(True, alpha=0.3)
        if j == 0:
            ax.set_title('Control Inputs Comparison'); ax.legend(loc='upper right')

    axes[-1].set_xlabel('Time (s)')
    fig.tight_layout()
    _save(fig, save_path)
    return fig


# -----------------------------------------------------------------------
def plot_metrics_bar(results, save_path=None):
    """Bar chart summary: pos RMSE, max error, attitude RMSE, effort, compute time."""
    names = list(results.keys())
    pos_rmse = [results[n]['pos_rmse'] for n in names]
    pos_max = [results[n]['pos_max_error'] for n in names]
    att_rmse = [results[n]['att_rmse_deg'] for n in names]
    effort = [results[n]['effort_combined_rms'] for n in names]
    compute_t = [results[n]['compute_time_per_step_mean']*1000.0 for n in names]

    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    bar_colours = [COLOURS.get(n, 'gray') for n in names]

    panels = [
        (pos_rmse, 'Pos RMSE (m)'), (pos_max, 'Pos Max Err (m)'),
        (att_rmse, 'Att RMSE (deg)'), (effort, 'Effort RMS'),
        (compute_t, 'Compute (ms/step)'),
    ]
    for ax, (vals, title) in zip(axes, panels):
        bars = ax.bar(names, vals, color=bar_colours, edgecolor='k', linewidth=0.7)
        ax.set_title(title); ax.grid(axis='y', alpha=0.3)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()*1.02,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=8)

    fig.suptitle('Controller Performance Summary', fontweight='bold')
    fig.tight_layout()
    _save(fig, save_path)
    return fig


# -----------------------------------------------------------------------
def plot_dashboard(results, trajectory, save_path=None):
    """Composite dashboard: trajectory, tracking errors, and metrics bars
    in one figure."""
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 2)

    ax_xy = fig.add_subplot(gs[0, 0])
    ax_xy.plot(trajectory.x, trajectory.y, 'k--', lw=2.0, label='Reference')
    for name, log in results.items():
        c, ds = _style(name)
        ax_xy.plot(log['pos'][:, 0], log['pos'][:, 1], color=c, lw=1.6, dashes=ds, label=name)
    ax_xy.set_title('Trajectory (XY)'); ax_xy.set_aspect('equal')
    ax_xy.grid(True, alpha=0.3); ax_xy.legend(fontsize=8)

    ax_pos = fig.add_subplot(gs[0, 1])
    for name, log in results.items():
        c, ds = _style(name)
        ax_pos.plot(log['t'], log['pos_error_norm'], color=c, lw=1.6, dashes=ds, label=name)
    ax_pos.set_title('Position Error (m)'); ax_pos.grid(True, alpha=0.3)

    ax_att = fig.add_subplot(gs[1, 0])
    for name, log in results.items():
        c, ds = _style(name)
        ax_att.plot(log['t'], log['att_error_deg'], color=c, lw=1.6, dashes=ds)
    ax_att.set_title('Attitude Error (deg)'); ax_att.grid(True, alpha=0.3)

    ax_ctrl = fig.add_subplot(gs[1, 1])
    for name, log in results.items():
        c, ds = _style(name)
        ax_ctrl.plot(log['t'][:-1], log['u'][:-1, 0]+log['u'][:-1, 1],
                     color=c, lw=1.6, dashes=ds)
    ax_ctrl.set_title('Total Thrust (N)'); ax_ctrl.grid(True, alpha=0.3)

    ax_bar = fig.add_subplot(gs[2, :])
    names = list(results.keys())
    rmse = [results[n]['pos_rmse'] for n in names]
    bars = ax_bar.bar(names, rmse, color=[COLOURS.get(n, 'gray') for n in names],
                       edgecolor='k')
    ax_bar.set_title('Position RMSE Summary (m)'); ax_bar.grid(axis='y', alpha=0.3)

    fig.suptitle('VTOL Controller Comparison Dashboard', fontweight='bold')
    fig.tight_layout()
    _save(fig, save_path)
    return fig


# -----------------------------------------------------------------------
def create_animation(results, trajectory, save_path=None, fps=20, speed_factor=4):
    """Top-down animated XY trajectory for all controllers simultaneously."""
    fig, ax = plt.subplots(figsize=(10, 8))

    all_x = np.concatenate([log['pos'][:, 0] for log in results.values()] + [trajectory.x])
    all_y = np.concatenate([log['pos'][:, 1] for log in results.values()] + [trajectory.y])
    margin = 2.0
    ax.set_xlim(all_x.min()-margin, all_x.max()+margin)
    ax.set_ylim(all_y.min()-margin, all_y.max()+margin)
    ax.set_aspect('equal'); ax.grid(True, alpha=0.25)
    ax.set_xlabel('x  (m)'); ax.set_ylabel('y  (m)')
    ax.set_title('VTOL Trajectory Tracking Animation (top-down)')

    ax.plot(trajectory.x, trajectory.y, 'k--', lw=1.5, alpha=0.5, label='Reference')

    names = list(results.keys())
    trails, markers = {}, {}
    for name in names:
        c = COLOURS.get(name, 'gray')
        trail_line, = ax.plot([], [], color=c, lw=1.6, alpha=0.8)
        trails[name] = trail_line
        marker, = ax.plot([], [], 'o', color=c, ms=8)
        markers[name] = marker

    patches = [mpatches.Patch(color=COLOURS.get(n, 'gray'), label=n) for n in names]
    ax.legend(handles=patches, loc='upper left', fontsize=9)

    time_text = ax.text(0.02, 0.96, '', transform=ax.transAxes, fontsize=10,
                        verticalalignment='top',
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

    n_frames_max = max(len(log['t']) for log in results.values())
    step = max(1, speed_factor)

    def init():
        for name in names:
            trails[name].set_data([], [])
        return list(trails.values())

    def update(frame):
        idx = frame * step
        for name in names:
            log = results[name]
            i = min(idx, len(log['t'])-1)
            trails[name].set_data(log['pos'][:i+1, 0], log['pos'][:i+1, 1])
            markers[name].set_data([log['pos'][i, 0]], [log['pos'][i, 1]])
        t_now = results[names[0]]['t'][min(idx, len(results[names[0]]['t'])-1)]
        time_text.set_text(f't = {t_now:.1f} s')
        return list(trails.values()) + list(markers.values()) + [time_text]

    n_frames = max(1, n_frames_max // step)
    ani = animation.FuncAnimation(fig, update, frames=n_frames, init_func=init,
                                  interval=1000/fps, blit=False)

    if save_path:
        try:
            writer = animation.FFMpegWriter(fps=fps, bitrate=1200)
            ani.save(save_path, writer=writer)
            print(f"  Saved animation: {save_path}")
        except Exception:
            gif_path = save_path.replace('.mp4', '.gif')
            try:
                ani.save(gif_path, writer='pillow', fps=fps)
                print(f"  Saved GIF animation: {gif_path}")
            except Exception as e:
                print(f"  Animation save failed: {e}. Skipping.")
    return ani, fig


# -----------------------------------------------------------------------
def plot_all(results, trajectory, out_dir='results'):
    """Save the full publication figure set."""
    os.makedirs(out_dir, exist_ok=True)
    print(f"\n--- Saving figures to '{out_dir}/' ---")
    plot_trajectory(results, trajectory, os.path.join(out_dir, '01_trajectory.png'))
    plot_tracking_errors(results, os.path.join(out_dir, '02_tracking_errors.png'))
    plot_control_inputs(results, os.path.join(out_dir, '03_control_inputs.png'))
    plot_metrics_bar(results, os.path.join(out_dir, '04_metrics_bar.png'))
    plot_dashboard(results, trajectory, os.path.join(out_dir, '05_dashboard.png'))
    print("--- All figures saved ---\n")
