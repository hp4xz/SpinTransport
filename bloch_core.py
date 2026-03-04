


import numpy as np
import pandas as pd
import re
from scipy.interpolate import RegularGridInterpolator as RGI
from scipy.integrate import solve_ivp
from rf_solenoid import make_rf_B_solenoid_fn


# ---- Physical constants & defaults (same as GUI) ----
GAMMA_NEUTRON = 1.83247174e8  # rad s^-1 T^-1
PLANCK_H = 6.626e-34          # J*s
M_NEUTRON = 1.675e-27         # kg

# ---------------------- I/O & GRID ----------------------
def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    # strip, collapse multi-spaces in column names
    cols = []
    for c in df.columns:
        c2 = re.sub(r'\s+', ' ', str(c).strip())
        # unify variants
        if c2 in ('Bx','B x'): c2 = 'B x'
        elif c2 in ('By','B y'): c2 = 'B y'
        elif c2 in ('Bz','B z'): c2 = 'B z'
        elif c2.upper() == 'X': c2 = 'X'
        elif c2.upper() == 'Y': c2 = 'Y'
        elif c2.upper() == 'Z': c2 = 'Z'
        cols.append(c2)
    df.columns = cols
    return df

def _try_read_field_table(txt_path):
    try:
        ds = pd.read_csv(txt_path, sep=r'\s{2,}', engine='python')
        ds = _normalize_columns(ds)
        if all(k in ds.columns for k in ('X','Y','Z','B x','B y','B z')):
            return ds
    except Exception:
        pass
    # Fallback: generic whitespace (may split 'B x' -> 'B','x' in bad files)
    ds = pd.read_csv(txt_path, sep=r'\s+', engine='python')
    ds = _normalize_columns(ds)
    # If we somehow got separate columns like 'B' and 'x', attempt to stitch (rare).
    if 'B z' not in ds.columns and 'Bz' in ds.columns:
        ds = ds.rename(columns={'Bz':'B z'})
    if 'B y' not in ds.columns and 'By' in ds.columns:
        ds = ds.rename(columns={'By':'B y'})
    if 'B x' not in ds.columns and 'Bx' in ds.columns:
        ds = ds.rename(columns={'Bx':'B x'})
    return ds

def load_field_table(txt_path):
    """
    Load a field table robustly.
    Accepts either header style ('B x' or 'Bx') and both GUI-style (2+ spaces) and generic whitespace files.
    Returns dict with x,y,z unique axes and 3D B arrays.
    """
    ds = _try_read_field_table(txt_path)
    ds = ds.sort_values(by=['X', 'Y', 'Z'])

    required = ['X','Y','Z','B x','B y','B z']
    missing = [k for k in required if k not in ds.columns]
    if missing:
        raise KeyError(f"Required column(s) missing: {missing}. Found: {list(ds.columns)}")

    x = ds['X'].values
    y = ds['Y'].values
    z = ds['Z'].values
    Bx = ds['B x'].values
    By = ds['B y'].values
    Bz = ds['B z'].values

    ux = np.unique(x); uy = np.unique(y); uz = np.unique(z)
    nx, ny, nz = len(ux), len(uy), len(uz)

    try:
        Bx_3d = Bx.reshape(nx, ny, nz)
        By_3d = By.reshape(nx, ny, nz)
        Bz_3d = Bz.reshape(nx, ny, nz)
    except ValueError as e:
        raise ValueError(f"Grid reshape failed. Ensure regular grid ordering in X,Y,Z. Details: {e}")

    return {
        'x': x, 'y': y, 'z': z,
        'ux': ux, 'uy': uy, 'uz': uz,
        'Bx_3d': Bx_3d, 'By_3d': By_3d, 'Bz_3d': Bz_3d
    }

def build_interpolators(field_grid, b_multiply=1.0):
    ux, uy, uz = field_grid['ux'], field_grid['uy'], field_grid['uz']

    Bx_3d = field_grid['Bx_3d'] * b_multiply
    By_3d = field_grid['By_3d'] * b_multiply
    Bz_3d = field_grid['Bz_3d'] * b_multiply

    Bx_interp = RGI((ux, uy, uz), Bx_3d, bounds_error=False, fill_value=0.0)
    By_interp = RGI((ux, uy, uz), By_3d, bounds_error=False, fill_value=0.0)
    Bz_interp = RGI((ux, uy, uz), Bz_3d, bounds_error=False, fill_value=0.0)

    return {
        'Bx_interp': Bx_interp,
        'By_interp': By_interp,
        'Bz_interp': Bz_interp,
        'Bx_3d': Bx_3d, 'By_3d': By_3d, 'Bz_3d': Bz_3d,
        'ux': ux, 'uy': uy, 'uz': uz
    }

# ---------------------- KINEMATICS ----------------------
def velocity_from_wavelength_angstrom(w_angstrom):
    wavelength = w_angstrom * 1e-10  # m
    v_m_per_s = PLANCK_H / (wavelength * M_NEUTRON)
    return v_m_per_s * 100.0  # cm/s

def flight_time_from_distance_and_wavelength_cm(distance_cm, w_angstrom):
    v_cm_s = velocity_from_wavelength_angstrom(w_angstrom)
    return distance_cm / v_cm_s

def velocity_components_from_endpoints(r0, rf, tof_s):
    dx, dy, dz = rf[0]-r0[0], rf[1]-r0[1], rf[2]-r0[2]
    if tof_s <= 0:
        raise ValueError("Time-of-flight must be positive.")
    return np.array([dx/tof_s, dy/tof_s, dz/tof_s])

# ---------------------- RF REGION ----------------------
# --- RF REGION ---
def make_effective_field_fn(interps, rf_params):
    """
    rf_params keys:
      start [cm], length [cm], amplitude=B1 [T], omega [rad/s],
      polarization: 'linear' (default) or 'circular'

    New:
      model: 'solenoid' to use rf_solenoid.py, otherwise fallback to legacy uniform RF.
      end [cm] (optional): if provided, coil end (physical). Otherwise end=start+length.
      coil_radius_cm, coil_turns, coil_axis, coil_center_xy_cm, coil_center_xyz_cm, coil_slices, rf_eps_T
    """
    Bx_i, By_i, Bz_i = interps['Bx_interp'], interps['By_interp'], interps['Bz_interp']

    model = (rf_params.get("model", "") or "").lower()

    def get_field(r):
        return np.array([float(Bx_i(r)), float(By_i(r)), float(Bz_i(r))])

    # --- New realistic option: finite solenoid, always-on drive ---
    if model == "solenoid":
        rf_B = make_rf_B_solenoid_fn(rf_params)

        def get_effective_B(r, t):
            B = get_field(r)
            B += rf_B(r, t)
            return B

        return get_effective_B

    # --- Fallback: your existing uniform/gated RF behavior (unchanged) ---
    start = float(rf_params.get('start', 0.0))
    length = float(rf_params.get('length', 0.0))
    B1 = float(rf_params.get('amplitude', 0.0))
    omega = float(rf_params.get('omega', 0.0))
    pol = (rf_params.get('polarization', 'linear') or 'linear').lower()

    z0, z1 = start, start + length

    def get_effective_B(r, t):
        B = get_field(r)
        if not (B1 and omega):
            return B
        z_pos = r[2]
        if z0 <= z_pos <= z1:
            if pol == 'circular':
                B[0] += B1*np.sin(omega*t)   # x
                B[2] += B1*np.cos(omega*t)   # z
            else:
                B[2] += B1*np.cos(omega*t)
        return B

    return get_effective_B



# ---------------------- BLOCH SOLVER ----------------------
def solve_bloch(P0, r0, v, max_t, interps, rf_params=None, gamma=GAMMA_NEUTRON, steps=100000):
    if rf_params is None:
        rf_params = {'start':0.0, 'length':0.0, 'amplitude':0.0, 'omega':0.0}

    get_Beff = make_effective_field_fn(interps, rf_params)

    def bloch_rhs(t, P):
        r_t = r0 + v * t
        B = get_Beff(r_t, t)
        return gamma * np.cross(P, B)

    t_span = (0.0, float(max_t))
    steps = int(steps)
    steps = max(10, steps)
    t_eval = np.linspace(t_span[0], t_span[1], steps)
    sol = solve_ivp(lambda t, P: bloch_rhs(t, P), t_span, P0, t_eval=t_eval)

    out = {
        'time': sol.t,
        'Px': sol.y[0], 'Py': sol.y[1], 'Pz': sol.y[2],
        'P0': np.array(P0, dtype=float),
        'r0': np.array(r0, dtype=float),
        'v': np.array(v, dtype=float),
        'max_t': float(max_t),
    }
    out.update({
        'Bx_3d': interps['Bx_3d'],
        'By_3d': interps['By_3d'],
        'Bz_3d': interps['Bz_3d'],
        'ux': interps['ux'], 'uy': interps['uy'], 'uz': interps['uz'],
    })
    return out

def sample_at_time(solution, t_value):
    max_t = solution['max_t']
    if t_value >= max_t:
        raise ValueError("Time too large")

    Px, Py, Pz = solution['Px'], solution['Py'], solution['Pz']
    time = solution['time']
    r0 = solution['r0']
    v  = solution['v']

    step_index = int((t_value / max_t) * len(Px))
    step_index = min(step_index, len(Px)-1)

    P_at_t = np.array([Px[step_index], Py[step_index], Pz[step_index]], dtype=float)
    r_at_t = r0 + v * t_value
    return {'P_at_t': P_at_t, 'r_at_t': r_at_t}

def summarize_initial_final(solution):
    P0 = solution['P0']
    r0 = solution['r0']
    v  = solution['v']
    max_t = solution['max_t']

    Px, Py, Pz = solution['Px'], solution['Py'], solution['Pz']

    r_final = r0 + v * max_t
    P_final = np.array([Px[-1], Py[-1], Pz[-1]], dtype=float)
    diff = P_final - P0
    avgs = np.array([np.mean(Px), np.mean(Py), np.mean(Pz)], dtype=float)

    return {
        'initial_position': r0, 'final_position': r_final,
        'initial_polarization': P0, 'final_polarization': P_final,
        'difference': diff, 'averages': avgs
    }

# ---------------------- SUGGESTIONS ----------------------
def suggest_rf_from_field_first_point(field_grid, gamma=GAMMA_NEUTRON):
    Bx0 = field_grid['Bx_3d'][0,0,0]
    By0 = field_grid['By_3d'][0,0,0]
    Bz0 = field_grid['Bz_3d'][0,0,0]
    triplet = np.array([Bx0, By0, Bz0])
    idx = np.argmax(np.abs(triplet))
    winner = triplet[idx]
    omega = gamma * winner
    B1 = winner / 10.0
    return {'omega': float(omega), 'B1': float(B1)}

# ---------------------- UTIL ----------------------
def linear_field_along_z_txt(path, z0=0.0, z1=50.0, n=100, Bx=0.0, By0=0.015, By1=0.005, Bz=0.0, x0=0.0, y0=0.0):
    """
    Generate a GUI-compatible field table:
    - Two-space-delimited columns
    - Header exactly: "X␠␠Y␠␠Z␠␠B x␠␠B y␠␠B z"
    Units: cm for X,Y,Z; Tesla for B.
    """
    Z = np.linspace(z0, z1, n)
    By = np.linspace(By0, By1, n)
    X = np.full_like(Z, x0, dtype=float)
    Y = np.full_like(Z, y0, dtype=float)
    Bx_arr = np.full_like(Z, Bx, dtype=float)
    Bz_arr = np.full_like(Z, Bz, dtype=float)

    with open(path, 'w') as f:
        f.write("X  Y  Z  B x  B y  B z\n")
        for i in range(n):
            f.write(f"{X[i]:.6f}  {Y[i]:.6f}  {Z[i]:.6f}  {Bx_arr[i]:.9g}  {By[i]:.9g}  {Bz_arr[i]:.9g}\n")
    return path

#----------------------EXTRA-----------------------------
def suggest_rf_simple_adiabatic(field_grid, v_cm_s, A_target=10.0,
                                gamma=GAMMA_NEUTRON, B0_target_T=None,
                                axis='y', i_idx=0, j_idx=0):
    Bx = field_grid['Bx_3d']
    By = field_grid['By_3d']
    Bz = field_grid['Bz_3d']
    uz = field_grid['uz']

    nx, ny, nz = Bx.shape
    if B0_target_T is None:
        k_mid = nz // 2
        if axis == 'x':
            B0_T = Bx[i_idx, j_idx, k_mid]
        elif axis == 'y':
            B0_T = By[i_idx, j_idx, k_mid]
        else:
            B0_T = Bz[i_idx, j_idx, k_mid]
        k_idx = k_mid
    else:
        if axis == 'x':
            line = Bx[i_idx, j_idx, :]
        elif axis == 'y':
            line = By[i_idx, j_idx, :]
        else:
            line = Bz[i_idx, j_idx, :]
        k_idx = int(np.argmin(np.abs(line - B0_target_T)))
        B0_T = B0_target_T

    nz = Bx.shape[2]
    if 0 < k_idx < nz - 1:
        z_prev = uz[k_idx - 1]
        z_next = uz[k_idx + 1]
        if axis == 'x':
            B_prev = Bx[i_idx, j_idx, k_idx - 1]
            B_next = Bx[i_idx, j_idx, k_idx + 1]
        elif axis == 'y':
            B_prev = By[i_idx, j_idx, k_idx - 1]
            B_next = By[i_idx, j_idx, k_idx + 1]
        else:
            B_prev = Bz[i_idx, j_idx, k_idx - 1]
            B_next = Bz[i_idx, j_idx, k_idx + 1]
    elif k_idx == 0:
        z_prev = uz[0]
        z_next = uz[1]
        if axis == 'x':
            B_prev = Bx[i_idx, j_idx, 0]
            B_next = Bx[i_idx, j_idx, 1]
        elif axis == 'y':
            B_prev = By[i_idx, j_idx, 0]
            B_next = By[i_idx, j_idx, 1]
        else:
            B_prev = Bz[i_idx, j_idx, 0]
            B_next = Bz[i_idx, j_idx, 1]
    else:
        z_prev = uz[nz - 2]
        z_next = uz[nz - 1]
        if axis == 'x':
            B_prev = Bx[i_idx, j_idx, nz - 2]
            B_next = Bx[i_idx, j_idx, nz - 1]
        elif axis == 'y':
            B_prev = By[i_idx, j_idx, nz - 2]
            B_next = By[i_idx, j_idx, nz - 1]
        else:
            B_prev = Bz[i_idx, j_idx, nz - 2]
            B_next = Bz[i_idx, j_idx, nz - 1]

    dz_cm = float(z_next - z_prev)
    gradB_T_per_cm = (B_next - B_prev) / dz_cm

    dDelta_dt = gamma * v_cm_s * gradB_T_per_cm
    B1_T = np.sqrt(A_target * abs(dDelta_dt) / (gamma**2))
    omega = gamma * B0_target_T if B0_target_T is not None else gamma * B0_T

    return {'omega': float(omega), 'B1': float(B1_T)}



def choose_A_target(field_grid, v_cm_s, P_target=0.99, eps=0.2,
                    gamma=GAMMA_NEUTRON, B0_target_T=None):
    Bx = field_grid['Bx_3d']
    By = field_grid['By_3d']
    Bz = field_grid['Bz_3d']
    uz = field_grid['uz']

    nx, ny, nz = Bx.shape
    i_mid, j_mid, k_mid = nx//2, ny//2, nz//2

    triplet_mid = np.array([
        Bx[i_mid, j_mid, k_mid],
        By[i_mid, j_mid, k_mid],
        Bz[i_mid, j_mid, k_mid]
    ], dtype=float)
    idx = int(np.argmax(np.abs(triplet_mid)))

    if B0_target_T is None:
        k_idx = k_mid
        if idx == 0:
            B0_T = Bx[i_mid, j_mid, k_idx]
        elif idx == 1:
            B0_T = By[i_mid, j_mid, k_idx]
        else:
            B0_T = Bz[i_mid, j_mid, k_idx]
    else:
        if idx == 0:
            line = Bx[i_mid, j_mid, :]
        elif idx == 1:
            line = By[i_mid, j_mid, :]
        else:
            line = Bz[i_mid, j_mid, :]
        k_idx = int(np.argmin(np.abs(line - B0_target_T)))
        B0_T = float(line[k_idx])

    z_prev, z_next = uz[k_idx-1], uz[k_idx+1]
    if idx == 0:
        B_prev = Bx[i_mid, j_mid, k_idx-1]
        B_next = Bx[i_mid, j_mid, k_idx+1]
    elif idx == 1:
        B_prev = By[i_mid, j_mid, k_idx-1]
        B_next = By[i_mid, j_mid, k_idx+1]
    else:
        B_prev = Bz[i_mid, j_mid, k_idx-1]
        B_next = Bz[i_mid, j_mid, k_idx+1]

    dz_cm = float(z_next - z_prev)
    gradB_T_per_cm = (B_next - B_prev) / dz_cm

    A_min = -np.log(1.0 - P_target)
    A_max = eps**2 * gamma * B0_T**2 / (v_cm_s * abs(gradB_T_per_cm))

    A_target = np.sqrt(A_min * A_max)
    A_target = float(np.clip(A_target, A_min, A_max))

    return A_target

from tqdm import tqdm

def flip_eff(solution, tail_frac=0.9):
    Py = solution['Py']
    N  = len(Py)
    tail = Py[int(tail_frac * N):]
    Py_mean = np.mean(tail)
    Py_std  = np.std(tail)
    eff = (1.0 - Py_mean) / 2.0
    return eff, Py_mean, Py_std


def optimize_rf_frequency(P0, r0, v, max_t, interps,
                          start_cm, length_cm,
                          A_target, B0_target_T,
                          tail_frac=0.9,
                          steps=2000,
                          rel_scan=0.01,
                          n_scan=41):
    v_cm_s = float(np.linalg.norm(v))

    rf_guess = suggest_rf_simple_adiabatic(
        interps,
        v_cm_s,
        A_target=A_target,
        B0_target_T=B0_target_T
    )

    omega0 = rf_guess['omega']
    B1_T   = rf_guess['B1']

    scan = omega0 * (1.0 + np.linspace(-rel_scan, rel_scan, n_scan))

    best = {
        'eff': -np.inf,
        'omega': None,
        'Py_mean': None,
        'Py_std': None,
        'solution': None,
        'rf_params': None,
        'rf_guess': rf_guess,
    }

    results = []

    for om in tqdm(scan, desc="Optimizing RF frequency"):
        rf_params = {
            'start': start_cm,
            'length': length_cm,
            'amplitude': B1_T,
            'omega': om,
            'polarization': 'linear',
        }

        sol = solve_bloch(P0, r0, v, max_t, interps,
                          rf_params=rf_params, steps=steps)

        eff, Py_mean, Py_std = flip_eff(sol, tail_frac=tail_frac)

        results.append({
            'omega': float(om),
            'eff': float(eff),
            'Py_mean': float(Py_mean),
            'Py_std': float(Py_std),
        })

        if eff > best['eff']:
            best.update({
                'eff': eff,
                'omega': om,
                'Py_mean': Py_mean,
                'Py_std': Py_std,
                'solution': sol,
                'rf_params': rf_params,
            })

    return best, results


def optimize_A_target(P0, r0, v, max_t, interps,
                      start_cm, length_cm,
                      B0_target_T,
                      A_start,
                      A_end,
                      tail_frac=0.9,
                      steps=2000,
                      n_scan=21,
                      gamma=GAMMA_NEUTRON,
                      axis='y',
                      i_idx=0,
                      j_idx=0):
    v_cm_s = float(np.linalg.norm(v))

    A_values = np.linspace(A_start, A_end, n_scan)
    A_values = A_values[A_values > 0.0]

    best = {
        'eff': -np.inf,
        'A_target': None,
        'omega': None,
        'B1_T': None,
        'Py_mean': None,
        'Py_std': None,
        'solution': None,
        'rf_params': None,
    }

    results = []

    for A in tqdm(A_values, desc="Optimizing A_target"):
        rf_sug = suggest_rf_simple_adiabatic(
            interps,
            v_cm_s=v_cm_s,
            A_target=A,
            gamma=gamma,
            B0_target_T=B0_target_T,
            axis=axis,
            i_idx=i_idx,
            j_idx=j_idx,
        )

        rf_params = {
            'start': start_cm,
            'length': length_cm,
            'amplitude': rf_sug['B1'],
            'omega': rf_sug['omega'],
            'polarization': 'linear',
        }

        sol = solve_bloch(P0, r0, v, max_t, interps,
                          rf_params=rf_params, steps=steps)

        eff, Py_mean, Py_std = flip_eff(sol, tail_frac=tail_frac)

        results.append({
            'A_target': float(A),
            'omega': float(rf_sug['omega']),
            'B1_T': float(rf_sug['B1']),
            'eff': float(eff),
            'Py_mean': float(Py_mean),
            'Py_std': float(Py_std),
        })

        if eff > best['eff']:
            best.update({
                'eff': eff,
                'A_target': float(A),
                'omega': float(rf_sug['omega']),
                'B1_T': float(rf_sug['B1']),
                'Py_mean': float(Py_mean),
                'Py_std': float(Py_std),
                'solution': sol,
                'rf_params': rf_params,
            })

    return best, results



#PARALLELIZED

import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from tqdm import tqdm

def _eval_single_A_worker(args):
    (
        A,
        v_cm_s,
        P0, r0, v,
        max_t,
        interps,
        start_cm,
        length_cm,
        B0_target_T,
        gamma,
        axis,
        i_idx,
        j_idx,
        steps,
        tail_frac,
        rf_extra,
    ) = args

    rf_sug = suggest_rf_simple_adiabatic(
        interps,
        v_cm_s=v_cm_s,
        A_target=A,
        gamma=gamma,
        B0_target_T=B0_target_T,
        axis=axis,
        i_idx=i_idx,
        j_idx=j_idx,
    )

    rf_params = {
        'start': float(start_cm),
        'length': float(length_cm),
        'end': float(start_cm) + float(length_cm),   # <<< ADD THIS
        'amplitude': float(rf_sug['B1']),
        'omega': float(rf_sug['omega']),
        'polarization': 'linear',
    }

    if rf_extra:
        rf_params.update(rf_extra)

    sol = solve_bloch(P0, r0, v, max_t, interps,
                      rf_params=rf_params, steps=steps)

    eff, Py_mean, Py_std = flip_eff(sol, tail_frac=tail_frac)

    return {
        'A_target': float(A),
        'omega': float(rf_sug['omega']),
        'B1_T': float(rf_sug['B1']),
        'eff': float(eff),
        'Py_mean': float(Py_mean),
        'Py_std': float(Py_std),
    }


def optimize_A_target_p(P0, r0, v, max_t, interps,
                        start_cm, length_cm,
                        B0_target_T,
                        A_start,
                        A_end,
                        tail_frac=0.9,
                        steps=2000,
                        n_scan=21,
                        gamma=GAMMA_NEUTRON,
                        axis='y',
                        i_idx=0,
                        j_idx=0,
                        rf_model="uniform",
                        rf_solenoid_params=None):
    rf_model = (rf_model or "uniform").lower()
    rf_extra = {}

    if rf_model == "solenoid":
        if rf_solenoid_params is None:
            raise ValueError("rf_solenoid_params must be provided when rf_model='solenoid'.")
        rf_extra = {"model": "solenoid"}
        rf_extra.update(rf_solenoid_params)

    v_cm_s = float(np.linalg.norm(v))

    A_values = np.linspace(A_start, A_end, n_scan)
    A_values = A_values[A_values > 0.0]

    best = {
        'eff': -np.inf,
        'A_target': None,
        'omega': None,
        'B1_T': None,
        'Py_mean': None,
        'Py_std': None,
        'solution': None,
        'rf_params': None,
    }

    results = []

    if len(A_values) == 0:
        return best, results

    # Build argument tuples for each worker
    worker_args = [
        (
            float(A),
            v_cm_s,
            P0, r0, v,
            max_t,
            interps,
            start_cm,
            length_cm,
            B0_target_T,
            gamma,
            axis,
            i_idx,
            j_idx,
            steps,
            tail_frac,
            rf_extra,
        )
        for A in A_values
    ]

    max_workers = min(len(worker_args), os.cpu_count() or 1)

    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(_eval_single_A_worker, args) for args in worker_args]

        for fut in tqdm(as_completed(futures),
                        total=len(futures),
                        desc="Optimizing A_target (parallel)"):
            rec = fut.result()
            results.append(rec)

    # Keep results sorted by A_target (nice for plotting / debugging)
    results.sort(key=lambda r: r['A_target'])

    # Find best record by efficiency
    best_rec = max(results, key=lambda r: r['eff'])

    A_best = best_rec['A_target']
    rf_sug = suggest_rf_simple_adiabatic(
        interps,
        v_cm_s=v_cm_s,
        A_target=A_best,
        gamma=gamma,
        B0_target_T=B0_target_T,
        axis=axis,
        i_idx=i_idx,
        j_idx=j_idx,
    )

    rf_params = {
        'start': float(start_cm),
        'length': float(length_cm),
        'end': float(start_cm) + float(length_cm),   # <<< ADD THIS
        'amplitude': float(rf_sug['B1']),
        'omega': float(rf_sug['omega']),
        'polarization': 'linear',
    }

    # Apply solenoid (or any future) RF extra parameters consistently in parent process too
    if rf_extra:
        rf_params.update(rf_extra)

    # Recompute solution for best A in the parent process
    sol = solve_bloch(P0, r0, v, max_t, interps,
                      rf_params=rf_params, steps=steps)
    eff, Py_mean, Py_std = flip_eff(sol, tail_frac=tail_frac)

    best.update({
        'eff': float(eff),
        'A_target': float(A_best),
        'omega': float(rf_sug['omega']),
        'B1_T': float(rf_sug['B1']),
        'Py_mean': float(Py_mean),
        'Py_std': float(Py_std),
        'solution': sol,
        'rf_params': rf_params,
    })

    return best, results
