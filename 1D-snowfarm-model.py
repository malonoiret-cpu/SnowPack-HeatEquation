# Compute temperature in the snow pack. Infinite horizontal dimensions are considered, so the snow farm can be studied in 1D.

#%%
import numpy as np
import xarray as xr
import pandas as pd
import matplotlib.pyplot as plt

from scipy.linalg import cho_factor, cho_solve

#%% Snow farm characteristics-----------------------------
H = 2.5 # Height of the snowpack
d = .4	# Thickness of the sawdust layer

df_layers = pd.DataFrame({"z_min": np.array([0, H]),
                          "z_max": np.array([H, H+d]),
						  "thickness": np.array([H, d]),
						  "k": np.array([0.4, 0.1]),			# W m-1 K-1
						  "density" : np.array([400,200]),		# kg m-3
						  "heat_capacity": np.array([2100, 1300]),	# J kg-1 K-1
						  })

# Time axis
start = "2027-01-01" ; end = "2027-11-01" ; set_dt = '1h'
time = pd.date_range(start, end, freq=set_dt)   
dt = (time[1] - time[0]).total_seconds()                       # 3600 s

hour = np.asarray(time.hour + time.minute / 60)
doy  = np.asarray(time.dayofyear) + hour / 24                  # day of year

# Boundary conditions
T_mean, A_day, A_year = 273.0, 4.0, 20.0       # K
hour_warmest, day_warmest = 15, 200            # 20 July

T_air = (T_mean
         + A_day  * np.cos(2*np.pi * (hour - hour_warmest) / 24)
         + A_year * np.cos(2*np.pi * (doy  - day_warmest)  / 365.25))

# T_ground = (T_mean
#             + A_year * np.cos(2*np.pi * (doy  - day_warmest)  / 365.25))
T_ground = (273
            + 2 * np.cos(2*np.pi * (doy  - day_warmest)  / 365.25))

# Source


def build_ds(df, time, T_air, T_ground,
             nb_el_perlayer = 10, dz_max = None):

	# Mesh ----------------------------------------------
	thickness = df.thickness.to_numpy()
	n_layers = len(thickness)

	if dz_max is not None:
		n_sub = np.maximum(1, np.ceil(thickness / dz_max)).astype(int)
	else :
		n_sub = np.broadcast_to(nb_el_perlayer, n_layers).astype(int)

	element_layer = np.repeat(np.arange(n_layers), n_sub)	# element numbering (each element holds the number of its layer)
	h = np.repeat(thickness / n_sub, n_sub)					# element height
	z_nodes = np.concatenate([[0.], np.cumsum(h)])

	ds = xr.Dataset(
		data_vars={
			"layer_thickness": ("layer", thickness, {"units" : 'm', "long_name" : "layer thickness"}),
			"layer_conductivity": ("layer", df["k"].to_numpy(), {"units" : "W m^{-1} K^{-1}", "long_name": "layer conductivity"}),
			"layer_density": ("layer", df["density"].to_numpy(), {"units" : "kg m-3", "long_name": "layer density"}),
			"layer_heat_capacity": ("layer", df["heat_capacity"].to_numpy(), {"units": "J kg-1 K-1"}),
			# "snowtype": ("layer", df["snow_type"]),
	
			"element_layer": 	("element", element_layer),
			"h": 				("element", h, {"units": "m", "long_name": "element size"}),
	
			"source": (("time", "node"), np.zeros((len(time), len(z_nodes))), {"units": "W m-3"}),
	
			"T_ground": ("time", T_ground),
			"T_air": ("time", T_air)
		},
		coords={
			"layer": 	np.arange(n_layers),
			"element": 	np.arange(len(h)),
			"node": 	np.arange(len(h)+1),
			"z":		("node", z_nodes, {"units": 'm'}),
			"time":    ("time", time),
		},
	
		attrs={
			"snow_pack_height": np.round(z_nodes[-1], 8),
			"N": len(z_nodes),
			"E": len(h),
			"dt": (time[1] - time[0]).total_seconds(),
			}
		)
	
	ds["element_k"] = ds["layer_conductivity"].isel(layer=ds["element_layer"])
	ds["element_density"] = ds["layer_density"].isel(layer=ds["element_layer"])
	ds["element_heat_capacity"] = ds["layer_heat_capacity"].isel(layer=ds["element_layer"])

	ds["element_rho_c"] = ds["element_density"] * ds["element_heat_capacity"]   # J m-3 K-1
	
	return ds


ds = build_ds(df = df_layers, time=time, T_air=T_air, T_ground=T_ground)

#%% Compute global matrices -----------------------------------------------------------------------
def assemble_mass(ds, add_rho_c_coeff = False):
	"""Returns Mg.
		- Solving stady case: coeff = h/6
		- Solving time-dep: coeff = density * specific heat capacity"""
	h = ds["h"].values
	E = ds.sizes["element"]
	N = ds.sizes["node"]
	coeff = ds.element_rho_c.values if add_rho_c_coeff else np.ones(E)

	M = np.zeros((N, N))
	Me_ref = np.array([[2, 1], [1, 2]]) / 6
	for e in range(E):
		M[e:e+2, e:e+2] += coeff[e] * h[e] * Me_ref
	return M

def assemble_stiffness(ds):
	"""Returns Kg"""
	h = ds["h"].values
	k = ds["element_k"].values
	E = ds.sizes["element"]
	N = ds.sizes["node"]
	K = np.zeros((N, N))

	Ke_ref = np.array([[1, -1], [-1, 1]])
	for e in range(E):
		K[e:e+2, e:e+2] += (k[e] / h[e]) * Ke_ref
	return K

def solve_steady(ds, Mg, Kg, u0, it=0):
	"""Solve the system and returns u"""
	s = ds.source.isel(time=it).values
	F = Mg @ s - Kg @ u0
	K_int = Kg[1:-1, 1:-1]
	F_int = F[1:-1]
	N = ds.sizes["node"]
	U_int = np.linalg.solve(K_int, F_int)
	U = np.zeros(N)
	U[1:-1] = U_int
	return U + u0

def euler_solve(ds, u0):
	M = assemble_mass(ds)
	M_rc = assemble_mass(ds, add_rho_c_coeff=True)
	K = assemble_stiffness(ds)

	t = ds.time.values
	dt = ds.attrs["dt"]            # seconds (float)
	nt = ds.sizes["time"]

	Tg = ds.T_ground.values	; Ta = ds.T_air.values	# boundary values
	U = np.zeros((nt, ds.sizes["node"]))
	U[0] = u0
	S = ds.source.values

	A = M_rc + dt*K			# Factor on the left hand side of the equ
	A_ii = A[1:-1, 1:-1]	# Interior values
	A_ib = A[1:-1][:, [0, -1]]	# First and last columns removing first and last rows
	A_cho = cho_factor(A_ii)

	for n in range(len(t)-1):
		U_b = np.array([Tg[n+1], Ta[n+1]])
		rhs = M_rc @ U[n] + dt * (M @ S[n + 1])
		U[n + 1, 1:-1] = cho_solve(A_cho, rhs[1:-1] - A_ib @ U_b)
		U[n + 1, [0, -1]] = U_b

	return U



#%% solve steady ----------------------------------------------------------------
# u0 = ds.T_air.isel(time = 0).values * np.ones(ds.sizes["node"])
z = ds.z.values ; T_a = ds.T_ground.isel(time = 0).values ; T_b = ds.T_air.isel(time = 0).values
a = z[0]
b = z[-1]
u0 = ((z-b)/(a-b))* T_a + ((z-a)/(b-a))*T_b		# Linear lifting

M = assemble_mass(ds) ; K = assemble_stiffness(ds)

U0 = solve_steady(ds, M, K, u0)

plt.plot(U0, z)



#%% solve time dependent----------------------------------------------
U = euler_solve(ds, u0)

ds["temperature"] = (("time", "node"), U, {"units": "K", "long_name": "material temperature"})


def plot_U(ds, start=None, end=None, nb_curves=5, time_list=None, ax=None, var="temperature"):
	times = pd.DatetimeIndex(ds.time.values)

	if time_list is not None:
		targets = pd.DatetimeIndex(time_list)
	elif start is None and end is None:
		targets = times[:1]
	else:
		start = times[0] if start is None else pd.Timestamp(start)
		end   = times[-1] if end is None else pd.Timestamp(end)
		targets = pd.date_range(start, end, periods=nb_curves)

	# nearest time step for each target, duplicates removed
	idx = np.unique(times.get_indexer(targets, method="nearest"))

	if ax is None:
		fig, ax = plt.subplots(figsize=(6, 6))

	z = ds.z.values
	colors = plt.cm.plasma(np.linspace(0, 0.9, len(idx)))
	for i, c in zip(idx, colors):
		ax.plot(ds[var].isel(time=i).values, z, color=c,
		        label=times[i].strftime("%Y-%m-%d %H:%M"))

	# layer interfaces
	for z_int in np.cumsum(ds.layer_thickness.values)[:-1]:
		ax.axhline(z_int, ls="--", color="k", lw=0.8, alpha=0.5)

	ax.set_xlabel("Temperature [K]")
	ax.set_ylabel("z [m]")
	ax.legend(title="Date", loc="best")
	return ax


start_plot = "2027-05-01 15:00" ; end_plot = "2027-05-02 15:00"

fig, (ax1, ax2) = plt.subplots(1,2, figsize = (14, 5))
plot_U(ds, start=start_plot, end = end_plot, ax = ax1)
ax1.set_title('Computed temperature')

period = slice(start_plot, end_plot)
ds.T_air.sel(time=period).plot(ax=ax2, label="Air")
ds.T_ground.sel(time=period).plot(ax=ax2, label="Ground")
ax2.set_title("Boundary conditions")
ax2.set_ylabel("Temperature [K]")
ax2.legend()

plt.show()
# %%
