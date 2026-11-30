"""Computing and Data Analysis course: This code aims to model the temperature in the snowpack using FEM"""
#%%
import numpy as np
import pandas as pd
import xarray as xr

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from scipy.linalg import cho_factor, cho_solve
#%% Dataset -----------------------------------
# Physical parameters
para = {"snow_type":	("fresh_snow",	"rounded_grain",	"faceted_grain", 	"melt_form",	"wind_pack"),
        "k":			(.05,			.15,				.08,				.3,				.5),			# W m-1 K-1
		"density":		(70,			250,				200,				400,			350),			# kg m-3
		"color":		("grey",		"green",			"blue",				"tomato",		"black"),
		}
paradict = pd.DataFrame(para)

def make_snowpack(para, height, nb_layers, layer_types = None, layer_thicknesses = None):
	"""Returns a DataFrame with the characteristics of the snowpack. The thicknesses of the layers are random
	If layer types and/or layer_thicknesses are not given, they are randomly chosen"""

	if layer_types is None:
		rand_choices = np.random.randint(0, len(para), nb_layers)
	else: 
		nb_layers = len(layer_types)
		rand_choices = para.set_index("snow_type").index.get_indexer(layer_types)

	layer_types = np.array([para.loc[n, "snow_type"] for n in rand_choices])
	layer_ks = np.array([para.loc[n, "k"] for n in rand_choices])
	layer_colors = np.array([para.loc[n, "color"] for n in rand_choices])
	layer_density = np.array([para.loc[n, "density"] for n in rand_choices])

	layer_thick = np.random.rand(nb_layers) if layer_thicknesses is None else np.array(layer_thicknesses)
	layer_thick = layer_thick / layer_thick.sum() * height

	df_layers = pd.DataFrame({"z_min": np.zeros(nb_layers),
                          "z_max":np.zeros(nb_layers),
                          "thickness": layer_thick,
                          "snow_type": layer_types,
                          "k": layer_ks,
                          "density": layer_density,
                          'color': layer_colors})

	z_min = 0. ; z_max = 0.		# Usefull for plots
	for i in range(nb_layers):
		z_min = z_max
		z_max = z_max + df_layers.loc[i, "thickness"]
		df_layers.loc[i, "z_min"] = z_min
		df_layers.loc[i, "z_max"] = z_max

	return df_layers


def build_ds(df, time, T_air, T_ground,
             nb_el_perlayer = 10, dz_max = None):
	"""Returns an xarray dataset containing parameters, variables and the mesh of the model
	The global domain for the mesh is defined with nb_el_perlayer element per snowlayer, so that there is no discontinuity of the physical parameters
	Inputs:	- time: pandas DateTime array
			- T_air: numpy array. Top boundary condition
			- T_ground: numpy array. Bottom boundary condition"""
	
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

	#linear lifting
	a = z_nodes[0] ; b = z_nodes[-1]
	lifting = ((z_nodes-b)/(a-b))* T_ground[0] + ((z_nodes-a)/(b-a))*T_air[0]

	ds = xr.Dataset(
		data_vars={
			"layer_thickness": ("layer", thickness, {"units" : 'm', "long_name" : "layer thickness"}),
			"layer_conductivity": ("layer", df["k"].to_numpy(), {"units" : "W m^{-1} K^{-1}", "long_name": "layer conductivity"}),
			"layer_density": ("layer", df["density"].to_numpy(), {"units" : "kg m-3", "long_name": "layer density"}),
			"snowtype": ("layer", df["snow_type"]),
	
			"element_layer": 	("element", element_layer),
			"h": 				("element", h, {"units": "m", "long_name": "element size"}),
	
			"source": (("time", "node"), np.zeros((len(time), len(z_nodes))), {"units": "W m-3"}),
			"lifting": (("node"), lifting, {"units": "K", "long_name": "Linear lifting used for steady solving"}),
	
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
			"specific_heat": 2100,
			"N": len(z_nodes),
			"E": len(h),
			"dt": (time[1] - time[0]).total_seconds(),
			}
		)
	
	ds["element_k"] = ds["layer_conductivity"].isel(layer=ds["element_layer"])
	ds["element_density"] = ds["layer_density"].isel(layer=ds["element_layer"])


	# ds["element_rho_c"] = ds["element_density"] * ds["element_heat_capacity"]   # J m-3 K-1
	
	return ds


#%% FEM Solving functions
#%% Compute global matrices -----------------------------------------------------------------------
def assemble_mass(ds, add_rho_c_coeff = False):
	"""Returns Mg.
		- Solving stady case: coeff = h/6
		- Solving time-dep: coeff = density * specific heat capacity"""
	h = ds["h"].values
	E = ds.sizes["element"]
	N = ds.sizes["node"]
	coeff = ds["element_density"].values * ds.attrs["specific_heat"] if add_rho_c_coeff else np.ones(E)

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


#%% Inputs --------------------------------------------------------------------------------------------------------------
# -----------------------------------------------------------------------------------------------------------------------

	# Snowpack:
height = 1.		; nb_layers = 5	# nb_layer is irrelevant if the layer_types or thickness are given
layer_types = ("melt_form", "rounded_grain", "faceted_grain", "wind_pack", "fresh_snow")
thicknesses = [.2, .2, .1, .2, .3]	# proportion of height
df_layers = make_snowpack(paradict, height=height, nb_layers=1, layer_types=layer_types, layer_thicknesses=thicknesses)

	# Time axis
start = "2026-01-01" ; end = "2026-03-02" ; set_dt = '1h'
time = pd.date_range(start, end, freq=set_dt)   
dt = (time[1] - time[0]).total_seconds()                       # 3600 s

hour = np.asarray(time.hour + time.minute / 60)
doy  = np.asarray(time.dayofyear) + hour / 24                  # day of year

	# Boundary conditions
T_mean, A_day, A_year = 288.0, 4.0, 20.0       # K
hour_warmest, day_warmest = 15, 200            # 20 July

T_air = (T_mean
         + A_day  * np.cos(2*np.pi * (hour - hour_warmest) / 24)
         + A_year * np.cos(2*np.pi * (doy  - day_warmest)  / 365.25))

# T_ground = (T_mean
#             + A_year * np.cos(2*np.pi * (doy  - day_warmest)  / 365.25))
T_ground = (273	# ground temperature constant
			+ 0 * np.cos(2*np.pi * (doy  - day_warmest)  / 365.25))

ds = build_ds(df = df_layers, time=time, T_air=T_air, T_ground=T_ground)

# -----------------------------------------------------------------------------------------------------------------------
# -----------------------------------------------------------------------------------------------------------------------


#%% Solve ----------------------------------------------------------------
	# Solve steady:
u0 = ds.lifting.values
M = assemble_mass(ds) ; K = assemble_stiffness(ds)
T_steady = solve_steady(ds, M, K, u0)
ds["temperature_steady"] = (("node"), T_steady, {"units": "K", "long_name": "Steady solution for the temperature profile"})

	# Solve time dependent
T_timedep = euler_solve(ds, u0)
ds["temperature"] = (("time", "node"), T_timedep, {"units": "K", "long_name": "Time dependant solution for the temperature profile"})


#%% Plot the results  -------------------------------------------------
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

def plot_snowpack(df_layers, ax = None):
	if ax is None:
		fig, ax = plt.subplots(1, 1, figsize = (7, 5))

	n_layers = len(df_layers.index)

	mid_layer = df_layers.loc[:, "z_min"] + (df_layers.loc[:, "z_max"] - df_layers.loc[:, "z_min"]) / 2
	k_line, = ax.plot(df_layers.loc[:, "k"], mid_layer, '-.', color='k', label = "Conductivity [unit]")
	ax.axhline(0, ls = '--', color='k')
	for i in range(n_layers):
		ax.axhspan(ymin=df_layers.loc[i, "z_min"], ymax=df_layers.loc[i, "z_max"], color = df_layers.loc[i, "color"], alpha = 0.5)
	ax.hlines(df_layers["z_max"], xmin = 0, xmax=1, lw = 1.5, color = 'k', alpha = 0.5)

	# Legend: 
	unique_types = df_layers.drop_duplicates(subset="snow_type")
	snow_handles = [
		Patch(facecolor=r["color"], edgecolor='k', alpha=0.5,
			label=f"{r['snow_type']} (k = {r['k']:.2f})")
		for _, r in unique_types.iterrows()
	]

	ax.legend(handles=snow_handles + [k_line],
			title="Snow type",
			loc="upper left", bbox_to_anchor=(1.02, 1),   # outside the plot
			frameon=True, framealpha=0.9)

	ax.set_ylabel("z (m)")
	ax.set_xlabel("Conductivity k [W m$^{-1}$ K$^{-1}$]")
	plt.suptitle(f"Random snowpack base ({df_layers.loc[n_layers-1, 'z_max']:.2f}m high, {n_layers} layers)")

	return ax

start_plot = "2026-02-01 00:00" ; end_plot = "2026-02-02 00:00"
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


""" Should
	- compute the analytical solution
	- make different boundary conditions settings (constant, linear, daily variation)
	- add a source term (which do not comme from energy balance)"""
# %%
plot_snowpack(df_layers)


# %%
