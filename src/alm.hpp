#pragma once

// fork extension, not in upstream FluidX3D: actuator line model for wind turbines

#include "defines.hpp"
#ifdef ALM
#include "opencl.hpp"

class LBM;
class LBM_Domain;

class ALM_Domain {
public:
	Memory<int> sample_base;
	Memory<float> samples;
	Memory<float> force_data;
	Memory<int> force_cell;
	Kernel kernel_alm_sample;
	Kernel kernel_alm_spread;
	int x0=0, y0=0, z0=0, x1=0, y1=0, z1=0;

	ALM_Domain(LBM_Domain* lbm_domain, const uint sample_N, const uint force_N, const vector<int>& box);
};

class ALM_Airfoil {
public:
	string file = "";
	vector<double> alpha, cl, cd;

	ALM_Airfoil() {}
	ALM_Airfoil(const string& file);
	void coefficients(const double a, double* Cl, double* Cd) const;
};

class ALM_Turbine { // turbine file: blades, tip_radius, hub_radius, shaft_tilt, precone, blade_file; blade file rows: radius chord twist polar_file; polar file rows: alpha Cl Cd; SI units and degrees
public:
	string file = "";
	uint blades = 0u;
	double tip_radius=0.0, hub_radius=0.0;
	double shaft_tilt=0.0, precone=0.0;
	vector<double> station_radius, station_chord, station_twist;
	vector<uint> station_airfoil;
	vector<ALM_Airfoil> airfoil;

	double3 hub = double3(0.0);
	double yaw = 0.0;
	double rpm = 0.0;
	double pitch = 0.0;
	double azimuth = 0.0;
	uint points = 0u;
	ulong ramp_steps = 100ull;
	bool tip_loss = false;
	bool velocity_filter = true;

	double thrust=0.0, torque=0.0, power=0.0;
	vector<double> radius, aoa, phi, cl, cd, fn, ft, u_rel;
	vector<double3> position;

	ALM_Turbine() {}
	ALM_Turbine(const string& file);
	uint point_count() const { return blades*points; }
	void write_loads(const string& filename) const;
	string info() const;

private:
	friend class Actuator_Line_Model;
	ulong t_placed = max_ulong;
	double omega = 0.0;
	double dr = 0.0;
	vector<double> r_lu, chord_lu, twist_rad, polar_w;
	vector<uint> polar_a, polar_b;
	vector<double3> span, tangential, normal;
	double3 axis = double3(1.0, 0.0, 0.0);
	vector<double3> u_filtered, u_filtered_old;

	void initialize();
	void place(const ulong t);
	void compute_forces(const float3* u, const float* rho, float3* force);
};

class Actuator_Line_Model {
private:
	LBM* lbm = nullptr;
	ALM_Domain** domain = nullptr;
	uint D = 0u;
	uint user_sample_N=0u, user_force_N=0u, sample_N=0u, force_N=0u;
	int W = 1;
	double sigma_factor = -0.5;
	double normalisation = 1.0;
	float r2_max = 1E30f;
	vector<double3> point_sample, point_force;
	vector<float3> point_u, point_f;
	vector<float> point_rho;
	vector<uint> group_start;
	vector<int> cube, region;
	vector<double> sample_weight;
	vector<uint> sample_owner;

	void collect_points();
	double stencil_sum(const float f) const;
	void sample();
	void spread();

public:
	vector<double3> sample_position;
	vector<float> sample_rho;
	vector<float3> sample_u;
	vector<double3> force_position;
	vector<float3> force;
	uint force_margin = 0u;
	float sigma = 1.0f;
	bool renormalised_cube = true;
	vector<ALM_Turbine> turbine;

	Actuator_Line_Model() {}
	void initialize(LBM* lbm);
	void update();
	void finalize();
	double3 force_sum();
	string info() const;
};
#endif // ALM
