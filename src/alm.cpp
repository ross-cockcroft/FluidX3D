// fork extension, not in upstream FluidX3D: actuator line model for wind turbines

#include "lbm.hpp"
#ifdef ALM

ALM_Domain::ALM_Domain(LBM_Domain* lbm_domain, const uint sample_N, const uint force_N, const vector<int>& box) {
	Device& device = lbm_domain->device;
	const uint Ns=max(sample_N, 1u), Nf=max(force_N, 1u), G=(uint)box.size()/8u;
	sample_base = Memory<int>(device, Ns, 3u);
	samples = Memory<float>(device, 32ull*(ulong)Ns);
	force_data = Memory<float>(device, Nf, 6u);
	force_cell = Memory<int>(device, Nf, 3u);
	lbm_domain->alm_box = Memory<int>(device, max(G, 1u), 8u);
	for(uint i=0u; i<(uint)box.size(); i++) lbm_domain->alm_box[i] = box[i];
	lbm_domain->alm_box.write_to_device();
	lbm_domain->alm_F = Memory<float>(device, max((uint)box[7], 1u), 3u);
	Kernel& stream_collide = lbm_domain->kernel_stream_collide;
	stream_collide.set_parameters(stream_collide.get_number_of_parameters()-3u, lbm_domain->alm_F, lbm_domain->alm_box, G);
	Kernel& update_fields = lbm_domain->kernel_update_fields;
	update_fields.set_parameters(update_fields.get_number_of_parameters()-3u, lbm_domain->alm_F, lbm_domain->alm_box, G);
	kernel_alm_sample = Kernel(device, 8ull*(ulong)Ns, "alm_sample", lbm_domain->fi, lbm_domain->rho, lbm_domain->u, lbm_domain->flags, lbm_domain->get_t(), lbm_domain->get_fx(), lbm_domain->get_fy(), lbm_domain->get_fz(), lbm_domain->alm_F, lbm_domain->alm_box, G, sample_base, sample_N, samples);
#ifdef FORCE_FIELD
	kernel_alm_sample.add_parameters(lbm_domain->F);
#endif // FORCE_FIELD
	kernel_alm_spread = Kernel(device, 1ull, "alm_spread", lbm_domain->alm_F, lbm_domain->alm_box, lbm_domain->flags, force_data, force_cell, force_N, 0u, 0u, 0u, 0.0f, 0.0f, 0, 0, 0, 0, 1u, 1u, 1u);
}

void Actuator_Line_Model::initialize(LBM* lbm) {
	finalize();
	this->lbm = lbm;
	D = lbm->get_D();
	if(force.size()!=force_position.size()) print_error("ALM: force has "+to_string((uint)force.size())+" entries, but force_position has "+to_string((uint)force_position.size())+".");
	if(sigma<=0.0f) print_error("ALM: sigma must be positive.");
	sigma_factor = -0.5/sq((double)sigma);
	if(renormalised_cube) {
		W = max(to_int(ceil(2.3887*(double)sigma-0.5)), 1);
		r2_max = 1E30f;
		normalisation = 1.0;
	} else {
		const double eps = sqrt(2.0)*(double)sigma;
		W = to_int(ceil(3.0*eps));
		r2_max = (float)sq(3.0*eps);
		normalisation = pow(2.0*3.141592653589793*sq((double)sigma), 1.5);
	}
	user_sample_N = sample_N = (uint)sample_position.size();
	user_force_N = force_N = (uint)force_position.size();
	group_start.assign(1u, 0u);
	for(uint k=0u; k<(uint)turbine.size(); k++) {
		turbine[k].initialize();
		group_start.push_back(force_N);
		sample_N += turbine[k].point_count();
		force_N += turbine[k].point_count();
	}
	point_sample.assign(sample_N, double3(0.0)); point_u.assign(sample_N, float3(0.0f)); point_rho.assign(sample_N, 1.0f);
	point_force.assign(force_N, double3(0.0)); point_f.assign(force_N, float3(0.0f));
	sample_u.assign(user_sample_N, float3(0.0f)); sample_rho.assign(user_sample_N, 1.0f);
	sample_weight.assign(8ull*(ulong)sample_N, 0.0); sample_owner.assign(8ull*(ulong)sample_N, 0u);
	collect_points();
	const uint G = (uint)group_start.size();
	const int GN[3] = { (int)lbm->get_Nx(), (int)lbm->get_Ny(), (int)lbm->get_Nz() };
	cube.assign(6u*G, 0); region.assign(6u*G, 0);
	for(uint g=0u; g<G; g++) {
		int c[6] = { max_int, max_int, max_int, min_int, min_int, min_int };
		if(g==0u) {
			const int m = W+(int)force_margin;
			for(uint p=0u; p<user_force_N; p++) {
				const int x=to_int(floor(point_force[p].x)), y=to_int(floor(point_force[p].y)), z=to_int(floor(point_force[p].z));
				c[0] = min(c[0], x-m); c[1] = min(c[1], y-m); c[2] = min(c[2], z-m);
				c[3] = max(c[3], x+m+1); c[4] = max(c[4], y+m+1); c[5] = max(c[5], z+m+1);
			}
		} else {
			const ALM_Turbine& t = turbine[g-1u];
			const int h = to_int(ceil((double)units.x((float)t.tip_radius)))+W+1;
			const int x=to_int(floor(t.hub.x)), y=to_int(floor(t.hub.y)), z=to_int(floor(t.hub.z));
			c[0] = x-h; c[1] = y-h; c[2] = z-h; c[3] = x+h+1; c[4] = y+h+1; c[5] = z+h+1;
		}
		for(uint a=0u; a<3u; a++) { c[a] = max(c[a], 0); c[a+3u] = min(c[a+3u], GN[a]); }
		for(uint a=0u; a<6u; a++) cube[6u*g+a] = (c[0]<c[3]&&c[1]<c[4]&&c[2]<c[5]) ? c[a] : 0;
	}
	const uint Dx=lbm->get_Dx(), Dy=lbm->get_Dy(), Dz=lbm->get_Dz();
	const int N[3] = { GN[0]/(int)Dx, GN[1]/(int)Dy, GN[2]/(int)Dz }, H[3] = { (int)(Dx>1u), (int)(Dy>1u), (int)(Dz>1u) };
	domain = new ALM_Domain*[D];
	for(uint d=0u; d<D; d++) {
		const int o[3] = { (int)((d%(Dx*Dy))%Dx)*N[0], (int)((d%(Dx*Dy))/Dx)*N[1], (int)(d/(Dx*Dy))*N[2] };
		vector<int> box(8u*G, 0);
		int offset = 0;
		for(uint g=0u; g<G; g++) {
			int s[3];
			for(uint a=0u; a<3u; a++) {
				const int a0=max(cube[6u*g+a], o[a]), a1=min(cube[6u*g+a+3u], o[a]+N[a]);
				s[a] = max(a1-a0, 0);
				box[8u*g+a] = a0-o[a]+H[a];
			}
			if(s[0]==0||s[1]==0||s[2]==0) s[0] = s[1] = s[2] = 0;
			box[8u*g+3u] = s[0]; box[8u*g+4u] = s[1]; box[8u*g+5u] = s[2]; box[8u*g+6u] = offset;
			offset += s[0]*s[1]*s[2];
		}
		for(uint g=0u; g<G; g++) box[8u*g+7u] = offset;
		domain[d] = new ALM_Domain(lbm->lbm_domain[d], sample_N, force_N, box);
		domain[d]->x0 = o[0]; domain[d]->x1 = o[0]+N[0];
		domain[d]->y0 = o[1]; domain[d]->y1 = o[1]+N[1];
		domain[d]->z0 = o[2]; domain[d]->z1 = o[2]+N[2];
	}
}

void Actuator_Line_Model::finalize() {
	if(domain!=nullptr) {
		for(uint d=0u; d<D; d++) delete domain[d];
		delete[] domain;
		domain = nullptr;
	}
}

string Actuator_Line_Model::info() const {
	return to_string(sample_N)+" sample, "+to_string(force_N)+" force, sigma = "+to_string(sigma, 4u)+(renormalised_cube ? ", cube" : ", 3 eps")+(turbine.empty() ? "" : ", "+to_string((uint)turbine.size())+" turbine"+(turbine.size()>1u ? "s" : ""));
}

void Actuator_Line_Model::collect_points() {
	const ulong t = lbm->get_t();
	for(uint p=0u; p<user_sample_N; p++) point_sample[p] = sample_position[p];
	for(uint p=0u; p<user_force_N; p++) { point_force[p] = force_position[p]; point_f[p] = force[p]; }
	for(uint k=0u, s=user_sample_N, f=user_force_N; k<(uint)turbine.size(); k++) {
		turbine[k].place(t);
		const uint n = turbine[k].point_count();
		for(uint p=0u; p<n; p++) point_sample[s+p] = point_force[f+p] = turbine[k].position[p];
		s += n; f += n;
	}
}

void Actuator_Line_Model::update() {
	if(lbm==nullptr||domain==nullptr) return;
	if((uint)sample_position.size()!=user_sample_N||(uint)force_position.size()!=user_force_N||(uint)force.size()!=user_force_N) print_error("ALM: the number of sample or force points changed after initialization.");
	collect_points();
	if(sample_N>0u) sample();
	for(uint p=0u; p<user_sample_N; p++) { sample_u[p] = point_u[p]; sample_rho[p] = point_rho[p]; }
	for(uint k=0u, s=user_sample_N, f=user_force_N; k<(uint)turbine.size(); k++) {
		turbine[k].compute_forces(point_u.data()+s, point_rho.data()+s, point_f.data()+f);
		s += turbine[k].point_count(); f += turbine[k].point_count();
	}
	if(force_N>0u) spread();
}

double3 Actuator_Line_Model::force_sum() {
	double x=0.0, y=0.0, z=0.0;
	for(uint d=0u; d<D; d++) {
		Memory<float>& F = lbm->lbm_domain[d]->alm_F;
		F.read_from_device();
		for(ulong i=0ull; i<F.length(); i++) { x += (double)F.x[i]; y += (double)F.y[i]; z += (double)F.z[i]; }
	}
	return double3(x, y, z);
}

void Actuator_Line_Model::sample() {
	const int GNx=(int)lbm->get_Nx(), GNy=(int)lbm->get_Ny(), GNz=(int)lbm->get_Nz();
	const uint Dx=lbm->get_Dx(), Dy=lbm->get_Dy();
	const int NxD=GNx/(int)Dx, NyD=GNy/(int)Dy, NzD=GNz/(int)lbm->get_Dz();
	for(uint p=0u; p<sample_N; p++) {
		const double ax=point_sample[p].x-0.5, ay=point_sample[p].y-0.5, az=point_sample[p].z-0.5;
		const int bx=to_int(floor(ax)), by=to_int(floor(ay)), bz=to_int(floor(az));
		if(bx<-1||bx>=GNx||by<-1||by>=GNy||bz<-1||bz>=GNz) print_error("ALM: sample point "+to_string(p)+" lies outside the simulation box.");
		const double x1=ax-(double)bx, y1=ay-(double)by, z1=az-(double)bz;
		uint ox[2]={0u, 0u}, oy[2]={0u, 0u}, oz[2]={0u, 0u};
		if(D>1u) for(int i=0; i<2; i++) {
			const int gx=bx+i, gy=by+i, gz=bz+i;
			ox[i] = (uint)((gx<0 ? gx+GNx : gx>=GNx ? gx-GNx : gx)/NxD);
			oy[i] = (uint)((gy<0 ? gy+GNy : gy>=GNy ? gy-GNy : gy)/NyD);
			oz[i] = (uint)((gz<0 ? gz+GNz : gz>=GNz ? gz-GNz : gz)/NzD);
		}
		for(uint d=0u; d<D; d++) {
			domain[d]->sample_base.x[p] = bx;
			domain[d]->sample_base.y[p] = by;
			domain[d]->sample_base.z[p] = bz;
		}
		for(uint c=0u; c<8u; c++) {
			const int i=(int)((c>>2)&1u), j=(int)((c>>1)&1u), k=(int)(c&1u);
			sample_weight[8u*p+c] = (i ? x1 : 1.0-x1)*(j ? y1 : 1.0-y1)*(k ? z1 : 1.0-z1);
			sample_owner[8u*p+c] = ox[i]+(oy[j]+oz[k]*Dy)*Dx;
		}
	}
	for(uint d=0u; d<D; d++) domain[d]->sample_base.enqueue_write_to_device();
	for(uint d=0u; d<D; d++) domain[d]->kernel_alm_sample.set_parameters(4u, lbm->lbm_domain[d]->get_t(), lbm->lbm_domain[d]->get_fx(), lbm->lbm_domain[d]->get_fy(), lbm->lbm_domain[d]->get_fz()).enqueue_run();
	for(uint d=0u; d<D; d++) domain[d]->samples.enqueue_read_from_device();
	for(uint d=0u; d<D; d++) domain[d]->samples.finish_queue();
	for(uint p=0u; p<sample_N; p++) {
		double rho=0.0, ux=0.0, uy=0.0, uz=0.0;
		for(uint c=0u; c<8u; c++) {
			const float* s = domain[sample_owner[8u*p+c]]->samples.data()+(32ull*(ulong)p+4ull*(ulong)c);
			const double w = sample_weight[8u*p+c];
			rho += w*(double)s[0]; ux += w*(double)s[1]; uy += w*(double)s[2]; uz += w*(double)s[3];
		}
		point_rho[p] = (float)rho;
		point_u[p] = float3((float)ux, (float)uy, (float)uz);
	}
}

double Actuator_Line_Model::stencil_sum(const float f) const {
	const double t = (double)(-W)+0.5-(double)f;
	double a=exp(sigma_factor*t*t), r=exp(sigma_factor*(2.0*t+1.0)), sum=0.0;
	const double q = exp(2.0*sigma_factor);
	for(int i=-W; i<=W; i++) { sum += a; a *= r; r *= q; }
	return sum;
}

void Actuator_Line_Model::spread() {
	for(uint p=0u; p<force_N; p++) {
		const int cx=to_int(floor(point_force[p].x)), cy=to_int(floor(point_force[p].y)), cz=to_int(floor(point_force[p].z));
		const float fx=(float)(point_force[p].x-(double)cx), fy=(float)(point_force[p].y-(double)cy), fz=(float)(point_force[p].z-(double)cz);
		double S = normalisation;
		if(renormalised_cube) S = stencil_sum(fx)*stencil_sum(fy)*stencil_sum(fz);
		for(uint d=0u; d<D; d++) {
			ALM_Domain* a = domain[d];
			a->force_cell.x[p] = cx; a->force_cell.y[p] = cy; a->force_cell.z[p] = cz;
			a->force_data[            p] = fx;
			a->force_data[   force_N+p] = fy;
			a->force_data[2u*force_N+p] = fz;
			a->force_data[3u*force_N+p] = (float)((double)point_f[p].x/S);
			a->force_data[4u*force_N+p] = (float)((double)point_f[p].y/S);
			a->force_data[5u*force_N+p] = (float)((double)point_f[p].z/S);
		}
	}
	for(uint d=0u; d<D; d++) {
		domain[d]->force_data.enqueue_write_to_device();
		domain[d]->force_cell.enqueue_write_to_device();
	}
	const uint G = (uint)group_start.size();
	for(uint g=0u; g<G; g++) {
		const uint p0=group_start[g], p1=g+1u<G ? group_start[g+1u] : force_N;
		int* r = region.data()+6u*g;
		const int* c = cube.data()+6u*g;
		int x0=max_int, y0=max_int, z0=max_int, x1=min_int, y1=min_int, z1=min_int;
		for(uint p=p0; p<p1; p++) {
			const int cx=domain[0]->force_cell.x[p], cy=domain[0]->force_cell.y[p], cz=domain[0]->force_cell.z[p];
			x0 = min(x0, cx-W); y0 = min(y0, cy-W); z0 = min(z0, cz-W);
			x1 = max(x1, cx+W+1); y1 = max(y1, cy+W+1); z1 = max(z1, cz+W+1);
		}
		if(r[3]>r[0]) {
			x0 = min(x0, r[0]); y0 = min(y0, r[1]); z0 = min(z0, r[2]);
			x1 = max(x1, r[3]); y1 = max(y1, r[4]); z1 = max(z1, r[5]);
		}
		if(x1<=x0) continue;
		if(x0<c[0]||y0<c[1]||z0<c[2]||x1>c[3]||y1>c[4]||z1>c[5]) {
			if(g==0u) print_error("ALM: the prescribed force points left their force box. Increase force_margin, and keep the points at least "+to_string(W+1)+" cells inside the simulation box.");
			print_error("ALM: turbine "+to_string(g)+" reaches beyond the simulation box. Keep its rotor at least "+to_string(W+1)+" cells away from the box faces.");
		}
		r[0]=x0; r[1]=y0; r[2]=z0; r[3]=x1; r[4]=y1; r[5]=z1;
		for(uint d=0u; d<D; d++) {
			ALM_Domain* a = domain[d];
			const int rx0=max(x0, a->x0), ry0=max(y0, a->y0), rz0=max(z0, a->z0), rx1=min(x1, a->x1), ry1=min(y1, a->y1), rz1=min(z1, a->z1);
			if(rx1<=rx0||ry1<=ry0||rz1<=rz0) continue;
			const uint sx=(uint)(rx1-rx0), sy=(uint)(ry1-ry0), sz=(uint)(rz1-rz0);
			a->kernel_alm_spread.set_ranges((ulong)sx*(ulong)sy*(ulong)sz).set_parameters(6u, g, p0, p1, (float)sigma_factor, r2_max, W, rx0, ry0, rz0, sx, sy, sz).enqueue_run();
		}
	}
}

static string alm_folder(const string& file) {
	const size_t s = file.find_last_of("/\\");
	return s==string::npos ? "" : file.substr(0u, s+1u);
}
static string alm_path(const string& folder, const string& file) {
	const bool absolute = file.length()>0u&&(file[0]=='/'||file[0]=='\\'||(file.length()>1u&&file[1]==':'));
	return absolute ? file : folder+file;
}
static vector<vector<string>> alm_read_rows(const string& file, vector<uint>& line_number) {
	const string s = read_file(file);
	vector<vector<string>> rows;
	line_number.clear();
	uint n = 0u;
	for(size_t a=0u; a<s.length();) {
		size_t b = s.find('\n', a);
		if(b==string::npos) b = s.length();
		string line = s.substr(a, b-a);
		a = b+1u; n++;
		const size_t c = line.find('#');
		if(c!=string::npos) line = line.substr(0u, c);
		line = trim(line);
		if(line.length()==0u) continue;
		rows.push_back(split_regex(line, "\\s+"));
		line_number.push_back(n);
	}
	return rows;
}
static double alm_number(const string& s, const string& file, const uint line) {
	if(!parse_sanity_check(s, "[+-]?(((\\d+\\.?\\d*|\\.\\d+)([eE][+-]?\\d+)?))")) print_error("ALM: \""+s+"\" in line "+to_string(line)+" of \""+file+"\" is not a number.");
	return to_double(s);
}

ALM_Airfoil::ALM_Airfoil(const string& file) {
	this->file = file;
	vector<uint> line;
	const vector<vector<string>> rows = alm_read_rows(file, line);
	for(uint i=0u; i<(uint)rows.size(); i++) {
		if(rows[i].size()<3u) print_error("ALM: line "+to_string(line[i])+" of polar file \""+file+"\" needs the angle of attack in degrees, Cl and Cd.");
		const double a = radians(alm_number(rows[i][0], file, line[i]));
		if(!alpha.empty()&&a<=alpha.back()) print_error("ALM: the angle of attack in polar file \""+file+"\" must increase from row to row (line "+to_string(line[i])+").");
		alpha.push_back(a);
		cl.push_back(alm_number(rows[i][1], file, line[i]));
		cd.push_back(alm_number(rows[i][2], file, line[i]));
	}
	if(alpha.size()<2u) print_error("ALM: polar file \""+file+"\" needs at least two rows.");
}

void ALM_Airfoil::coefficients(const double a, double* Cl, double* Cd) const {
	const uint N = (uint)alpha.size();
	if(a<=alpha[0]) { *Cl = cl[0]; *Cd = cd[0]; return; }
	if(a>=alpha[N-1u]) { *Cl = cl[N-1u]; *Cd = cd[N-1u]; return; }
	const uint j = (uint)(std::upper_bound(alpha.begin(), alpha.end(), a)-alpha.begin());
	const double w = (a-alpha[j-1u])/(alpha[j]-alpha[j-1u]);
	*Cl = (1.0-w)*cl[j-1u]+w*cl[j];
	*Cd = (1.0-w)*cd[j-1u]+w*cd[j];
}

ALM_Turbine::ALM_Turbine(const string& file) {
	this->file = file;
	vector<uint> line;
	vector<vector<string>> rows = alm_read_rows(file, line);
	const string keys[6] = { "blades", "tip_radius", "hub_radius", "shaft_tilt", "precone", "blade_file" };
	bool found[6] = { false, false, false, false, false, false };
	string blade_file = "";
	for(uint i=0u; i<(uint)rows.size(); i++) {
		if(rows[i].size()!=2u) print_error("ALM: line "+to_string(line[i])+" of turbine file \""+file+"\" must hold one key and one value.");
		uint k = 0u;
		while(k<6u&&rows[i][0]!=keys[k]) k++;
		if(k==6u) print_error("ALM: unknown key \""+rows[i][0]+"\" in line "+to_string(line[i])+" of turbine file \""+file+"\". The keys are blades, tip_radius, hub_radius, shaft_tilt, precone and blade_file.");
		if(found[k]) print_error("ALM: key \""+keys[k]+"\" appears twice in turbine file \""+file+"\" (line "+to_string(line[i])+").");
		found[k] = true;
		const string& value = rows[i][1];
		switch(k) {
			case 0: if(!parse_sanity_check(value, "\\+?\\d+")) print_error("ALM: blades in line "+to_string(line[i])+" of \""+file+"\" must be a whole number.");
				blades = to_uint(value); break;
			case 1: tip_radius = alm_number(value, file, line[i]); break;
			case 2: hub_radius = alm_number(value, file, line[i]); break;
			case 3: shaft_tilt = alm_number(value, file, line[i]); break;
			case 4: precone = alm_number(value, file, line[i]); break;
			case 5: blade_file = value; break;
		}
	}
	for(uint k=0u; k<6u; k++) if(!found[k]) print_error("ALM: turbine file \""+file+"\" has no line with the key \""+keys[k]+"\".");
	if(blades==0u) print_error("ALM: turbine file \""+file+"\" must give at least one blade.");
	if(hub_radius<0.0||tip_radius<=hub_radius) print_error("ALM: turbine file \""+file+"\" needs 0 <= hub_radius < tip_radius.");
	const string blade_path = alm_path(alm_folder(file), blade_file);
	rows = alm_read_rows(blade_path, line);
	for(uint i=0u; i<(uint)rows.size(); i++) {
		if(rows[i].size()!=4u) print_error("ALM: line "+to_string(line[i])+" of blade file \""+blade_path+"\" must hold radius, chord, twist and polar file.");
		const double r = alm_number(rows[i][0], blade_path, line[i]), c = alm_number(rows[i][1], blade_path, line[i]);
		if(!station_radius.empty()&&r<=station_radius.back()) print_error("ALM: the radius in blade file \""+blade_path+"\" must increase from row to row (line "+to_string(line[i])+").");
		if(c<=0.0) print_error("ALM: the chord in line "+to_string(line[i])+" of blade file \""+blade_path+"\" must be positive.");
		station_radius.push_back(r);
		station_chord.push_back(c);
		station_twist.push_back(alm_number(rows[i][2], blade_path, line[i]));
		const string polar_path = alm_path(alm_folder(blade_path), rows[i][3]);
		uint a = 0u;
		while(a<(uint)airfoil.size()&&airfoil[a].file!=polar_path) a++;
		if(a==(uint)airfoil.size()) airfoil.push_back(ALM_Airfoil(polar_path));
		station_airfoil.push_back(a);
	}
	if(station_radius.empty()) print_error("ALM: blade file \""+blade_path+"\" has no stations.");
}

void ALM_Turbine::initialize() {
	if(blades==0u||station_radius.empty()) print_error("ALM: a turbine has no blades or no blade stations. Create it with ALM_Turbine(\"path/turbine.txt\").");
	if(points==0u) print_error("ALM: set the number of actuator points per blade (points) of turbine \""+file+"\" before lbm.run().");
	const uint B=blades, N=points, S=(uint)station_radius.size();
	dr = (double)units.x((float)((tip_radius-hub_radius)/(double)N));
	r_lu.resize(N); chord_lu.resize(N); twist_rad.resize(N); polar_w.resize(N); polar_a.resize(N); polar_b.resize(N);
	radius.resize(B*N);
	for(uint i=0u; i<N; i++) {
		const double r = hub_radius+((double)i+0.5)*(tip_radius-hub_radius)/(double)N;
		uint j0=0u, j1=0u;
		double w = 0.0;
		if(r>=station_radius[S-1u]) {
			j0 = j1 = S-1u;
		} else if(r>station_radius[0]) {
			j1 = (uint)(std::upper_bound(station_radius.begin(), station_radius.end(), r)-station_radius.begin());
			j0 = j1-1u;
			w = (r-station_radius[j0])/(station_radius[j1]-station_radius[j0]);
		}
		r_lu[i] = (double)units.x((float)r);
		chord_lu[i] = (double)units.x((float)((1.0-w)*station_chord[j0]+w*station_chord[j1]));
		twist_rad[i] = radians((1.0-w)*station_twist[j0]+w*station_twist[j1]);
		polar_a[i] = station_airfoil[j0];
		polar_b[i] = station_airfoil[j1];
		polar_w[i] = w;
		for(uint b=0u; b<B; b++) radius[b*N+i] = r;
	}
	span.assign(B, double3(0.0)); tangential.assign(B, double3(0.0)); normal.assign(B, double3(0.0));
	position.assign(B*N, double3(0.0));
	u_filtered.assign(B*N, double3(0.0)); u_filtered_old.assign(B*N, double3(0.0));
	aoa.assign(B*N, 0.0); phi.assign(B*N, 0.0); cl.assign(B*N, 0.0); cd.assign(B*N, 0.0); fn.assign(B*N, 0.0); ft.assign(B*N, 0.0); u_rel.assign(B*N, 0.0);
	thrust = torque = power = 0.0;
	t_placed = max_ulong;
	omega = 0.0;
}

void ALM_Turbine::place(const ulong t) {
	const double ramp = t<ramp_steps ? 0.5-0.5*cos(pi*(double)t/(double)ramp_steps) : 1.0;
	omega = (double)units.omega((float)(rpm*2.0*pi/60.0))*ramp;
	if(t!=t_placed) {
		if(t_placed!=max_ulong&&t>t_placed) {
			azimuth = fmod(azimuth+degrees(omega*(double)(t-t_placed)), 360.0);
			u_filtered_old = u_filtered;
		}
		t_placed = t;
	}
	const uint B=blades, N=points;
	const double yaw_rad=radians(yaw), tilt_rad=radians(shaft_tilt), cone_rad=radians(precone);
	axis = double3(cos(tilt_rad)*cos(yaw_rad), cos(tilt_rad)*sin(yaw_rad), -sin(tilt_rad));
	const double3 up = normalize(double3(0.0, 0.0, 1.0)-axis.z*axis);
	const double3 side = cross(axis, up);
	for(uint b=0u; b<B; b++) {
		const double theta = radians(azimuth)+2.0*pi*(double)b/(double)B;
		const double3 radial = cos(theta)*up+sin(theta)*side;
		tangential[b] = cross(axis, radial);
		span[b] = cos(cone_rad)*radial-sin(cone_rad)*axis;
		normal[b] = cos(cone_rad)*axis+sin(cone_rad)*radial;
		for(uint i=0u; i<N; i++) position[b*N+i] = hub+r_lu[i]*span[b];
	}
}

void ALM_Turbine::compute_forces(const float3* u, const float* rho, float3* force) {
	const uint B=blades, N=points;
	const double cone=cos(radians(precone)), pitch_rad=radians(pitch), tip_lu=(double)units.x((float)tip_radius);
	const double si_F=(double)units.si_F(1.0f), si_length=(double)units.si_x(1.0f), si_u=(double)units.si_u(1.0f), si_M=(double)units.si_M(1.0f), si_omega=(double)units.si_frequency(1.0f);
	double T=0.0, Q=0.0;
	for(uint b=0u; b<B; b++) {
		for(uint i=0u; i<N; i++) {
			const uint p = b*N+i;
			double3 us = double3(u[p].x, u[p].y, u[p].z);
			if(velocity_filter) {
				const double w = exp(-2.0*pi*length(us)/chord_lu[i]);
				u_filtered[p] = w*u_filtered_old[p]+(1.0-w)*us;
				us = u_filtered[p];
			}
			const double3 v = us-(omega*r_lu[i]*cone)*tangential[b];
			const double un=dot(v, normal[b]), ut=-dot(v, tangential[b]);
			const double v2 = sq(un)+sq(ut);
			const double inflow = atan2(un, ut);
			double a = inflow-twist_rad[i]-pitch_rad;
			a -= 2.0*pi*floor((a+pi)/(2.0*pi));
			double cl0, cd0, cl1, cd1;
			airfoil[polar_a[i]].coefficients(a, &cl0, &cd0);
			airfoil[polar_b[i]].coefficients(a, &cl1, &cd1);
			const double w=polar_w[i], Cl=(1.0-w)*cl0+w*cl1, Cd=(1.0-w)*cd0+w*cd1;
			double F = 1.0;
			if(tip_loss&&sin(inflow)>1E-6) F = 2.0/pi*acos(exp(-(double)B*(tip_lu-r_lu[i])/(2.0*r_lu[i]*sin(inflow))));
			const double q = 0.5*(double)rho[p]*v2*chord_lu[i]*dr*F;
			const double f_n=q*(Cl*cos(inflow)+Cd*sin(inflow)), f_t=q*(Cl*sin(inflow)-Cd*cos(inflow));
			const double3 f = f_n*normal[b]+f_t*tangential[b];
			force[p] = float3(-f.x, -f.y, -f.z);
			T += dot(f, axis);
			Q += r_lu[i]*cone*f_t;
			aoa[p] = degrees(a); phi[p] = degrees(inflow); cl[p] = Cl; cd[p] = Cd;
			fn[p] = f_n/dr*si_F/si_length; ft[p] = f_t/dr*si_F/si_length;
			u_rel[p] = sqrt(v2)*si_u;
		}
	}
	thrust = T*si_F;
	torque = Q*si_M;
	power = torque*omega*si_omega;
}

void ALM_Turbine::write_loads(const string& filename) const {
	string s = "# blade\tradius[m]\taoa[deg]\tphi[deg]\tCl\tCd\tfn[N/m]\tft[N/m]\tu_rel[m/s]\n";
	for(uint p=0u; p<point_count(); p++) {
		s += to_string(p/points)+"\t"+to_string(radius[p], 4u)+"\t"+to_string(aoa[p], 4u)+"\t"+to_string(phi[p], 4u)+"\t"+to_string(cl[p], 5u)+"\t"+to_string(cd[p], 5u)+"\t"+to_string(fn[p], 2u)+"\t"+to_string(ft[p], 2u)+"\t"+to_string(u_rel[p], 4u)+"\n";
	}
	write_file(filename, s);
}

string ALM_Turbine::info() const {
	return to_string(blades)+" x "+to_string(points)+" points, D = "+to_string(2.0*(double)units.x((float)tip_radius), 1u)+" cells, "+to_string(rpm, 2u)+" rpm";
}
#endif // ALM
