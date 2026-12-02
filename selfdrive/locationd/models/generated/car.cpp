#include "car.h"

namespace {
#define DIM 9
#define EDIM 9
#define MEDIM 9
typedef void (*Hfun)(double *, double *, double *);

double mass;

void set_mass(double x){ mass = x;}

double rotational_inertia;

void set_rotational_inertia(double x){ rotational_inertia = x;}

double center_to_front;

void set_center_to_front(double x){ center_to_front = x;}

double center_to_rear;

void set_center_to_rear(double x){ center_to_rear = x;}

double stiffness_front;

void set_stiffness_front(double x){ stiffness_front = x;}

double stiffness_rear;

void set_stiffness_rear(double x){ stiffness_rear = x;}
const static double MAHA_THRESH_25 = 3.8414588206941227;
const static double MAHA_THRESH_24 = 5.991464547107981;
const static double MAHA_THRESH_30 = 3.8414588206941227;
const static double MAHA_THRESH_26 = 3.8414588206941227;
const static double MAHA_THRESH_27 = 3.8414588206941227;
const static double MAHA_THRESH_29 = 3.8414588206941227;
const static double MAHA_THRESH_28 = 3.8414588206941227;
const static double MAHA_THRESH_31 = 3.8414588206941227;

/******************************************************************************
 *                      Code generated with SymPy 1.14.0                      *
 *                                                                            *
 *              See http://www.sympy.org/ for more information.               *
 *                                                                            *
 *                         This file is part of 'ekf'                         *
 ******************************************************************************/
void err_fun(double *nom_x, double *delta_x, double *out_6562100346234391855) {
   out_6562100346234391855[0] = delta_x[0] + nom_x[0];
   out_6562100346234391855[1] = delta_x[1] + nom_x[1];
   out_6562100346234391855[2] = delta_x[2] + nom_x[2];
   out_6562100346234391855[3] = delta_x[3] + nom_x[3];
   out_6562100346234391855[4] = delta_x[4] + nom_x[4];
   out_6562100346234391855[5] = delta_x[5] + nom_x[5];
   out_6562100346234391855[6] = delta_x[6] + nom_x[6];
   out_6562100346234391855[7] = delta_x[7] + nom_x[7];
   out_6562100346234391855[8] = delta_x[8] + nom_x[8];
}
void inv_err_fun(double *nom_x, double *true_x, double *out_1658496494082039444) {
   out_1658496494082039444[0] = -nom_x[0] + true_x[0];
   out_1658496494082039444[1] = -nom_x[1] + true_x[1];
   out_1658496494082039444[2] = -nom_x[2] + true_x[2];
   out_1658496494082039444[3] = -nom_x[3] + true_x[3];
   out_1658496494082039444[4] = -nom_x[4] + true_x[4];
   out_1658496494082039444[5] = -nom_x[5] + true_x[5];
   out_1658496494082039444[6] = -nom_x[6] + true_x[6];
   out_1658496494082039444[7] = -nom_x[7] + true_x[7];
   out_1658496494082039444[8] = -nom_x[8] + true_x[8];
}
void H_mod_fun(double *state, double *out_7914662064038449803) {
   out_7914662064038449803[0] = 1.0;
   out_7914662064038449803[1] = 0.0;
   out_7914662064038449803[2] = 0.0;
   out_7914662064038449803[3] = 0.0;
   out_7914662064038449803[4] = 0.0;
   out_7914662064038449803[5] = 0.0;
   out_7914662064038449803[6] = 0.0;
   out_7914662064038449803[7] = 0.0;
   out_7914662064038449803[8] = 0.0;
   out_7914662064038449803[9] = 0.0;
   out_7914662064038449803[10] = 1.0;
   out_7914662064038449803[11] = 0.0;
   out_7914662064038449803[12] = 0.0;
   out_7914662064038449803[13] = 0.0;
   out_7914662064038449803[14] = 0.0;
   out_7914662064038449803[15] = 0.0;
   out_7914662064038449803[16] = 0.0;
   out_7914662064038449803[17] = 0.0;
   out_7914662064038449803[18] = 0.0;
   out_7914662064038449803[19] = 0.0;
   out_7914662064038449803[20] = 1.0;
   out_7914662064038449803[21] = 0.0;
   out_7914662064038449803[22] = 0.0;
   out_7914662064038449803[23] = 0.0;
   out_7914662064038449803[24] = 0.0;
   out_7914662064038449803[25] = 0.0;
   out_7914662064038449803[26] = 0.0;
   out_7914662064038449803[27] = 0.0;
   out_7914662064038449803[28] = 0.0;
   out_7914662064038449803[29] = 0.0;
   out_7914662064038449803[30] = 1.0;
   out_7914662064038449803[31] = 0.0;
   out_7914662064038449803[32] = 0.0;
   out_7914662064038449803[33] = 0.0;
   out_7914662064038449803[34] = 0.0;
   out_7914662064038449803[35] = 0.0;
   out_7914662064038449803[36] = 0.0;
   out_7914662064038449803[37] = 0.0;
   out_7914662064038449803[38] = 0.0;
   out_7914662064038449803[39] = 0.0;
   out_7914662064038449803[40] = 1.0;
   out_7914662064038449803[41] = 0.0;
   out_7914662064038449803[42] = 0.0;
   out_7914662064038449803[43] = 0.0;
   out_7914662064038449803[44] = 0.0;
   out_7914662064038449803[45] = 0.0;
   out_7914662064038449803[46] = 0.0;
   out_7914662064038449803[47] = 0.0;
   out_7914662064038449803[48] = 0.0;
   out_7914662064038449803[49] = 0.0;
   out_7914662064038449803[50] = 1.0;
   out_7914662064038449803[51] = 0.0;
   out_7914662064038449803[52] = 0.0;
   out_7914662064038449803[53] = 0.0;
   out_7914662064038449803[54] = 0.0;
   out_7914662064038449803[55] = 0.0;
   out_7914662064038449803[56] = 0.0;
   out_7914662064038449803[57] = 0.0;
   out_7914662064038449803[58] = 0.0;
   out_7914662064038449803[59] = 0.0;
   out_7914662064038449803[60] = 1.0;
   out_7914662064038449803[61] = 0.0;
   out_7914662064038449803[62] = 0.0;
   out_7914662064038449803[63] = 0.0;
   out_7914662064038449803[64] = 0.0;
   out_7914662064038449803[65] = 0.0;
   out_7914662064038449803[66] = 0.0;
   out_7914662064038449803[67] = 0.0;
   out_7914662064038449803[68] = 0.0;
   out_7914662064038449803[69] = 0.0;
   out_7914662064038449803[70] = 1.0;
   out_7914662064038449803[71] = 0.0;
   out_7914662064038449803[72] = 0.0;
   out_7914662064038449803[73] = 0.0;
   out_7914662064038449803[74] = 0.0;
   out_7914662064038449803[75] = 0.0;
   out_7914662064038449803[76] = 0.0;
   out_7914662064038449803[77] = 0.0;
   out_7914662064038449803[78] = 0.0;
   out_7914662064038449803[79] = 0.0;
   out_7914662064038449803[80] = 1.0;
}
void f_fun(double *state, double dt, double *out_404635307910563028) {
   out_404635307910563028[0] = state[0];
   out_404635307910563028[1] = state[1];
   out_404635307910563028[2] = state[2];
   out_404635307910563028[3] = state[3];
   out_404635307910563028[4] = state[4];
   out_404635307910563028[5] = dt*((-state[4] + (-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/(mass*state[4]))*state[6] - 9.8100000000000005*state[8] + stiffness_front*(-state[2] - state[3] + state[7])*state[0]/(mass*state[1]) + (-stiffness_front*state[0] - stiffness_rear*state[0])*state[5]/(mass*state[4])) + state[5];
   out_404635307910563028[6] = dt*(center_to_front*stiffness_front*(-state[2] - state[3] + state[7])*state[0]/(rotational_inertia*state[1]) + (-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])*state[5]/(rotational_inertia*state[4]) + (-pow(center_to_front, 2)*stiffness_front*state[0] - pow(center_to_rear, 2)*stiffness_rear*state[0])*state[6]/(rotational_inertia*state[4])) + state[6];
   out_404635307910563028[7] = state[7];
   out_404635307910563028[8] = state[8];
}
void F_fun(double *state, double dt, double *out_8418439081398380399) {
   out_8418439081398380399[0] = 1;
   out_8418439081398380399[1] = 0;
   out_8418439081398380399[2] = 0;
   out_8418439081398380399[3] = 0;
   out_8418439081398380399[4] = 0;
   out_8418439081398380399[5] = 0;
   out_8418439081398380399[6] = 0;
   out_8418439081398380399[7] = 0;
   out_8418439081398380399[8] = 0;
   out_8418439081398380399[9] = 0;
   out_8418439081398380399[10] = 1;
   out_8418439081398380399[11] = 0;
   out_8418439081398380399[12] = 0;
   out_8418439081398380399[13] = 0;
   out_8418439081398380399[14] = 0;
   out_8418439081398380399[15] = 0;
   out_8418439081398380399[16] = 0;
   out_8418439081398380399[17] = 0;
   out_8418439081398380399[18] = 0;
   out_8418439081398380399[19] = 0;
   out_8418439081398380399[20] = 1;
   out_8418439081398380399[21] = 0;
   out_8418439081398380399[22] = 0;
   out_8418439081398380399[23] = 0;
   out_8418439081398380399[24] = 0;
   out_8418439081398380399[25] = 0;
   out_8418439081398380399[26] = 0;
   out_8418439081398380399[27] = 0;
   out_8418439081398380399[28] = 0;
   out_8418439081398380399[29] = 0;
   out_8418439081398380399[30] = 1;
   out_8418439081398380399[31] = 0;
   out_8418439081398380399[32] = 0;
   out_8418439081398380399[33] = 0;
   out_8418439081398380399[34] = 0;
   out_8418439081398380399[35] = 0;
   out_8418439081398380399[36] = 0;
   out_8418439081398380399[37] = 0;
   out_8418439081398380399[38] = 0;
   out_8418439081398380399[39] = 0;
   out_8418439081398380399[40] = 1;
   out_8418439081398380399[41] = 0;
   out_8418439081398380399[42] = 0;
   out_8418439081398380399[43] = 0;
   out_8418439081398380399[44] = 0;
   out_8418439081398380399[45] = dt*(stiffness_front*(-state[2] - state[3] + state[7])/(mass*state[1]) + (-stiffness_front - stiffness_rear)*state[5]/(mass*state[4]) + (-center_to_front*stiffness_front + center_to_rear*stiffness_rear)*state[6]/(mass*state[4]));
   out_8418439081398380399[46] = -dt*stiffness_front*(-state[2] - state[3] + state[7])*state[0]/(mass*pow(state[1], 2));
   out_8418439081398380399[47] = -dt*stiffness_front*state[0]/(mass*state[1]);
   out_8418439081398380399[48] = -dt*stiffness_front*state[0]/(mass*state[1]);
   out_8418439081398380399[49] = dt*((-1 - (-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/(mass*pow(state[4], 2)))*state[6] - (-stiffness_front*state[0] - stiffness_rear*state[0])*state[5]/(mass*pow(state[4], 2)));
   out_8418439081398380399[50] = dt*(-stiffness_front*state[0] - stiffness_rear*state[0])/(mass*state[4]) + 1;
   out_8418439081398380399[51] = dt*(-state[4] + (-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/(mass*state[4]));
   out_8418439081398380399[52] = dt*stiffness_front*state[0]/(mass*state[1]);
   out_8418439081398380399[53] = -9.8100000000000005*dt;
   out_8418439081398380399[54] = dt*(center_to_front*stiffness_front*(-state[2] - state[3] + state[7])/(rotational_inertia*state[1]) + (-center_to_front*stiffness_front + center_to_rear*stiffness_rear)*state[5]/(rotational_inertia*state[4]) + (-pow(center_to_front, 2)*stiffness_front - pow(center_to_rear, 2)*stiffness_rear)*state[6]/(rotational_inertia*state[4]));
   out_8418439081398380399[55] = -center_to_front*dt*stiffness_front*(-state[2] - state[3] + state[7])*state[0]/(rotational_inertia*pow(state[1], 2));
   out_8418439081398380399[56] = -center_to_front*dt*stiffness_front*state[0]/(rotational_inertia*state[1]);
   out_8418439081398380399[57] = -center_to_front*dt*stiffness_front*state[0]/(rotational_inertia*state[1]);
   out_8418439081398380399[58] = dt*(-(-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])*state[5]/(rotational_inertia*pow(state[4], 2)) - (-pow(center_to_front, 2)*stiffness_front*state[0] - pow(center_to_rear, 2)*stiffness_rear*state[0])*state[6]/(rotational_inertia*pow(state[4], 2)));
   out_8418439081398380399[59] = dt*(-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/(rotational_inertia*state[4]);
   out_8418439081398380399[60] = dt*(-pow(center_to_front, 2)*stiffness_front*state[0] - pow(center_to_rear, 2)*stiffness_rear*state[0])/(rotational_inertia*state[4]) + 1;
   out_8418439081398380399[61] = center_to_front*dt*stiffness_front*state[0]/(rotational_inertia*state[1]);
   out_8418439081398380399[62] = 0;
   out_8418439081398380399[63] = 0;
   out_8418439081398380399[64] = 0;
   out_8418439081398380399[65] = 0;
   out_8418439081398380399[66] = 0;
   out_8418439081398380399[67] = 0;
   out_8418439081398380399[68] = 0;
   out_8418439081398380399[69] = 0;
   out_8418439081398380399[70] = 1;
   out_8418439081398380399[71] = 0;
   out_8418439081398380399[72] = 0;
   out_8418439081398380399[73] = 0;
   out_8418439081398380399[74] = 0;
   out_8418439081398380399[75] = 0;
   out_8418439081398380399[76] = 0;
   out_8418439081398380399[77] = 0;
   out_8418439081398380399[78] = 0;
   out_8418439081398380399[79] = 0;
   out_8418439081398380399[80] = 1;
}
void h_25(double *state, double *unused, double *out_4330158913158332300) {
   out_4330158913158332300[0] = state[6];
}
void H_25(double *state, double *unused, double *out_4391681414048958126) {
   out_4391681414048958126[0] = 0;
   out_4391681414048958126[1] = 0;
   out_4391681414048958126[2] = 0;
   out_4391681414048958126[3] = 0;
   out_4391681414048958126[4] = 0;
   out_4391681414048958126[5] = 0;
   out_4391681414048958126[6] = 1;
   out_4391681414048958126[7] = 0;
   out_4391681414048958126[8] = 0;
}
void h_24(double *state, double *unused, double *out_3656148445092037640) {
   out_3656148445092037640[0] = state[4];
   out_3656148445092037640[1] = state[5];
}
void H_24(double *state, double *unused, double *out_2978653166010549289) {
   out_2978653166010549289[0] = 0;
   out_2978653166010549289[1] = 0;
   out_2978653166010549289[2] = 0;
   out_2978653166010549289[3] = 0;
   out_2978653166010549289[4] = 1;
   out_2978653166010549289[5] = 0;
   out_2978653166010549289[6] = 0;
   out_2978653166010549289[7] = 0;
   out_2978653166010549289[8] = 0;
   out_2978653166010549289[9] = 0;
   out_2978653166010549289[10] = 0;
   out_2978653166010549289[11] = 0;
   out_2978653166010549289[12] = 0;
   out_2978653166010549289[13] = 0;
   out_2978653166010549289[14] = 1;
   out_2978653166010549289[15] = 0;
   out_2978653166010549289[16] = 0;
   out_2978653166010549289[17] = 0;
}
void h_30(double *state, double *unused, double *out_692709384904309950) {
   out_692709384904309950[0] = state[4];
}
void H_30(double *state, double *unused, double *out_1873348455541709499) {
   out_1873348455541709499[0] = 0;
   out_1873348455541709499[1] = 0;
   out_1873348455541709499[2] = 0;
   out_1873348455541709499[3] = 0;
   out_1873348455541709499[4] = 1;
   out_1873348455541709499[5] = 0;
   out_1873348455541709499[6] = 0;
   out_1873348455541709499[7] = 0;
   out_1873348455541709499[8] = 0;
}
void h_26(double *state, double *unused, double *out_6310053318888755829) {
   out_6310053318888755829[0] = state[7];
}
void H_26(double *state, double *unused, double *out_8133184732923014350) {
   out_8133184732923014350[0] = 0;
   out_8133184732923014350[1] = 0;
   out_8133184732923014350[2] = 0;
   out_8133184732923014350[3] = 0;
   out_8133184732923014350[4] = 0;
   out_8133184732923014350[5] = 0;
   out_8133184732923014350[6] = 0;
   out_8133184732923014350[7] = 1;
   out_8133184732923014350[8] = 0;
}
void h_27(double *state, double *unused, double *out_4258003768646509108) {
   out_4258003768646509108[0] = state[3];
}
void H_27(double *state, double *unused, double *out_350245615642233718) {
   out_350245615642233718[0] = 0;
   out_350245615642233718[1] = 0;
   out_350245615642233718[2] = 0;
   out_350245615642233718[3] = 1;
   out_350245615642233718[4] = 0;
   out_350245615642233718[5] = 0;
   out_350245615642233718[6] = 0;
   out_350245615642233718[7] = 0;
   out_350245615642233718[8] = 0;
}
void h_29(double *state, double *unused, double *out_4533197830931014997) {
   out_4533197830931014997[0] = state[1];
}
void H_29(double *state, double *unused, double *out_1363117111227317315) {
   out_1363117111227317315[0] = 0;
   out_1363117111227317315[1] = 1;
   out_1363117111227317315[2] = 0;
   out_1363117111227317315[3] = 0;
   out_1363117111227317315[4] = 0;
   out_1363117111227317315[5] = 0;
   out_1363117111227317315[6] = 0;
   out_1363117111227317315[7] = 0;
   out_1363117111227317315[8] = 0;
}
void h_28(double *state, double *unused, double *out_8310454817504327420) {
   out_8310454817504327420[0] = state[0];
}
void H_28(double *state, double *unused, double *out_6445516128296847889) {
   out_6445516128296847889[0] = 1;
   out_6445516128296847889[1] = 0;
   out_6445516128296847889[2] = 0;
   out_6445516128296847889[3] = 0;
   out_6445516128296847889[4] = 0;
   out_6445516128296847889[5] = 0;
   out_6445516128296847889[6] = 0;
   out_6445516128296847889[7] = 0;
   out_6445516128296847889[8] = 0;
}
void h_31(double *state, double *unused, double *out_4605352975442838189) {
   out_4605352975442838189[0] = state[8];
}
void H_31(double *state, double *unused, double *out_8759392835156365826) {
   out_8759392835156365826[0] = 0;
   out_8759392835156365826[1] = 0;
   out_8759392835156365826[2] = 0;
   out_8759392835156365826[3] = 0;
   out_8759392835156365826[4] = 0;
   out_8759392835156365826[5] = 0;
   out_8759392835156365826[6] = 0;
   out_8759392835156365826[7] = 0;
   out_8759392835156365826[8] = 1;
}
#include <eigen3/Eigen/Dense>
#include <iostream>

typedef Eigen::Matrix<double, DIM, DIM, Eigen::RowMajor> DDM;
typedef Eigen::Matrix<double, EDIM, EDIM, Eigen::RowMajor> EEM;
typedef Eigen::Matrix<double, DIM, EDIM, Eigen::RowMajor> DEM;

void predict(double *in_x, double *in_P, double *in_Q, double dt) {
  typedef Eigen::Matrix<double, MEDIM, MEDIM, Eigen::RowMajor> RRM;

  double nx[DIM] = {0};
  double in_F[EDIM*EDIM] = {0};

  // functions from sympy
  f_fun(in_x, dt, nx);
  F_fun(in_x, dt, in_F);


  EEM F(in_F);
  EEM P(in_P);
  EEM Q(in_Q);

  RRM F_main = F.topLeftCorner(MEDIM, MEDIM);
  P.topLeftCorner(MEDIM, MEDIM) = (F_main * P.topLeftCorner(MEDIM, MEDIM)) * F_main.transpose();
  P.topRightCorner(MEDIM, EDIM - MEDIM) = F_main * P.topRightCorner(MEDIM, EDIM - MEDIM);
  P.bottomLeftCorner(EDIM - MEDIM, MEDIM) = P.bottomLeftCorner(EDIM - MEDIM, MEDIM) * F_main.transpose();

  P = P + dt*Q;

  // copy out state
  memcpy(in_x, nx, DIM * sizeof(double));
  memcpy(in_P, P.data(), EDIM * EDIM * sizeof(double));
}

// note: extra_args dim only correct when null space projecting
// otherwise 1
template <int ZDIM, int EADIM, bool MAHA_TEST>
void update(double *in_x, double *in_P, Hfun h_fun, Hfun H_fun, Hfun Hea_fun, double *in_z, double *in_R, double *in_ea, double MAHA_THRESHOLD) {
  typedef Eigen::Matrix<double, ZDIM, ZDIM, Eigen::RowMajor> ZZM;
  typedef Eigen::Matrix<double, ZDIM, DIM, Eigen::RowMajor> ZDM;
  typedef Eigen::Matrix<double, Eigen::Dynamic, EDIM, Eigen::RowMajor> XEM;
  //typedef Eigen::Matrix<double, EDIM, ZDIM, Eigen::RowMajor> EZM;
  typedef Eigen::Matrix<double, Eigen::Dynamic, 1> X1M;
  typedef Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> XXM;

  double in_hx[ZDIM] = {0};
  double in_H[ZDIM * DIM] = {0};
  double in_H_mod[EDIM * DIM] = {0};
  double delta_x[EDIM] = {0};
  double x_new[DIM] = {0};


  // state x, P
  Eigen::Matrix<double, ZDIM, 1> z(in_z);
  EEM P(in_P);
  ZZM pre_R(in_R);

  // functions from sympy
  h_fun(in_x, in_ea, in_hx);
  H_fun(in_x, in_ea, in_H);
  ZDM pre_H(in_H);

  // get y (y = z - hx)
  Eigen::Matrix<double, ZDIM, 1> pre_y(in_hx); pre_y = z - pre_y;
  X1M y; XXM H; XXM R;
  if (Hea_fun){
    typedef Eigen::Matrix<double, ZDIM, EADIM, Eigen::RowMajor> ZAM;
    double in_Hea[ZDIM * EADIM] = {0};
    Hea_fun(in_x, in_ea, in_Hea);
    ZAM Hea(in_Hea);
    XXM A = Hea.transpose().fullPivLu().kernel();


    y = A.transpose() * pre_y;
    H = A.transpose() * pre_H;
    R = A.transpose() * pre_R * A;
  } else {
    y = pre_y;
    H = pre_H;
    R = pre_R;
  }
  // get modified H
  H_mod_fun(in_x, in_H_mod);
  DEM H_mod(in_H_mod);
  XEM H_err = H * H_mod;

  // Do mahalobis distance test
  if (MAHA_TEST){
    XXM a = (H_err * P * H_err.transpose() + R).inverse();
    double maha_dist = y.transpose() * a * y;
    if (maha_dist > MAHA_THRESHOLD){
      R = 1.0e16 * R;
    }
  }

  // Outlier resilient weighting
  double weight = 1;//(1.5)/(1 + y.squaredNorm()/R.sum());

  // kalman gains and I_KH
  XXM S = ((H_err * P) * H_err.transpose()) + R/weight;
  XEM KT = S.fullPivLu().solve(H_err * P.transpose());
  //EZM K = KT.transpose(); TODO: WHY DOES THIS NOT COMPILE?
  //EZM K = S.fullPivLu().solve(H_err * P.transpose()).transpose();
  //std::cout << "Here is the matrix rot:\n" << K << std::endl;
  EEM I_KH = Eigen::Matrix<double, EDIM, EDIM>::Identity() - (KT.transpose() * H_err);

  // update state by injecting dx
  Eigen::Matrix<double, EDIM, 1> dx(delta_x);
  dx  = (KT.transpose() * y);
  memcpy(delta_x, dx.data(), EDIM * sizeof(double));
  err_fun(in_x, delta_x, x_new);
  Eigen::Matrix<double, DIM, 1> x(x_new);

  // update cov
  P = ((I_KH * P) * I_KH.transpose()) + ((KT.transpose() * R) * KT);

  // copy out state
  memcpy(in_x, x.data(), DIM * sizeof(double));
  memcpy(in_P, P.data(), EDIM * EDIM * sizeof(double));
  memcpy(in_z, y.data(), y.rows() * sizeof(double));
}




}
extern "C" {

void car_update_25(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea) {
  update<1, 3, 0>(in_x, in_P, h_25, H_25, NULL, in_z, in_R, in_ea, MAHA_THRESH_25);
}
void car_update_24(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea) {
  update<2, 3, 0>(in_x, in_P, h_24, H_24, NULL, in_z, in_R, in_ea, MAHA_THRESH_24);
}
void car_update_30(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea) {
  update<1, 3, 0>(in_x, in_P, h_30, H_30, NULL, in_z, in_R, in_ea, MAHA_THRESH_30);
}
void car_update_26(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea) {
  update<1, 3, 0>(in_x, in_P, h_26, H_26, NULL, in_z, in_R, in_ea, MAHA_THRESH_26);
}
void car_update_27(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea) {
  update<1, 3, 0>(in_x, in_P, h_27, H_27, NULL, in_z, in_R, in_ea, MAHA_THRESH_27);
}
void car_update_29(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea) {
  update<1, 3, 0>(in_x, in_P, h_29, H_29, NULL, in_z, in_R, in_ea, MAHA_THRESH_29);
}
void car_update_28(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea) {
  update<1, 3, 0>(in_x, in_P, h_28, H_28, NULL, in_z, in_R, in_ea, MAHA_THRESH_28);
}
void car_update_31(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea) {
  update<1, 3, 0>(in_x, in_P, h_31, H_31, NULL, in_z, in_R, in_ea, MAHA_THRESH_31);
}
void car_err_fun(double *nom_x, double *delta_x, double *out_6562100346234391855) {
  err_fun(nom_x, delta_x, out_6562100346234391855);
}
void car_inv_err_fun(double *nom_x, double *true_x, double *out_1658496494082039444) {
  inv_err_fun(nom_x, true_x, out_1658496494082039444);
}
void car_H_mod_fun(double *state, double *out_7914662064038449803) {
  H_mod_fun(state, out_7914662064038449803);
}
void car_f_fun(double *state, double dt, double *out_404635307910563028) {
  f_fun(state,  dt, out_404635307910563028);
}
void car_F_fun(double *state, double dt, double *out_8418439081398380399) {
  F_fun(state,  dt, out_8418439081398380399);
}
void car_h_25(double *state, double *unused, double *out_4330158913158332300) {
  h_25(state, unused, out_4330158913158332300);
}
void car_H_25(double *state, double *unused, double *out_4391681414048958126) {
  H_25(state, unused, out_4391681414048958126);
}
void car_h_24(double *state, double *unused, double *out_3656148445092037640) {
  h_24(state, unused, out_3656148445092037640);
}
void car_H_24(double *state, double *unused, double *out_2978653166010549289) {
  H_24(state, unused, out_2978653166010549289);
}
void car_h_30(double *state, double *unused, double *out_692709384904309950) {
  h_30(state, unused, out_692709384904309950);
}
void car_H_30(double *state, double *unused, double *out_1873348455541709499) {
  H_30(state, unused, out_1873348455541709499);
}
void car_h_26(double *state, double *unused, double *out_6310053318888755829) {
  h_26(state, unused, out_6310053318888755829);
}
void car_H_26(double *state, double *unused, double *out_8133184732923014350) {
  H_26(state, unused, out_8133184732923014350);
}
void car_h_27(double *state, double *unused, double *out_4258003768646509108) {
  h_27(state, unused, out_4258003768646509108);
}
void car_H_27(double *state, double *unused, double *out_350245615642233718) {
  H_27(state, unused, out_350245615642233718);
}
void car_h_29(double *state, double *unused, double *out_4533197830931014997) {
  h_29(state, unused, out_4533197830931014997);
}
void car_H_29(double *state, double *unused, double *out_1363117111227317315) {
  H_29(state, unused, out_1363117111227317315);
}
void car_h_28(double *state, double *unused, double *out_8310454817504327420) {
  h_28(state, unused, out_8310454817504327420);
}
void car_H_28(double *state, double *unused, double *out_6445516128296847889) {
  H_28(state, unused, out_6445516128296847889);
}
void car_h_31(double *state, double *unused, double *out_4605352975442838189) {
  h_31(state, unused, out_4605352975442838189);
}
void car_H_31(double *state, double *unused, double *out_8759392835156365826) {
  H_31(state, unused, out_8759392835156365826);
}
void car_predict(double *in_x, double *in_P, double *in_Q, double dt) {
  predict(in_x, in_P, in_Q, dt);
}
void car_set_mass(double x) {
  set_mass(x);
}
void car_set_rotational_inertia(double x) {
  set_rotational_inertia(x);
}
void car_set_center_to_front(double x) {
  set_center_to_front(x);
}
void car_set_center_to_rear(double x) {
  set_center_to_rear(x);
}
void car_set_stiffness_front(double x) {
  set_stiffness_front(x);
}
void car_set_stiffness_rear(double x) {
  set_stiffness_rear(x);
}
}

const EKF car = {
  .name = "car",
  .kinds = { 25, 24, 30, 26, 27, 29, 28, 31 },
  .feature_kinds = {  },
  .f_fun = car_f_fun,
  .F_fun = car_F_fun,
  .err_fun = car_err_fun,
  .inv_err_fun = car_inv_err_fun,
  .H_mod_fun = car_H_mod_fun,
  .predict = car_predict,
  .hs = {
    { 25, car_h_25 },
    { 24, car_h_24 },
    { 30, car_h_30 },
    { 26, car_h_26 },
    { 27, car_h_27 },
    { 29, car_h_29 },
    { 28, car_h_28 },
    { 31, car_h_31 },
  },
  .Hs = {
    { 25, car_H_25 },
    { 24, car_H_24 },
    { 30, car_H_30 },
    { 26, car_H_26 },
    { 27, car_H_27 },
    { 29, car_H_29 },
    { 28, car_H_28 },
    { 31, car_H_31 },
  },
  .updates = {
    { 25, car_update_25 },
    { 24, car_update_24 },
    { 30, car_update_30 },
    { 26, car_update_26 },
    { 27, car_update_27 },
    { 29, car_update_29 },
    { 28, car_update_28 },
    { 31, car_update_31 },
  },
  .Hes = {
  },
  .sets = {
    { "mass", car_set_mass },
    { "rotational_inertia", car_set_rotational_inertia },
    { "center_to_front", car_set_center_to_front },
    { "center_to_rear", car_set_center_to_rear },
    { "stiffness_front", car_set_stiffness_front },
    { "stiffness_rear", car_set_stiffness_rear },
  },
  .extra_routines = {
  },
};

ekf_lib_init(car)
