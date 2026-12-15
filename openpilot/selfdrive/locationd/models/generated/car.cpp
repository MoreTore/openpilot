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
void err_fun(double *nom_x, double *delta_x, double *out_4078307981276934831) {
   out_4078307981276934831[0] = delta_x[0] + nom_x[0];
   out_4078307981276934831[1] = delta_x[1] + nom_x[1];
   out_4078307981276934831[2] = delta_x[2] + nom_x[2];
   out_4078307981276934831[3] = delta_x[3] + nom_x[3];
   out_4078307981276934831[4] = delta_x[4] + nom_x[4];
   out_4078307981276934831[5] = delta_x[5] + nom_x[5];
   out_4078307981276934831[6] = delta_x[6] + nom_x[6];
   out_4078307981276934831[7] = delta_x[7] + nom_x[7];
   out_4078307981276934831[8] = delta_x[8] + nom_x[8];
}
void inv_err_fun(double *nom_x, double *true_x, double *out_4979309399403266671) {
   out_4979309399403266671[0] = -nom_x[0] + true_x[0];
   out_4979309399403266671[1] = -nom_x[1] + true_x[1];
   out_4979309399403266671[2] = -nom_x[2] + true_x[2];
   out_4979309399403266671[3] = -nom_x[3] + true_x[3];
   out_4979309399403266671[4] = -nom_x[4] + true_x[4];
   out_4979309399403266671[5] = -nom_x[5] + true_x[5];
   out_4979309399403266671[6] = -nom_x[6] + true_x[6];
   out_4979309399403266671[7] = -nom_x[7] + true_x[7];
   out_4979309399403266671[8] = -nom_x[8] + true_x[8];
}
void H_mod_fun(double *state, double *out_230125604765041968) {
   out_230125604765041968[0] = 1.0;
   out_230125604765041968[1] = 0.0;
   out_230125604765041968[2] = 0.0;
   out_230125604765041968[3] = 0.0;
   out_230125604765041968[4] = 0.0;
   out_230125604765041968[5] = 0.0;
   out_230125604765041968[6] = 0.0;
   out_230125604765041968[7] = 0.0;
   out_230125604765041968[8] = 0.0;
   out_230125604765041968[9] = 0.0;
   out_230125604765041968[10] = 1.0;
   out_230125604765041968[11] = 0.0;
   out_230125604765041968[12] = 0.0;
   out_230125604765041968[13] = 0.0;
   out_230125604765041968[14] = 0.0;
   out_230125604765041968[15] = 0.0;
   out_230125604765041968[16] = 0.0;
   out_230125604765041968[17] = 0.0;
   out_230125604765041968[18] = 0.0;
   out_230125604765041968[19] = 0.0;
   out_230125604765041968[20] = 1.0;
   out_230125604765041968[21] = 0.0;
   out_230125604765041968[22] = 0.0;
   out_230125604765041968[23] = 0.0;
   out_230125604765041968[24] = 0.0;
   out_230125604765041968[25] = 0.0;
   out_230125604765041968[26] = 0.0;
   out_230125604765041968[27] = 0.0;
   out_230125604765041968[28] = 0.0;
   out_230125604765041968[29] = 0.0;
   out_230125604765041968[30] = 1.0;
   out_230125604765041968[31] = 0.0;
   out_230125604765041968[32] = 0.0;
   out_230125604765041968[33] = 0.0;
   out_230125604765041968[34] = 0.0;
   out_230125604765041968[35] = 0.0;
   out_230125604765041968[36] = 0.0;
   out_230125604765041968[37] = 0.0;
   out_230125604765041968[38] = 0.0;
   out_230125604765041968[39] = 0.0;
   out_230125604765041968[40] = 1.0;
   out_230125604765041968[41] = 0.0;
   out_230125604765041968[42] = 0.0;
   out_230125604765041968[43] = 0.0;
   out_230125604765041968[44] = 0.0;
   out_230125604765041968[45] = 0.0;
   out_230125604765041968[46] = 0.0;
   out_230125604765041968[47] = 0.0;
   out_230125604765041968[48] = 0.0;
   out_230125604765041968[49] = 0.0;
   out_230125604765041968[50] = 1.0;
   out_230125604765041968[51] = 0.0;
   out_230125604765041968[52] = 0.0;
   out_230125604765041968[53] = 0.0;
   out_230125604765041968[54] = 0.0;
   out_230125604765041968[55] = 0.0;
   out_230125604765041968[56] = 0.0;
   out_230125604765041968[57] = 0.0;
   out_230125604765041968[58] = 0.0;
   out_230125604765041968[59] = 0.0;
   out_230125604765041968[60] = 1.0;
   out_230125604765041968[61] = 0.0;
   out_230125604765041968[62] = 0.0;
   out_230125604765041968[63] = 0.0;
   out_230125604765041968[64] = 0.0;
   out_230125604765041968[65] = 0.0;
   out_230125604765041968[66] = 0.0;
   out_230125604765041968[67] = 0.0;
   out_230125604765041968[68] = 0.0;
   out_230125604765041968[69] = 0.0;
   out_230125604765041968[70] = 1.0;
   out_230125604765041968[71] = 0.0;
   out_230125604765041968[72] = 0.0;
   out_230125604765041968[73] = 0.0;
   out_230125604765041968[74] = 0.0;
   out_230125604765041968[75] = 0.0;
   out_230125604765041968[76] = 0.0;
   out_230125604765041968[77] = 0.0;
   out_230125604765041968[78] = 0.0;
   out_230125604765041968[79] = 0.0;
   out_230125604765041968[80] = 1.0;
}
void f_fun(double *state, double dt, double *out_5124430349481743272) {
   out_5124430349481743272[0] = state[0];
   out_5124430349481743272[1] = state[1];
   out_5124430349481743272[2] = state[2];
   out_5124430349481743272[3] = state[3];
   out_5124430349481743272[4] = state[4];
   out_5124430349481743272[5] = dt*((-state[4] + (-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/(mass*state[4]))*state[6] - 9.8100000000000005*state[8] + stiffness_front*(-state[2] - state[3] + state[7])*state[0]/(mass*state[1]) + (-stiffness_front*state[0] - stiffness_rear*state[0])*state[5]/(mass*state[4])) + state[5];
   out_5124430349481743272[6] = dt*(center_to_front*stiffness_front*(-state[2] - state[3] + state[7])*state[0]/(rotational_inertia*state[1]) + (-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])*state[5]/(rotational_inertia*state[4]) + (-pow(center_to_front, 2)*stiffness_front*state[0] - pow(center_to_rear, 2)*stiffness_rear*state[0])*state[6]/(rotational_inertia*state[4])) + state[6];
   out_5124430349481743272[7] = state[7];
   out_5124430349481743272[8] = state[8];
}
void F_fun(double *state, double dt, double *out_3247168155662043151) {
   out_3247168155662043151[0] = 1;
   out_3247168155662043151[1] = 0;
   out_3247168155662043151[2] = 0;
   out_3247168155662043151[3] = 0;
   out_3247168155662043151[4] = 0;
   out_3247168155662043151[5] = 0;
   out_3247168155662043151[6] = 0;
   out_3247168155662043151[7] = 0;
   out_3247168155662043151[8] = 0;
   out_3247168155662043151[9] = 0;
   out_3247168155662043151[10] = 1;
   out_3247168155662043151[11] = 0;
   out_3247168155662043151[12] = 0;
   out_3247168155662043151[13] = 0;
   out_3247168155662043151[14] = 0;
   out_3247168155662043151[15] = 0;
   out_3247168155662043151[16] = 0;
   out_3247168155662043151[17] = 0;
   out_3247168155662043151[18] = 0;
   out_3247168155662043151[19] = 0;
   out_3247168155662043151[20] = 1;
   out_3247168155662043151[21] = 0;
   out_3247168155662043151[22] = 0;
   out_3247168155662043151[23] = 0;
   out_3247168155662043151[24] = 0;
   out_3247168155662043151[25] = 0;
   out_3247168155662043151[26] = 0;
   out_3247168155662043151[27] = 0;
   out_3247168155662043151[28] = 0;
   out_3247168155662043151[29] = 0;
   out_3247168155662043151[30] = 1;
   out_3247168155662043151[31] = 0;
   out_3247168155662043151[32] = 0;
   out_3247168155662043151[33] = 0;
   out_3247168155662043151[34] = 0;
   out_3247168155662043151[35] = 0;
   out_3247168155662043151[36] = 0;
   out_3247168155662043151[37] = 0;
   out_3247168155662043151[38] = 0;
   out_3247168155662043151[39] = 0;
   out_3247168155662043151[40] = 1;
   out_3247168155662043151[41] = 0;
   out_3247168155662043151[42] = 0;
   out_3247168155662043151[43] = 0;
   out_3247168155662043151[44] = 0;
   out_3247168155662043151[45] = dt*(stiffness_front*(-state[2] - state[3] + state[7])/(mass*state[1]) + (-stiffness_front - stiffness_rear)*state[5]/(mass*state[4]) + (-center_to_front*stiffness_front + center_to_rear*stiffness_rear)*state[6]/(mass*state[4]));
   out_3247168155662043151[46] = -dt*stiffness_front*(-state[2] - state[3] + state[7])*state[0]/(mass*pow(state[1], 2));
   out_3247168155662043151[47] = -dt*stiffness_front*state[0]/(mass*state[1]);
   out_3247168155662043151[48] = -dt*stiffness_front*state[0]/(mass*state[1]);
   out_3247168155662043151[49] = dt*((-1 - (-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/(mass*pow(state[4], 2)))*state[6] - (-stiffness_front*state[0] - stiffness_rear*state[0])*state[5]/(mass*pow(state[4], 2)));
   out_3247168155662043151[50] = dt*(-stiffness_front*state[0] - stiffness_rear*state[0])/(mass*state[4]) + 1;
   out_3247168155662043151[51] = dt*(-state[4] + (-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/(mass*state[4]));
   out_3247168155662043151[52] = dt*stiffness_front*state[0]/(mass*state[1]);
   out_3247168155662043151[53] = -9.8100000000000005*dt;
   out_3247168155662043151[54] = dt*(center_to_front*stiffness_front*(-state[2] - state[3] + state[7])/(rotational_inertia*state[1]) + (-center_to_front*stiffness_front + center_to_rear*stiffness_rear)*state[5]/(rotational_inertia*state[4]) + (-pow(center_to_front, 2)*stiffness_front - pow(center_to_rear, 2)*stiffness_rear)*state[6]/(rotational_inertia*state[4]));
   out_3247168155662043151[55] = -center_to_front*dt*stiffness_front*(-state[2] - state[3] + state[7])*state[0]/(rotational_inertia*pow(state[1], 2));
   out_3247168155662043151[56] = -center_to_front*dt*stiffness_front*state[0]/(rotational_inertia*state[1]);
   out_3247168155662043151[57] = -center_to_front*dt*stiffness_front*state[0]/(rotational_inertia*state[1]);
   out_3247168155662043151[58] = dt*(-(-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])*state[5]/(rotational_inertia*pow(state[4], 2)) - (-pow(center_to_front, 2)*stiffness_front*state[0] - pow(center_to_rear, 2)*stiffness_rear*state[0])*state[6]/(rotational_inertia*pow(state[4], 2)));
   out_3247168155662043151[59] = dt*(-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/(rotational_inertia*state[4]);
   out_3247168155662043151[60] = dt*(-pow(center_to_front, 2)*stiffness_front*state[0] - pow(center_to_rear, 2)*stiffness_rear*state[0])/(rotational_inertia*state[4]) + 1;
   out_3247168155662043151[61] = center_to_front*dt*stiffness_front*state[0]/(rotational_inertia*state[1]);
   out_3247168155662043151[62] = 0;
   out_3247168155662043151[63] = 0;
   out_3247168155662043151[64] = 0;
   out_3247168155662043151[65] = 0;
   out_3247168155662043151[66] = 0;
   out_3247168155662043151[67] = 0;
   out_3247168155662043151[68] = 0;
   out_3247168155662043151[69] = 0;
   out_3247168155662043151[70] = 1;
   out_3247168155662043151[71] = 0;
   out_3247168155662043151[72] = 0;
   out_3247168155662043151[73] = 0;
   out_3247168155662043151[74] = 0;
   out_3247168155662043151[75] = 0;
   out_3247168155662043151[76] = 0;
   out_3247168155662043151[77] = 0;
   out_3247168155662043151[78] = 0;
   out_3247168155662043151[79] = 0;
   out_3247168155662043151[80] = 1;
}
void h_25(double *state, double *unused, double *out_937783759770845238) {
   out_937783759770845238[0] = state[6];
}
void H_25(double *state, double *unused, double *out_3753106254754533645) {
   out_3753106254754533645[0] = 0;
   out_3753106254754533645[1] = 0;
   out_3753106254754533645[2] = 0;
   out_3753106254754533645[3] = 0;
   out_3753106254754533645[4] = 0;
   out_3753106254754533645[5] = 0;
   out_3753106254754533645[6] = 1;
   out_3753106254754533645[7] = 0;
   out_3753106254754533645[8] = 0;
}
void h_24(double *state, double *unused, double *out_6999214501237024037) {
   out_6999214501237024037[0] = state[4];
   out_6999214501237024037[1] = state[5];
}
void H_24(double *state, double *unused, double *out_1580456655749034079) {
   out_1580456655749034079[0] = 0;
   out_1580456655749034079[1] = 0;
   out_1580456655749034079[2] = 0;
   out_1580456655749034079[3] = 0;
   out_1580456655749034079[4] = 1;
   out_1580456655749034079[5] = 0;
   out_1580456655749034079[6] = 0;
   out_1580456655749034079[7] = 0;
   out_1580456655749034079[8] = 0;
   out_1580456655749034079[9] = 0;
   out_1580456655749034079[10] = 0;
   out_1580456655749034079[11] = 0;
   out_1580456655749034079[12] = 0;
   out_1580456655749034079[13] = 0;
   out_1580456655749034079[14] = 1;
   out_1580456655749034079[15] = 0;
   out_1580456655749034079[16] = 0;
   out_1580456655749034079[17] = 0;
}
void h_30(double *state, double *unused, double *out_7708618986121196174) {
   out_7708618986121196174[0] = state[4];
}
void H_30(double *state, double *unused, double *out_7776947477463401216) {
   out_7776947477463401216[0] = 0;
   out_7776947477463401216[1] = 0;
   out_7776947477463401216[2] = 0;
   out_7776947477463401216[3] = 0;
   out_7776947477463401216[4] = 1;
   out_7776947477463401216[5] = 0;
   out_7776947477463401216[6] = 0;
   out_7776947477463401216[7] = 0;
   out_7776947477463401216[8] = 0;
}
void h_26(double *state, double *unused, double *out_2142517802060686309) {
   out_2142517802060686309[0] = state[7];
}
void H_26(double *state, double *unused, double *out_11602935880477421) {
   out_11602935880477421[0] = 0;
   out_11602935880477421[1] = 0;
   out_11602935880477421[2] = 0;
   out_11602935880477421[3] = 0;
   out_11602935880477421[4] = 0;
   out_11602935880477421[5] = 0;
   out_11602935880477421[6] = 0;
   out_11602935880477421[7] = 1;
   out_11602935880477421[8] = 0;
}
void h_27(double *state, double *unused, double *out_4063889507890000407) {
   out_4063889507890000407[0] = state[3];
}
void H_27(double *state, double *unused, double *out_1449003995810868664) {
   out_1449003995810868664[0] = 0;
   out_1449003995810868664[1] = 0;
   out_1449003995810868664[2] = 0;
   out_1449003995810868664[3] = 1;
   out_1449003995810868664[4] = 0;
   out_1449003995810868664[5] = 0;
   out_1449003995810868664[6] = 0;
   out_1449003995810868664[7] = 0;
   out_1449003995810868664[8] = 0;
}
void h_29(double *state, double *unused, double *out_7925572984318502059) {
   out_7925572984318502059[0] = state[1];
}
void H_29(double *state, double *unused, double *out_264358731058682369) {
   out_264358731058682369[0] = 0;
   out_264358731058682369[1] = 1;
   out_264358731058682369[2] = 0;
   out_264358731058682369[3] = 0;
   out_264358731058682369[4] = 0;
   out_264358731058682369[5] = 0;
   out_264358731058682369[6] = 0;
   out_264358731058682369[7] = 0;
   out_264358731058682369[8] = 0;
}
void h_28(double *state, double *unused, double *out_2373441673154319447) {
   out_2373441673154319447[0] = state[0];
}
void H_28(double *state, double *unused, double *out_1699271540506643882) {
   out_1699271540506643882[0] = 1;
   out_1699271540506643882[1] = 0;
   out_1699271540506643882[2] = 0;
   out_1699271540506643882[3] = 0;
   out_1699271540506643882[4] = 0;
   out_1699271540506643882[5] = 0;
   out_1699271540506643882[6] = 0;
   out_1699271540506643882[7] = 0;
   out_1699271540506643882[8] = 0;
}
void h_31(double *state, double *unused, double *out_512847632858037929) {
   out_512847632858037929[0] = state[8];
}
void H_31(double *state, double *unused, double *out_3783752216631494073) {
   out_3783752216631494073[0] = 0;
   out_3783752216631494073[1] = 0;
   out_3783752216631494073[2] = 0;
   out_3783752216631494073[3] = 0;
   out_3783752216631494073[4] = 0;
   out_3783752216631494073[5] = 0;
   out_3783752216631494073[6] = 0;
   out_3783752216631494073[7] = 0;
   out_3783752216631494073[8] = 1;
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
void car_err_fun(double *nom_x, double *delta_x, double *out_4078307981276934831) {
  err_fun(nom_x, delta_x, out_4078307981276934831);
}
void car_inv_err_fun(double *nom_x, double *true_x, double *out_4979309399403266671) {
  inv_err_fun(nom_x, true_x, out_4979309399403266671);
}
void car_H_mod_fun(double *state, double *out_230125604765041968) {
  H_mod_fun(state, out_230125604765041968);
}
void car_f_fun(double *state, double dt, double *out_5124430349481743272) {
  f_fun(state,  dt, out_5124430349481743272);
}
void car_F_fun(double *state, double dt, double *out_3247168155662043151) {
  F_fun(state,  dt, out_3247168155662043151);
}
void car_h_25(double *state, double *unused, double *out_937783759770845238) {
  h_25(state, unused, out_937783759770845238);
}
void car_H_25(double *state, double *unused, double *out_3753106254754533645) {
  H_25(state, unused, out_3753106254754533645);
}
void car_h_24(double *state, double *unused, double *out_6999214501237024037) {
  h_24(state, unused, out_6999214501237024037);
}
void car_H_24(double *state, double *unused, double *out_1580456655749034079) {
  H_24(state, unused, out_1580456655749034079);
}
void car_h_30(double *state, double *unused, double *out_7708618986121196174) {
  h_30(state, unused, out_7708618986121196174);
}
void car_H_30(double *state, double *unused, double *out_7776947477463401216) {
  H_30(state, unused, out_7776947477463401216);
}
void car_h_26(double *state, double *unused, double *out_2142517802060686309) {
  h_26(state, unused, out_2142517802060686309);
}
void car_H_26(double *state, double *unused, double *out_11602935880477421) {
  H_26(state, unused, out_11602935880477421);
}
void car_h_27(double *state, double *unused, double *out_4063889507890000407) {
  h_27(state, unused, out_4063889507890000407);
}
void car_H_27(double *state, double *unused, double *out_1449003995810868664) {
  H_27(state, unused, out_1449003995810868664);
}
void car_h_29(double *state, double *unused, double *out_7925572984318502059) {
  h_29(state, unused, out_7925572984318502059);
}
void car_H_29(double *state, double *unused, double *out_264358731058682369) {
  H_29(state, unused, out_264358731058682369);
}
void car_h_28(double *state, double *unused, double *out_2373441673154319447) {
  h_28(state, unused, out_2373441673154319447);
}
void car_H_28(double *state, double *unused, double *out_1699271540506643882) {
  H_28(state, unused, out_1699271540506643882);
}
void car_h_31(double *state, double *unused, double *out_512847632858037929) {
  h_31(state, unused, out_512847632858037929);
}
void car_H_31(double *state, double *unused, double *out_3783752216631494073) {
  H_31(state, unused, out_3783752216631494073);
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
