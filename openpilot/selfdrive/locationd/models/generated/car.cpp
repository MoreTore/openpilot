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
void err_fun(double *nom_x, double *delta_x, double *out_2805878631757832843) {
   out_2805878631757832843[0] = delta_x[0] + nom_x[0];
   out_2805878631757832843[1] = delta_x[1] + nom_x[1];
   out_2805878631757832843[2] = delta_x[2] + nom_x[2];
   out_2805878631757832843[3] = delta_x[3] + nom_x[3];
   out_2805878631757832843[4] = delta_x[4] + nom_x[4];
   out_2805878631757832843[5] = delta_x[5] + nom_x[5];
   out_2805878631757832843[6] = delta_x[6] + nom_x[6];
   out_2805878631757832843[7] = delta_x[7] + nom_x[7];
   out_2805878631757832843[8] = delta_x[8] + nom_x[8];
}
void inv_err_fun(double *nom_x, double *true_x, double *out_5929054462429676156) {
   out_5929054462429676156[0] = -nom_x[0] + true_x[0];
   out_5929054462429676156[1] = -nom_x[1] + true_x[1];
   out_5929054462429676156[2] = -nom_x[2] + true_x[2];
   out_5929054462429676156[3] = -nom_x[3] + true_x[3];
   out_5929054462429676156[4] = -nom_x[4] + true_x[4];
   out_5929054462429676156[5] = -nom_x[5] + true_x[5];
   out_5929054462429676156[6] = -nom_x[6] + true_x[6];
   out_5929054462429676156[7] = -nom_x[7] + true_x[7];
   out_5929054462429676156[8] = -nom_x[8] + true_x[8];
}
void H_mod_fun(double *state, double *out_3149674235787527196) {
   out_3149674235787527196[0] = 1.0;
   out_3149674235787527196[1] = 0.0;
   out_3149674235787527196[2] = 0.0;
   out_3149674235787527196[3] = 0.0;
   out_3149674235787527196[4] = 0.0;
   out_3149674235787527196[5] = 0.0;
   out_3149674235787527196[6] = 0.0;
   out_3149674235787527196[7] = 0.0;
   out_3149674235787527196[8] = 0.0;
   out_3149674235787527196[9] = 0.0;
   out_3149674235787527196[10] = 1.0;
   out_3149674235787527196[11] = 0.0;
   out_3149674235787527196[12] = 0.0;
   out_3149674235787527196[13] = 0.0;
   out_3149674235787527196[14] = 0.0;
   out_3149674235787527196[15] = 0.0;
   out_3149674235787527196[16] = 0.0;
   out_3149674235787527196[17] = 0.0;
   out_3149674235787527196[18] = 0.0;
   out_3149674235787527196[19] = 0.0;
   out_3149674235787527196[20] = 1.0;
   out_3149674235787527196[21] = 0.0;
   out_3149674235787527196[22] = 0.0;
   out_3149674235787527196[23] = 0.0;
   out_3149674235787527196[24] = 0.0;
   out_3149674235787527196[25] = 0.0;
   out_3149674235787527196[26] = 0.0;
   out_3149674235787527196[27] = 0.0;
   out_3149674235787527196[28] = 0.0;
   out_3149674235787527196[29] = 0.0;
   out_3149674235787527196[30] = 1.0;
   out_3149674235787527196[31] = 0.0;
   out_3149674235787527196[32] = 0.0;
   out_3149674235787527196[33] = 0.0;
   out_3149674235787527196[34] = 0.0;
   out_3149674235787527196[35] = 0.0;
   out_3149674235787527196[36] = 0.0;
   out_3149674235787527196[37] = 0.0;
   out_3149674235787527196[38] = 0.0;
   out_3149674235787527196[39] = 0.0;
   out_3149674235787527196[40] = 1.0;
   out_3149674235787527196[41] = 0.0;
   out_3149674235787527196[42] = 0.0;
   out_3149674235787527196[43] = 0.0;
   out_3149674235787527196[44] = 0.0;
   out_3149674235787527196[45] = 0.0;
   out_3149674235787527196[46] = 0.0;
   out_3149674235787527196[47] = 0.0;
   out_3149674235787527196[48] = 0.0;
   out_3149674235787527196[49] = 0.0;
   out_3149674235787527196[50] = 1.0;
   out_3149674235787527196[51] = 0.0;
   out_3149674235787527196[52] = 0.0;
   out_3149674235787527196[53] = 0.0;
   out_3149674235787527196[54] = 0.0;
   out_3149674235787527196[55] = 0.0;
   out_3149674235787527196[56] = 0.0;
   out_3149674235787527196[57] = 0.0;
   out_3149674235787527196[58] = 0.0;
   out_3149674235787527196[59] = 0.0;
   out_3149674235787527196[60] = 1.0;
   out_3149674235787527196[61] = 0.0;
   out_3149674235787527196[62] = 0.0;
   out_3149674235787527196[63] = 0.0;
   out_3149674235787527196[64] = 0.0;
   out_3149674235787527196[65] = 0.0;
   out_3149674235787527196[66] = 0.0;
   out_3149674235787527196[67] = 0.0;
   out_3149674235787527196[68] = 0.0;
   out_3149674235787527196[69] = 0.0;
   out_3149674235787527196[70] = 1.0;
   out_3149674235787527196[71] = 0.0;
   out_3149674235787527196[72] = 0.0;
   out_3149674235787527196[73] = 0.0;
   out_3149674235787527196[74] = 0.0;
   out_3149674235787527196[75] = 0.0;
   out_3149674235787527196[76] = 0.0;
   out_3149674235787527196[77] = 0.0;
   out_3149674235787527196[78] = 0.0;
   out_3149674235787527196[79] = 0.0;
   out_3149674235787527196[80] = 1.0;
}
void f_fun(double *state, double dt, double *out_2198601690984693557) {
   out_2198601690984693557[0] = state[0];
   out_2198601690984693557[1] = state[1];
   out_2198601690984693557[2] = state[2];
   out_2198601690984693557[3] = state[3];
   out_2198601690984693557[4] = state[4];
   out_2198601690984693557[5] = dt*((-state[4] + (-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/(mass*state[4]))*state[6] - 9.8100000000000005*state[8] + stiffness_front*(-state[2] - state[3] + state[7])*state[0]/(mass*state[1]) + (-stiffness_front*state[0] - stiffness_rear*state[0])*state[5]/(mass*state[4])) + state[5];
   out_2198601690984693557[6] = dt*(center_to_front*stiffness_front*(-state[2] - state[3] + state[7])*state[0]/(rotational_inertia*state[1]) + (-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])*state[5]/(rotational_inertia*state[4]) + (-pow(center_to_front, 2)*stiffness_front*state[0] - pow(center_to_rear, 2)*stiffness_rear*state[0])*state[6]/(rotational_inertia*state[4])) + state[6];
   out_2198601690984693557[7] = state[7];
   out_2198601690984693557[8] = state[8];
}
void F_fun(double *state, double dt, double *out_5507412491800022747) {
   out_5507412491800022747[0] = 1;
   out_5507412491800022747[1] = 0;
   out_5507412491800022747[2] = 0;
   out_5507412491800022747[3] = 0;
   out_5507412491800022747[4] = 0;
   out_5507412491800022747[5] = 0;
   out_5507412491800022747[6] = 0;
   out_5507412491800022747[7] = 0;
   out_5507412491800022747[8] = 0;
   out_5507412491800022747[9] = 0;
   out_5507412491800022747[10] = 1;
   out_5507412491800022747[11] = 0;
   out_5507412491800022747[12] = 0;
   out_5507412491800022747[13] = 0;
   out_5507412491800022747[14] = 0;
   out_5507412491800022747[15] = 0;
   out_5507412491800022747[16] = 0;
   out_5507412491800022747[17] = 0;
   out_5507412491800022747[18] = 0;
   out_5507412491800022747[19] = 0;
   out_5507412491800022747[20] = 1;
   out_5507412491800022747[21] = 0;
   out_5507412491800022747[22] = 0;
   out_5507412491800022747[23] = 0;
   out_5507412491800022747[24] = 0;
   out_5507412491800022747[25] = 0;
   out_5507412491800022747[26] = 0;
   out_5507412491800022747[27] = 0;
   out_5507412491800022747[28] = 0;
   out_5507412491800022747[29] = 0;
   out_5507412491800022747[30] = 1;
   out_5507412491800022747[31] = 0;
   out_5507412491800022747[32] = 0;
   out_5507412491800022747[33] = 0;
   out_5507412491800022747[34] = 0;
   out_5507412491800022747[35] = 0;
   out_5507412491800022747[36] = 0;
   out_5507412491800022747[37] = 0;
   out_5507412491800022747[38] = 0;
   out_5507412491800022747[39] = 0;
   out_5507412491800022747[40] = 1;
   out_5507412491800022747[41] = 0;
   out_5507412491800022747[42] = 0;
   out_5507412491800022747[43] = 0;
   out_5507412491800022747[44] = 0;
   out_5507412491800022747[45] = dt*(stiffness_front*(-state[2] - state[3] + state[7])/(mass*state[1]) + (-stiffness_front - stiffness_rear)*state[5]/(mass*state[4]) + (-center_to_front*stiffness_front + center_to_rear*stiffness_rear)*state[6]/(mass*state[4]));
   out_5507412491800022747[46] = -dt*stiffness_front*(-state[2] - state[3] + state[7])*state[0]/(mass*pow(state[1], 2));
   out_5507412491800022747[47] = -dt*stiffness_front*state[0]/(mass*state[1]);
   out_5507412491800022747[48] = -dt*stiffness_front*state[0]/(mass*state[1]);
   out_5507412491800022747[49] = dt*((-1 - (-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/(mass*pow(state[4], 2)))*state[6] - (-stiffness_front*state[0] - stiffness_rear*state[0])*state[5]/(mass*pow(state[4], 2)));
   out_5507412491800022747[50] = dt*(-stiffness_front*state[0] - stiffness_rear*state[0])/(mass*state[4]) + 1;
   out_5507412491800022747[51] = dt*(-state[4] + (-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/(mass*state[4]));
   out_5507412491800022747[52] = dt*stiffness_front*state[0]/(mass*state[1]);
   out_5507412491800022747[53] = -9.8100000000000005*dt;
   out_5507412491800022747[54] = dt*(center_to_front*stiffness_front*(-state[2] - state[3] + state[7])/(rotational_inertia*state[1]) + (-center_to_front*stiffness_front + center_to_rear*stiffness_rear)*state[5]/(rotational_inertia*state[4]) + (-pow(center_to_front, 2)*stiffness_front - pow(center_to_rear, 2)*stiffness_rear)*state[6]/(rotational_inertia*state[4]));
   out_5507412491800022747[55] = -center_to_front*dt*stiffness_front*(-state[2] - state[3] + state[7])*state[0]/(rotational_inertia*pow(state[1], 2));
   out_5507412491800022747[56] = -center_to_front*dt*stiffness_front*state[0]/(rotational_inertia*state[1]);
   out_5507412491800022747[57] = -center_to_front*dt*stiffness_front*state[0]/(rotational_inertia*state[1]);
   out_5507412491800022747[58] = dt*(-(-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])*state[5]/(rotational_inertia*pow(state[4], 2)) - (-pow(center_to_front, 2)*stiffness_front*state[0] - pow(center_to_rear, 2)*stiffness_rear*state[0])*state[6]/(rotational_inertia*pow(state[4], 2)));
   out_5507412491800022747[59] = dt*(-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/(rotational_inertia*state[4]);
   out_5507412491800022747[60] = dt*(-pow(center_to_front, 2)*stiffness_front*state[0] - pow(center_to_rear, 2)*stiffness_rear*state[0])/(rotational_inertia*state[4]) + 1;
   out_5507412491800022747[61] = center_to_front*dt*stiffness_front*state[0]/(rotational_inertia*state[1]);
   out_5507412491800022747[62] = 0;
   out_5507412491800022747[63] = 0;
   out_5507412491800022747[64] = 0;
   out_5507412491800022747[65] = 0;
   out_5507412491800022747[66] = 0;
   out_5507412491800022747[67] = 0;
   out_5507412491800022747[68] = 0;
   out_5507412491800022747[69] = 0;
   out_5507412491800022747[70] = 1;
   out_5507412491800022747[71] = 0;
   out_5507412491800022747[72] = 0;
   out_5507412491800022747[73] = 0;
   out_5507412491800022747[74] = 0;
   out_5507412491800022747[75] = 0;
   out_5507412491800022747[76] = 0;
   out_5507412491800022747[77] = 0;
   out_5507412491800022747[78] = 0;
   out_5507412491800022747[79] = 0;
   out_5507412491800022747[80] = 1;
}
void h_25(double *state, double *unused, double *out_8438673296932589783) {
   out_8438673296932589783[0] = state[6];
}
void H_25(double *state, double *unused, double *out_6672722874432892344) {
   out_6672722874432892344[0] = 0;
   out_6672722874432892344[1] = 0;
   out_6672722874432892344[2] = 0;
   out_6672722874432892344[3] = 0;
   out_6672722874432892344[4] = 0;
   out_6672722874432892344[5] = 0;
   out_6672722874432892344[6] = 1;
   out_6672722874432892344[7] = 0;
   out_6672722874432892344[8] = 0;
}
void h_24(double *state, double *unused, double *out_4680166683560039290) {
   out_4680166683560039290[0] = state[4];
   out_4680166683560039290[1] = state[5];
}
void H_24(double *state, double *unused, double *out_861337243410115379) {
   out_861337243410115379[0] = 0;
   out_861337243410115379[1] = 0;
   out_861337243410115379[2] = 0;
   out_861337243410115379[3] = 0;
   out_861337243410115379[4] = 1;
   out_861337243410115379[5] = 0;
   out_861337243410115379[6] = 0;
   out_861337243410115379[7] = 0;
   out_861337243410115379[8] = 0;
   out_861337243410115379[9] = 0;
   out_861337243410115379[10] = 0;
   out_861337243410115379[11] = 0;
   out_861337243410115379[12] = 0;
   out_861337243410115379[13] = 0;
   out_861337243410115379[14] = 1;
   out_861337243410115379[15] = 0;
   out_861337243410115379[16] = 0;
   out_861337243410115379[17] = 0;
}
void h_30(double *state, double *unused, double *out_8293153472711934812) {
   out_8293153472711934812[0] = state[4];
}
void H_30(double *state, double *unused, double *out_4154389915925643717) {
   out_4154389915925643717[0] = 0;
   out_4154389915925643717[1] = 0;
   out_4154389915925643717[2] = 0;
   out_4154389915925643717[3] = 0;
   out_4154389915925643717[4] = 1;
   out_4154389915925643717[5] = 0;
   out_4154389915925643717[6] = 0;
   out_4154389915925643717[7] = 0;
   out_4154389915925643717[8] = 0;
}
void h_26(double *state, double *unused, double *out_4404979351502752634) {
   out_4404979351502752634[0] = state[7];
}
void H_26(double *state, double *unused, double *out_8032517880402603048) {
   out_8032517880402603048[0] = 0;
   out_8032517880402603048[1] = 0;
   out_8032517880402603048[2] = 0;
   out_8032517880402603048[3] = 0;
   out_8032517880402603048[4] = 0;
   out_8032517880402603048[5] = 0;
   out_8032517880402603048[6] = 0;
   out_8032517880402603048[7] = 1;
   out_8032517880402603048[8] = 0;
}
void h_27(double *state, double *unused, double *out_3437000029271744138) {
   out_3437000029271744138[0] = state[3];
}
void H_27(double *state, double *unused, double *out_1930795844741700500) {
   out_1930795844741700500[0] = 0;
   out_1930795844741700500[1] = 0;
   out_1930795844741700500[2] = 0;
   out_1930795844741700500[3] = 1;
   out_1930795844741700500[4] = 0;
   out_1930795844741700500[5] = 0;
   out_1930795844741700500[6] = 0;
   out_1930795844741700500[7] = 0;
   out_1930795844741700500[8] = 0;
}
void h_29(double *state, double *unused, double *out_3150827897204551025) {
   out_3150827897204551025[0] = state[1];
}
void H_29(double *state, double *unused, double *out_3644158571611251533) {
   out_3644158571611251533[0] = 0;
   out_3644158571611251533[1] = 1;
   out_3644158571611251533[2] = 0;
   out_3644158571611251533[3] = 0;
   out_3644158571611251533[4] = 0;
   out_3644158571611251533[5] = 0;
   out_3644158571611251533[6] = 0;
   out_3644158571611251533[7] = 0;
   out_3644158571611251533[8] = 0;
}
void h_28(double *state, double *unused, double *out_1788907186563580809) {
   out_1788907186563580809[0] = state[0];
}
void H_28(double *state, double *unused, double *out_8726557588680782107) {
   out_8726557588680782107[0] = 1;
   out_8726557588680782107[1] = 0;
   out_8726557588680782107[2] = 0;
   out_8726557588680782107[3] = 0;
   out_8726557588680782107[4] = 0;
   out_8726557588680782107[5] = 0;
   out_8726557588680782107[6] = 0;
   out_8726557588680782107[7] = 0;
   out_8726557588680782107[8] = 0;
}
void h_31(double *state, double *unused, double *out_6370621248522939483) {
   out_6370621248522939483[0] = state[8];
}
void H_31(double *state, double *unused, double *out_6642076912555931916) {
   out_6642076912555931916[0] = 0;
   out_6642076912555931916[1] = 0;
   out_6642076912555931916[2] = 0;
   out_6642076912555931916[3] = 0;
   out_6642076912555931916[4] = 0;
   out_6642076912555931916[5] = 0;
   out_6642076912555931916[6] = 0;
   out_6642076912555931916[7] = 0;
   out_6642076912555931916[8] = 1;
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
void car_err_fun(double *nom_x, double *delta_x, double *out_2805878631757832843) {
  err_fun(nom_x, delta_x, out_2805878631757832843);
}
void car_inv_err_fun(double *nom_x, double *true_x, double *out_5929054462429676156) {
  inv_err_fun(nom_x, true_x, out_5929054462429676156);
}
void car_H_mod_fun(double *state, double *out_3149674235787527196) {
  H_mod_fun(state, out_3149674235787527196);
}
void car_f_fun(double *state, double dt, double *out_2198601690984693557) {
  f_fun(state,  dt, out_2198601690984693557);
}
void car_F_fun(double *state, double dt, double *out_5507412491800022747) {
  F_fun(state,  dt, out_5507412491800022747);
}
void car_h_25(double *state, double *unused, double *out_8438673296932589783) {
  h_25(state, unused, out_8438673296932589783);
}
void car_H_25(double *state, double *unused, double *out_6672722874432892344) {
  H_25(state, unused, out_6672722874432892344);
}
void car_h_24(double *state, double *unused, double *out_4680166683560039290) {
  h_24(state, unused, out_4680166683560039290);
}
void car_H_24(double *state, double *unused, double *out_861337243410115379) {
  H_24(state, unused, out_861337243410115379);
}
void car_h_30(double *state, double *unused, double *out_8293153472711934812) {
  h_30(state, unused, out_8293153472711934812);
}
void car_H_30(double *state, double *unused, double *out_4154389915925643717) {
  H_30(state, unused, out_4154389915925643717);
}
void car_h_26(double *state, double *unused, double *out_4404979351502752634) {
  h_26(state, unused, out_4404979351502752634);
}
void car_H_26(double *state, double *unused, double *out_8032517880402603048) {
  H_26(state, unused, out_8032517880402603048);
}
void car_h_27(double *state, double *unused, double *out_3437000029271744138) {
  h_27(state, unused, out_3437000029271744138);
}
void car_H_27(double *state, double *unused, double *out_1930795844741700500) {
  H_27(state, unused, out_1930795844741700500);
}
void car_h_29(double *state, double *unused, double *out_3150827897204551025) {
  h_29(state, unused, out_3150827897204551025);
}
void car_H_29(double *state, double *unused, double *out_3644158571611251533) {
  H_29(state, unused, out_3644158571611251533);
}
void car_h_28(double *state, double *unused, double *out_1788907186563580809) {
  h_28(state, unused, out_1788907186563580809);
}
void car_H_28(double *state, double *unused, double *out_8726557588680782107) {
  H_28(state, unused, out_8726557588680782107);
}
void car_h_31(double *state, double *unused, double *out_6370621248522939483) {
  h_31(state, unused, out_6370621248522939483);
}
void car_H_31(double *state, double *unused, double *out_6642076912555931916) {
  H_31(state, unused, out_6642076912555931916);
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
