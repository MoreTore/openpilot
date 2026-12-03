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
void err_fun(double *nom_x, double *delta_x, double *out_519884750691157351) {
   out_519884750691157351[0] = delta_x[0] + nom_x[0];
   out_519884750691157351[1] = delta_x[1] + nom_x[1];
   out_519884750691157351[2] = delta_x[2] + nom_x[2];
   out_519884750691157351[3] = delta_x[3] + nom_x[3];
   out_519884750691157351[4] = delta_x[4] + nom_x[4];
   out_519884750691157351[5] = delta_x[5] + nom_x[5];
   out_519884750691157351[6] = delta_x[6] + nom_x[6];
   out_519884750691157351[7] = delta_x[7] + nom_x[7];
   out_519884750691157351[8] = delta_x[8] + nom_x[8];
}
void inv_err_fun(double *nom_x, double *true_x, double *out_7943834142077091725) {
   out_7943834142077091725[0] = -nom_x[0] + true_x[0];
   out_7943834142077091725[1] = -nom_x[1] + true_x[1];
   out_7943834142077091725[2] = -nom_x[2] + true_x[2];
   out_7943834142077091725[3] = -nom_x[3] + true_x[3];
   out_7943834142077091725[4] = -nom_x[4] + true_x[4];
   out_7943834142077091725[5] = -nom_x[5] + true_x[5];
   out_7943834142077091725[6] = -nom_x[6] + true_x[6];
   out_7943834142077091725[7] = -nom_x[7] + true_x[7];
   out_7943834142077091725[8] = -nom_x[8] + true_x[8];
}
void H_mod_fun(double *state, double *out_7008945044716920772) {
   out_7008945044716920772[0] = 1.0;
   out_7008945044716920772[1] = 0.0;
   out_7008945044716920772[2] = 0.0;
   out_7008945044716920772[3] = 0.0;
   out_7008945044716920772[4] = 0.0;
   out_7008945044716920772[5] = 0.0;
   out_7008945044716920772[6] = 0.0;
   out_7008945044716920772[7] = 0.0;
   out_7008945044716920772[8] = 0.0;
   out_7008945044716920772[9] = 0.0;
   out_7008945044716920772[10] = 1.0;
   out_7008945044716920772[11] = 0.0;
   out_7008945044716920772[12] = 0.0;
   out_7008945044716920772[13] = 0.0;
   out_7008945044716920772[14] = 0.0;
   out_7008945044716920772[15] = 0.0;
   out_7008945044716920772[16] = 0.0;
   out_7008945044716920772[17] = 0.0;
   out_7008945044716920772[18] = 0.0;
   out_7008945044716920772[19] = 0.0;
   out_7008945044716920772[20] = 1.0;
   out_7008945044716920772[21] = 0.0;
   out_7008945044716920772[22] = 0.0;
   out_7008945044716920772[23] = 0.0;
   out_7008945044716920772[24] = 0.0;
   out_7008945044716920772[25] = 0.0;
   out_7008945044716920772[26] = 0.0;
   out_7008945044716920772[27] = 0.0;
   out_7008945044716920772[28] = 0.0;
   out_7008945044716920772[29] = 0.0;
   out_7008945044716920772[30] = 1.0;
   out_7008945044716920772[31] = 0.0;
   out_7008945044716920772[32] = 0.0;
   out_7008945044716920772[33] = 0.0;
   out_7008945044716920772[34] = 0.0;
   out_7008945044716920772[35] = 0.0;
   out_7008945044716920772[36] = 0.0;
   out_7008945044716920772[37] = 0.0;
   out_7008945044716920772[38] = 0.0;
   out_7008945044716920772[39] = 0.0;
   out_7008945044716920772[40] = 1.0;
   out_7008945044716920772[41] = 0.0;
   out_7008945044716920772[42] = 0.0;
   out_7008945044716920772[43] = 0.0;
   out_7008945044716920772[44] = 0.0;
   out_7008945044716920772[45] = 0.0;
   out_7008945044716920772[46] = 0.0;
   out_7008945044716920772[47] = 0.0;
   out_7008945044716920772[48] = 0.0;
   out_7008945044716920772[49] = 0.0;
   out_7008945044716920772[50] = 1.0;
   out_7008945044716920772[51] = 0.0;
   out_7008945044716920772[52] = 0.0;
   out_7008945044716920772[53] = 0.0;
   out_7008945044716920772[54] = 0.0;
   out_7008945044716920772[55] = 0.0;
   out_7008945044716920772[56] = 0.0;
   out_7008945044716920772[57] = 0.0;
   out_7008945044716920772[58] = 0.0;
   out_7008945044716920772[59] = 0.0;
   out_7008945044716920772[60] = 1.0;
   out_7008945044716920772[61] = 0.0;
   out_7008945044716920772[62] = 0.0;
   out_7008945044716920772[63] = 0.0;
   out_7008945044716920772[64] = 0.0;
   out_7008945044716920772[65] = 0.0;
   out_7008945044716920772[66] = 0.0;
   out_7008945044716920772[67] = 0.0;
   out_7008945044716920772[68] = 0.0;
   out_7008945044716920772[69] = 0.0;
   out_7008945044716920772[70] = 1.0;
   out_7008945044716920772[71] = 0.0;
   out_7008945044716920772[72] = 0.0;
   out_7008945044716920772[73] = 0.0;
   out_7008945044716920772[74] = 0.0;
   out_7008945044716920772[75] = 0.0;
   out_7008945044716920772[76] = 0.0;
   out_7008945044716920772[77] = 0.0;
   out_7008945044716920772[78] = 0.0;
   out_7008945044716920772[79] = 0.0;
   out_7008945044716920772[80] = 1.0;
}
void f_fun(double *state, double dt, double *out_4144487196729297115) {
   out_4144487196729297115[0] = state[0];
   out_4144487196729297115[1] = state[1];
   out_4144487196729297115[2] = state[2];
   out_4144487196729297115[3] = state[3];
   out_4144487196729297115[4] = state[4];
   out_4144487196729297115[5] = dt*((-state[4] + (-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/(mass*state[4]))*state[6] - 9.8100000000000005*state[8] + stiffness_front*(-state[2] - state[3] + state[7])*state[0]/(mass*state[1]) + (-stiffness_front*state[0] - stiffness_rear*state[0])*state[5]/(mass*state[4])) + state[5];
   out_4144487196729297115[6] = dt*(center_to_front*stiffness_front*(-state[2] - state[3] + state[7])*state[0]/(rotational_inertia*state[1]) + (-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])*state[5]/(rotational_inertia*state[4]) + (-pow(center_to_front, 2)*stiffness_front*state[0] - pow(center_to_rear, 2)*stiffness_rear*state[0])*state[6]/(rotational_inertia*state[4])) + state[6];
   out_4144487196729297115[7] = state[7];
   out_4144487196729297115[8] = state[8];
}
void F_fun(double *state, double dt, double *out_6623378841154955463) {
   out_6623378841154955463[0] = 1;
   out_6623378841154955463[1] = 0;
   out_6623378841154955463[2] = 0;
   out_6623378841154955463[3] = 0;
   out_6623378841154955463[4] = 0;
   out_6623378841154955463[5] = 0;
   out_6623378841154955463[6] = 0;
   out_6623378841154955463[7] = 0;
   out_6623378841154955463[8] = 0;
   out_6623378841154955463[9] = 0;
   out_6623378841154955463[10] = 1;
   out_6623378841154955463[11] = 0;
   out_6623378841154955463[12] = 0;
   out_6623378841154955463[13] = 0;
   out_6623378841154955463[14] = 0;
   out_6623378841154955463[15] = 0;
   out_6623378841154955463[16] = 0;
   out_6623378841154955463[17] = 0;
   out_6623378841154955463[18] = 0;
   out_6623378841154955463[19] = 0;
   out_6623378841154955463[20] = 1;
   out_6623378841154955463[21] = 0;
   out_6623378841154955463[22] = 0;
   out_6623378841154955463[23] = 0;
   out_6623378841154955463[24] = 0;
   out_6623378841154955463[25] = 0;
   out_6623378841154955463[26] = 0;
   out_6623378841154955463[27] = 0;
   out_6623378841154955463[28] = 0;
   out_6623378841154955463[29] = 0;
   out_6623378841154955463[30] = 1;
   out_6623378841154955463[31] = 0;
   out_6623378841154955463[32] = 0;
   out_6623378841154955463[33] = 0;
   out_6623378841154955463[34] = 0;
   out_6623378841154955463[35] = 0;
   out_6623378841154955463[36] = 0;
   out_6623378841154955463[37] = 0;
   out_6623378841154955463[38] = 0;
   out_6623378841154955463[39] = 0;
   out_6623378841154955463[40] = 1;
   out_6623378841154955463[41] = 0;
   out_6623378841154955463[42] = 0;
   out_6623378841154955463[43] = 0;
   out_6623378841154955463[44] = 0;
   out_6623378841154955463[45] = dt*(stiffness_front*(-state[2] - state[3] + state[7])/(mass*state[1]) + (-stiffness_front - stiffness_rear)*state[5]/(mass*state[4]) + (-center_to_front*stiffness_front + center_to_rear*stiffness_rear)*state[6]/(mass*state[4]));
   out_6623378841154955463[46] = -dt*stiffness_front*(-state[2] - state[3] + state[7])*state[0]/(mass*pow(state[1], 2));
   out_6623378841154955463[47] = -dt*stiffness_front*state[0]/(mass*state[1]);
   out_6623378841154955463[48] = -dt*stiffness_front*state[0]/(mass*state[1]);
   out_6623378841154955463[49] = dt*((-1 - (-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/(mass*pow(state[4], 2)))*state[6] - (-stiffness_front*state[0] - stiffness_rear*state[0])*state[5]/(mass*pow(state[4], 2)));
   out_6623378841154955463[50] = dt*(-stiffness_front*state[0] - stiffness_rear*state[0])/(mass*state[4]) + 1;
   out_6623378841154955463[51] = dt*(-state[4] + (-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/(mass*state[4]));
   out_6623378841154955463[52] = dt*stiffness_front*state[0]/(mass*state[1]);
   out_6623378841154955463[53] = -9.8100000000000005*dt;
   out_6623378841154955463[54] = dt*(center_to_front*stiffness_front*(-state[2] - state[3] + state[7])/(rotational_inertia*state[1]) + (-center_to_front*stiffness_front + center_to_rear*stiffness_rear)*state[5]/(rotational_inertia*state[4]) + (-pow(center_to_front, 2)*stiffness_front - pow(center_to_rear, 2)*stiffness_rear)*state[6]/(rotational_inertia*state[4]));
   out_6623378841154955463[55] = -center_to_front*dt*stiffness_front*(-state[2] - state[3] + state[7])*state[0]/(rotational_inertia*pow(state[1], 2));
   out_6623378841154955463[56] = -center_to_front*dt*stiffness_front*state[0]/(rotational_inertia*state[1]);
   out_6623378841154955463[57] = -center_to_front*dt*stiffness_front*state[0]/(rotational_inertia*state[1]);
   out_6623378841154955463[58] = dt*(-(-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])*state[5]/(rotational_inertia*pow(state[4], 2)) - (-pow(center_to_front, 2)*stiffness_front*state[0] - pow(center_to_rear, 2)*stiffness_rear*state[0])*state[6]/(rotational_inertia*pow(state[4], 2)));
   out_6623378841154955463[59] = dt*(-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/(rotational_inertia*state[4]);
   out_6623378841154955463[60] = dt*(-pow(center_to_front, 2)*stiffness_front*state[0] - pow(center_to_rear, 2)*stiffness_rear*state[0])/(rotational_inertia*state[4]) + 1;
   out_6623378841154955463[61] = center_to_front*dt*stiffness_front*state[0]/(rotational_inertia*state[1]);
   out_6623378841154955463[62] = 0;
   out_6623378841154955463[63] = 0;
   out_6623378841154955463[64] = 0;
   out_6623378841154955463[65] = 0;
   out_6623378841154955463[66] = 0;
   out_6623378841154955463[67] = 0;
   out_6623378841154955463[68] = 0;
   out_6623378841154955463[69] = 0;
   out_6623378841154955463[70] = 1;
   out_6623378841154955463[71] = 0;
   out_6623378841154955463[72] = 0;
   out_6623378841154955463[73] = 0;
   out_6623378841154955463[74] = 0;
   out_6623378841154955463[75] = 0;
   out_6623378841154955463[76] = 0;
   out_6623378841154955463[77] = 0;
   out_6623378841154955463[78] = 0;
   out_6623378841154955463[79] = 0;
   out_6623378841154955463[80] = 1;
}
void h_25(double *state, double *unused, double *out_8904278420040685317) {
   out_8904278420040685317[0] = state[6];
}
void H_25(double *state, double *unused, double *out_7914750390347265696) {
   out_7914750390347265696[0] = 0;
   out_7914750390347265696[1] = 0;
   out_7914750390347265696[2] = 0;
   out_7914750390347265696[3] = 0;
   out_7914750390347265696[4] = 0;
   out_7914750390347265696[5] = 0;
   out_7914750390347265696[6] = 1;
   out_7914750390347265696[7] = 0;
   out_7914750390347265696[8] = 0;
}
void h_24(double *state, double *unused, double *out_486315093592446534) {
   out_486315093592446534[0] = state[4];
   out_486315093592446534[1] = state[5];
}
void H_24(double *state, double *unused, double *out_5742100791341766130) {
   out_5742100791341766130[0] = 0;
   out_5742100791341766130[1] = 0;
   out_5742100791341766130[2] = 0;
   out_5742100791341766130[3] = 0;
   out_5742100791341766130[4] = 1;
   out_5742100791341766130[5] = 0;
   out_5742100791341766130[6] = 0;
   out_5742100791341766130[7] = 0;
   out_5742100791341766130[8] = 0;
   out_5742100791341766130[9] = 0;
   out_5742100791341766130[10] = 0;
   out_5742100791341766130[11] = 0;
   out_5742100791341766130[12] = 0;
   out_5742100791341766130[13] = 0;
   out_5742100791341766130[14] = 1;
   out_5742100791341766130[15] = 0;
   out_5742100791341766130[16] = 0;
   out_5742100791341766130[17] = 0;
}
void h_30(double *state, double *unused, double *out_8747091751689556172) {
   out_8747091751689556172[0] = state[4];
}
void H_30(double *state, double *unused, double *out_8013660724855037293) {
   out_8013660724855037293[0] = 0;
   out_8013660724855037293[1] = 0;
   out_8013660724855037293[2] = 0;
   out_8013660724855037293[3] = 0;
   out_8013660724855037293[4] = 1;
   out_8013660724855037293[5] = 0;
   out_8013660724855037293[6] = 0;
   out_8013660724855037293[7] = 0;
   out_8013660724855037293[8] = 0;
}
void h_26(double *state, double *unused, double *out_6662866270575662759) {
   out_6662866270575662759[0] = state[7];
}
void H_26(double *state, double *unused, double *out_7227467713601485319) {
   out_7227467713601485319[0] = 0;
   out_7227467713601485319[1] = 0;
   out_7227467713601485319[2] = 0;
   out_7227467713601485319[3] = 0;
   out_7227467713601485319[4] = 0;
   out_7227467713601485319[5] = 0;
   out_7227467713601485319[6] = 0;
   out_7227467713601485319[7] = 1;
   out_7227467713601485319[8] = 0;
}
void h_27(double *state, double *unused, double *out_2505236902626836171) {
   out_2505236902626836171[0] = state[3];
}
void H_27(double *state, double *unused, double *out_5790066653671094076) {
   out_5790066653671094076[0] = 0;
   out_5790066653671094076[1] = 0;
   out_5790066653671094076[2] = 0;
   out_5790066653671094076[3] = 1;
   out_5790066653671094076[4] = 0;
   out_5790066653671094076[5] = 0;
   out_5790066653671094076[6] = 0;
   out_5790066653671094076[7] = 0;
   out_5790066653671094076[8] = 0;
}
void h_29(double *state, double *unused, double *out_6142686430880858521) {
   out_6142686430880858521[0] = state[1];
}
void H_29(double *state, double *unused, double *out_7503429380540645109) {
   out_7503429380540645109[0] = 0;
   out_7503429380540645109[1] = 1;
   out_7503429380540645109[2] = 0;
   out_7503429380540645109[3] = 0;
   out_7503429380540645109[4] = 0;
   out_7503429380540645109[5] = 0;
   out_7503429380540645109[6] = 0;
   out_7503429380540645109[7] = 0;
   out_7503429380540645109[8] = 0;
}
void h_28(double *state, double *unused, double *out_6476732269380004594) {
   out_6476732269380004594[0] = state[0];
}
void H_28(double *state, double *unused, double *out_5860915676099375933) {
   out_5860915676099375933[0] = 1;
   out_5860915676099375933[1] = 0;
   out_5860915676099375933[2] = 0;
   out_5860915676099375933[3] = 0;
   out_5860915676099375933[4] = 0;
   out_5860915676099375933[5] = 0;
   out_5860915676099375933[6] = 0;
   out_5860915676099375933[7] = 0;
   out_5860915676099375933[8] = 0;
}
void h_31(double *state, double *unused, double *out_2771630427318515363) {
   out_2771630427318515363[0] = state[8];
}
void H_31(double *state, double *unused, double *out_3455318432850468667) {
   out_3455318432850468667[0] = 0;
   out_3455318432850468667[1] = 0;
   out_3455318432850468667[2] = 0;
   out_3455318432850468667[3] = 0;
   out_3455318432850468667[4] = 0;
   out_3455318432850468667[5] = 0;
   out_3455318432850468667[6] = 0;
   out_3455318432850468667[7] = 0;
   out_3455318432850468667[8] = 1;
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
void car_err_fun(double *nom_x, double *delta_x, double *out_519884750691157351) {
  err_fun(nom_x, delta_x, out_519884750691157351);
}
void car_inv_err_fun(double *nom_x, double *true_x, double *out_7943834142077091725) {
  inv_err_fun(nom_x, true_x, out_7943834142077091725);
}
void car_H_mod_fun(double *state, double *out_7008945044716920772) {
  H_mod_fun(state, out_7008945044716920772);
}
void car_f_fun(double *state, double dt, double *out_4144487196729297115) {
  f_fun(state,  dt, out_4144487196729297115);
}
void car_F_fun(double *state, double dt, double *out_6623378841154955463) {
  F_fun(state,  dt, out_6623378841154955463);
}
void car_h_25(double *state, double *unused, double *out_8904278420040685317) {
  h_25(state, unused, out_8904278420040685317);
}
void car_H_25(double *state, double *unused, double *out_7914750390347265696) {
  H_25(state, unused, out_7914750390347265696);
}
void car_h_24(double *state, double *unused, double *out_486315093592446534) {
  h_24(state, unused, out_486315093592446534);
}
void car_H_24(double *state, double *unused, double *out_5742100791341766130) {
  H_24(state, unused, out_5742100791341766130);
}
void car_h_30(double *state, double *unused, double *out_8747091751689556172) {
  h_30(state, unused, out_8747091751689556172);
}
void car_H_30(double *state, double *unused, double *out_8013660724855037293) {
  H_30(state, unused, out_8013660724855037293);
}
void car_h_26(double *state, double *unused, double *out_6662866270575662759) {
  h_26(state, unused, out_6662866270575662759);
}
void car_H_26(double *state, double *unused, double *out_7227467713601485319) {
  H_26(state, unused, out_7227467713601485319);
}
void car_h_27(double *state, double *unused, double *out_2505236902626836171) {
  h_27(state, unused, out_2505236902626836171);
}
void car_H_27(double *state, double *unused, double *out_5790066653671094076) {
  H_27(state, unused, out_5790066653671094076);
}
void car_h_29(double *state, double *unused, double *out_6142686430880858521) {
  h_29(state, unused, out_6142686430880858521);
}
void car_H_29(double *state, double *unused, double *out_7503429380540645109) {
  H_29(state, unused, out_7503429380540645109);
}
void car_h_28(double *state, double *unused, double *out_6476732269380004594) {
  h_28(state, unused, out_6476732269380004594);
}
void car_H_28(double *state, double *unused, double *out_5860915676099375933) {
  H_28(state, unused, out_5860915676099375933);
}
void car_h_31(double *state, double *unused, double *out_2771630427318515363) {
  h_31(state, unused, out_2771630427318515363);
}
void car_H_31(double *state, double *unused, double *out_3455318432850468667) {
  H_31(state, unused, out_3455318432850468667);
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
