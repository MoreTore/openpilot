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
void err_fun(double *nom_x, double *delta_x, double *out_6132166346450154366) {
   out_6132166346450154366[0] = delta_x[0] + nom_x[0];
   out_6132166346450154366[1] = delta_x[1] + nom_x[1];
   out_6132166346450154366[2] = delta_x[2] + nom_x[2];
   out_6132166346450154366[3] = delta_x[3] + nom_x[3];
   out_6132166346450154366[4] = delta_x[4] + nom_x[4];
   out_6132166346450154366[5] = delta_x[5] + nom_x[5];
   out_6132166346450154366[6] = delta_x[6] + nom_x[6];
   out_6132166346450154366[7] = delta_x[7] + nom_x[7];
   out_6132166346450154366[8] = delta_x[8] + nom_x[8];
}
void inv_err_fun(double *nom_x, double *true_x, double *out_4367608666664113666) {
   out_4367608666664113666[0] = -nom_x[0] + true_x[0];
   out_4367608666664113666[1] = -nom_x[1] + true_x[1];
   out_4367608666664113666[2] = -nom_x[2] + true_x[2];
   out_4367608666664113666[3] = -nom_x[3] + true_x[3];
   out_4367608666664113666[4] = -nom_x[4] + true_x[4];
   out_4367608666664113666[5] = -nom_x[5] + true_x[5];
   out_4367608666664113666[6] = -nom_x[6] + true_x[6];
   out_4367608666664113666[7] = -nom_x[7] + true_x[7];
   out_4367608666664113666[8] = -nom_x[8] + true_x[8];
}
void H_mod_fun(double *state, double *out_5725175027932602250) {
   out_5725175027932602250[0] = 1.0;
   out_5725175027932602250[1] = 0.0;
   out_5725175027932602250[2] = 0.0;
   out_5725175027932602250[3] = 0.0;
   out_5725175027932602250[4] = 0.0;
   out_5725175027932602250[5] = 0.0;
   out_5725175027932602250[6] = 0.0;
   out_5725175027932602250[7] = 0.0;
   out_5725175027932602250[8] = 0.0;
   out_5725175027932602250[9] = 0.0;
   out_5725175027932602250[10] = 1.0;
   out_5725175027932602250[11] = 0.0;
   out_5725175027932602250[12] = 0.0;
   out_5725175027932602250[13] = 0.0;
   out_5725175027932602250[14] = 0.0;
   out_5725175027932602250[15] = 0.0;
   out_5725175027932602250[16] = 0.0;
   out_5725175027932602250[17] = 0.0;
   out_5725175027932602250[18] = 0.0;
   out_5725175027932602250[19] = 0.0;
   out_5725175027932602250[20] = 1.0;
   out_5725175027932602250[21] = 0.0;
   out_5725175027932602250[22] = 0.0;
   out_5725175027932602250[23] = 0.0;
   out_5725175027932602250[24] = 0.0;
   out_5725175027932602250[25] = 0.0;
   out_5725175027932602250[26] = 0.0;
   out_5725175027932602250[27] = 0.0;
   out_5725175027932602250[28] = 0.0;
   out_5725175027932602250[29] = 0.0;
   out_5725175027932602250[30] = 1.0;
   out_5725175027932602250[31] = 0.0;
   out_5725175027932602250[32] = 0.0;
   out_5725175027932602250[33] = 0.0;
   out_5725175027932602250[34] = 0.0;
   out_5725175027932602250[35] = 0.0;
   out_5725175027932602250[36] = 0.0;
   out_5725175027932602250[37] = 0.0;
   out_5725175027932602250[38] = 0.0;
   out_5725175027932602250[39] = 0.0;
   out_5725175027932602250[40] = 1.0;
   out_5725175027932602250[41] = 0.0;
   out_5725175027932602250[42] = 0.0;
   out_5725175027932602250[43] = 0.0;
   out_5725175027932602250[44] = 0.0;
   out_5725175027932602250[45] = 0.0;
   out_5725175027932602250[46] = 0.0;
   out_5725175027932602250[47] = 0.0;
   out_5725175027932602250[48] = 0.0;
   out_5725175027932602250[49] = 0.0;
   out_5725175027932602250[50] = 1.0;
   out_5725175027932602250[51] = 0.0;
   out_5725175027932602250[52] = 0.0;
   out_5725175027932602250[53] = 0.0;
   out_5725175027932602250[54] = 0.0;
   out_5725175027932602250[55] = 0.0;
   out_5725175027932602250[56] = 0.0;
   out_5725175027932602250[57] = 0.0;
   out_5725175027932602250[58] = 0.0;
   out_5725175027932602250[59] = 0.0;
   out_5725175027932602250[60] = 1.0;
   out_5725175027932602250[61] = 0.0;
   out_5725175027932602250[62] = 0.0;
   out_5725175027932602250[63] = 0.0;
   out_5725175027932602250[64] = 0.0;
   out_5725175027932602250[65] = 0.0;
   out_5725175027932602250[66] = 0.0;
   out_5725175027932602250[67] = 0.0;
   out_5725175027932602250[68] = 0.0;
   out_5725175027932602250[69] = 0.0;
   out_5725175027932602250[70] = 1.0;
   out_5725175027932602250[71] = 0.0;
   out_5725175027932602250[72] = 0.0;
   out_5725175027932602250[73] = 0.0;
   out_5725175027932602250[74] = 0.0;
   out_5725175027932602250[75] = 0.0;
   out_5725175027932602250[76] = 0.0;
   out_5725175027932602250[77] = 0.0;
   out_5725175027932602250[78] = 0.0;
   out_5725175027932602250[79] = 0.0;
   out_5725175027932602250[80] = 1.0;
}
void f_fun(double *state, double dt, double *out_8826862781140097716) {
   out_8826862781140097716[0] = state[0];
   out_8826862781140097716[1] = state[1];
   out_8826862781140097716[2] = state[2];
   out_8826862781140097716[3] = state[3];
   out_8826862781140097716[4] = state[4];
   out_8826862781140097716[5] = dt*((-state[4] + (-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/(mass*state[4]))*state[6] - 9.8100000000000005*state[8] + stiffness_front*(-state[2] - state[3] + state[7])*state[0]/(mass*state[1]) + (-stiffness_front*state[0] - stiffness_rear*state[0])*state[5]/(mass*state[4])) + state[5];
   out_8826862781140097716[6] = dt*(center_to_front*stiffness_front*(-state[2] - state[3] + state[7])*state[0]/(rotational_inertia*state[1]) + (-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])*state[5]/(rotational_inertia*state[4]) + (-pow(center_to_front, 2)*stiffness_front*state[0] - pow(center_to_rear, 2)*stiffness_rear*state[0])*state[6]/(rotational_inertia*state[4])) + state[6];
   out_8826862781140097716[7] = state[7];
   out_8826862781140097716[8] = state[8];
}
void F_fun(double *state, double dt, double *out_168307771345885420) {
   out_168307771345885420[0] = 1;
   out_168307771345885420[1] = 0;
   out_168307771345885420[2] = 0;
   out_168307771345885420[3] = 0;
   out_168307771345885420[4] = 0;
   out_168307771345885420[5] = 0;
   out_168307771345885420[6] = 0;
   out_168307771345885420[7] = 0;
   out_168307771345885420[8] = 0;
   out_168307771345885420[9] = 0;
   out_168307771345885420[10] = 1;
   out_168307771345885420[11] = 0;
   out_168307771345885420[12] = 0;
   out_168307771345885420[13] = 0;
   out_168307771345885420[14] = 0;
   out_168307771345885420[15] = 0;
   out_168307771345885420[16] = 0;
   out_168307771345885420[17] = 0;
   out_168307771345885420[18] = 0;
   out_168307771345885420[19] = 0;
   out_168307771345885420[20] = 1;
   out_168307771345885420[21] = 0;
   out_168307771345885420[22] = 0;
   out_168307771345885420[23] = 0;
   out_168307771345885420[24] = 0;
   out_168307771345885420[25] = 0;
   out_168307771345885420[26] = 0;
   out_168307771345885420[27] = 0;
   out_168307771345885420[28] = 0;
   out_168307771345885420[29] = 0;
   out_168307771345885420[30] = 1;
   out_168307771345885420[31] = 0;
   out_168307771345885420[32] = 0;
   out_168307771345885420[33] = 0;
   out_168307771345885420[34] = 0;
   out_168307771345885420[35] = 0;
   out_168307771345885420[36] = 0;
   out_168307771345885420[37] = 0;
   out_168307771345885420[38] = 0;
   out_168307771345885420[39] = 0;
   out_168307771345885420[40] = 1;
   out_168307771345885420[41] = 0;
   out_168307771345885420[42] = 0;
   out_168307771345885420[43] = 0;
   out_168307771345885420[44] = 0;
   out_168307771345885420[45] = dt*(stiffness_front*(-state[2] - state[3] + state[7])/(mass*state[1]) + (-stiffness_front - stiffness_rear)*state[5]/(mass*state[4]) + (-center_to_front*stiffness_front + center_to_rear*stiffness_rear)*state[6]/(mass*state[4]));
   out_168307771345885420[46] = -dt*stiffness_front*(-state[2] - state[3] + state[7])*state[0]/(mass*pow(state[1], 2));
   out_168307771345885420[47] = -dt*stiffness_front*state[0]/(mass*state[1]);
   out_168307771345885420[48] = -dt*stiffness_front*state[0]/(mass*state[1]);
   out_168307771345885420[49] = dt*((-1 - (-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/(mass*pow(state[4], 2)))*state[6] - (-stiffness_front*state[0] - stiffness_rear*state[0])*state[5]/(mass*pow(state[4], 2)));
   out_168307771345885420[50] = dt*(-stiffness_front*state[0] - stiffness_rear*state[0])/(mass*state[4]) + 1;
   out_168307771345885420[51] = dt*(-state[4] + (-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/(mass*state[4]));
   out_168307771345885420[52] = dt*stiffness_front*state[0]/(mass*state[1]);
   out_168307771345885420[53] = -9.8100000000000005*dt;
   out_168307771345885420[54] = dt*(center_to_front*stiffness_front*(-state[2] - state[3] + state[7])/(rotational_inertia*state[1]) + (-center_to_front*stiffness_front + center_to_rear*stiffness_rear)*state[5]/(rotational_inertia*state[4]) + (-pow(center_to_front, 2)*stiffness_front - pow(center_to_rear, 2)*stiffness_rear)*state[6]/(rotational_inertia*state[4]));
   out_168307771345885420[55] = -center_to_front*dt*stiffness_front*(-state[2] - state[3] + state[7])*state[0]/(rotational_inertia*pow(state[1], 2));
   out_168307771345885420[56] = -center_to_front*dt*stiffness_front*state[0]/(rotational_inertia*state[1]);
   out_168307771345885420[57] = -center_to_front*dt*stiffness_front*state[0]/(rotational_inertia*state[1]);
   out_168307771345885420[58] = dt*(-(-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])*state[5]/(rotational_inertia*pow(state[4], 2)) - (-pow(center_to_front, 2)*stiffness_front*state[0] - pow(center_to_rear, 2)*stiffness_rear*state[0])*state[6]/(rotational_inertia*pow(state[4], 2)));
   out_168307771345885420[59] = dt*(-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/(rotational_inertia*state[4]);
   out_168307771345885420[60] = dt*(-pow(center_to_front, 2)*stiffness_front*state[0] - pow(center_to_rear, 2)*stiffness_rear*state[0])/(rotational_inertia*state[4]) + 1;
   out_168307771345885420[61] = center_to_front*dt*stiffness_front*state[0]/(rotational_inertia*state[1]);
   out_168307771345885420[62] = 0;
   out_168307771345885420[63] = 0;
   out_168307771345885420[64] = 0;
   out_168307771345885420[65] = 0;
   out_168307771345885420[66] = 0;
   out_168307771345885420[67] = 0;
   out_168307771345885420[68] = 0;
   out_168307771345885420[69] = 0;
   out_168307771345885420[70] = 1;
   out_168307771345885420[71] = 0;
   out_168307771345885420[72] = 0;
   out_168307771345885420[73] = 0;
   out_168307771345885420[74] = 0;
   out_168307771345885420[75] = 0;
   out_168307771345885420[76] = 0;
   out_168307771345885420[77] = 0;
   out_168307771345885420[78] = 0;
   out_168307771345885420[79] = 0;
   out_168307771345885420[80] = 1;
}
void h_25(double *state, double *unused, double *out_2058074491073004099) {
   out_2058074491073004099[0] = state[6];
}
void H_25(double *state, double *unused, double *out_930344185004733141) {
   out_930344185004733141[0] = 0;
   out_930344185004733141[1] = 0;
   out_930344185004733141[2] = 0;
   out_930344185004733141[3] = 0;
   out_930344185004733141[4] = 0;
   out_930344185004733141[5] = 0;
   out_930344185004733141[6] = 1;
   out_930344185004733141[7] = 0;
   out_930344185004733141[8] = 0;
}
void h_24(double *state, double *unused, double *out_1129572882791790462) {
   out_1129572882791790462[0] = state[4];
   out_1129572882791790462[1] = state[5];
}
void H_24(double *state, double *unused, double *out_8288334702635623250) {
   out_8288334702635623250[0] = 0;
   out_8288334702635623250[1] = 0;
   out_8288334702635623250[2] = 0;
   out_8288334702635623250[3] = 0;
   out_8288334702635623250[4] = 1;
   out_8288334702635623250[5] = 0;
   out_8288334702635623250[6] = 0;
   out_8288334702635623250[7] = 0;
   out_8288334702635623250[8] = 0;
   out_8288334702635623250[9] = 0;
   out_8288334702635623250[10] = 0;
   out_8288334702635623250[11] = 0;
   out_8288334702635623250[12] = 0;
   out_8288334702635623250[13] = 0;
   out_8288334702635623250[14] = 1;
   out_8288334702635623250[15] = 0;
   out_8288334702635623250[16] = 0;
   out_8288334702635623250[17] = 0;
}
void h_30(double *state, double *unused, double *out_1782880428788498210) {
   out_1782880428788498210[0] = state[4];
}
void H_30(double *state, double *unused, double *out_3597352145122875057) {
   out_3597352145122875057[0] = 0;
   out_3597352145122875057[1] = 0;
   out_3597352145122875057[2] = 0;
   out_3597352145122875057[3] = 0;
   out_3597352145122875057[4] = 1;
   out_3597352145122875057[5] = 0;
   out_3597352145122875057[6] = 0;
   out_3597352145122875057[7] = 0;
   out_3597352145122875057[8] = 0;
}
void h_26(double *state, double *unused, double *out_6784553696449343855) {
   out_6784553696449343855[0] = state[7];
}
void H_26(double *state, double *unused, double *out_2811159133869323083) {
   out_2811159133869323083[0] = 0;
   out_2811159133869323083[1] = 0;
   out_2811159133869323083[2] = 0;
   out_2811159133869323083[3] = 0;
   out_2811159133869323083[4] = 0;
   out_2811159133869323083[5] = 0;
   out_2811159133869323083[6] = 0;
   out_2811159133869323083[7] = 1;
   out_2811159133869323083[8] = 0;
}
void h_27(double *state, double *unused, double *out_3748522325808685059) {
   out_3748522325808685059[0] = state[3];
}
void H_27(double *state, double *unused, double *out_5772115456923299968) {
   out_5772115456923299968[0] = 0;
   out_5772115456923299968[1] = 0;
   out_5772115456923299968[2] = 0;
   out_5772115456923299968[3] = 1;
   out_5772115456923299968[4] = 0;
   out_5772115456923299968[5] = 0;
   out_5772115456923299968[6] = 0;
   out_5772115456923299968[7] = 0;
   out_5772115456923299968[8] = 0;
}
void h_29(double *state, double *unused, double *out_1179564544112020693) {
   out_1179564544112020693[0] = state[1];
}
void H_29(double *state, double *unused, double *out_3087120800808482873) {
   out_3087120800808482873[0] = 0;
   out_3087120800808482873[1] = 1;
   out_3087120800808482873[2] = 0;
   out_3087120800808482873[3] = 0;
   out_3087120800808482873[4] = 0;
   out_3087120800808482873[5] = 0;
   out_3087120800808482873[6] = 0;
   out_3087120800808482873[7] = 0;
   out_3087120800808482873[8] = 0;
}
void h_28(double *state, double *unused, double *out_4647760829336667808) {
   out_4647760829336667808[0] = state[0];
}
void H_28(double *state, double *unused, double *out_8169519817878013447) {
   out_8169519817878013447[0] = 1;
   out_8169519817878013447[1] = 0;
   out_8169519817878013447[2] = 0;
   out_8169519817878013447[3] = 0;
   out_8169519817878013447[4] = 0;
   out_8169519817878013447[5] = 0;
   out_8169519817878013447[6] = 0;
   out_8169519817878013447[7] = 0;
   out_8169519817878013447[8] = 0;
}
void h_31(double *state, double *unused, double *out_2040228807206367765) {
   out_2040228807206367765[0] = state[8];
}
void H_31(double *state, double *unused, double *out_3437367236102674559) {
   out_3437367236102674559[0] = 0;
   out_3437367236102674559[1] = 0;
   out_3437367236102674559[2] = 0;
   out_3437367236102674559[3] = 0;
   out_3437367236102674559[4] = 0;
   out_3437367236102674559[5] = 0;
   out_3437367236102674559[6] = 0;
   out_3437367236102674559[7] = 0;
   out_3437367236102674559[8] = 1;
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
void car_err_fun(double *nom_x, double *delta_x, double *out_6132166346450154366) {
  err_fun(nom_x, delta_x, out_6132166346450154366);
}
void car_inv_err_fun(double *nom_x, double *true_x, double *out_4367608666664113666) {
  inv_err_fun(nom_x, true_x, out_4367608666664113666);
}
void car_H_mod_fun(double *state, double *out_5725175027932602250) {
  H_mod_fun(state, out_5725175027932602250);
}
void car_f_fun(double *state, double dt, double *out_8826862781140097716) {
  f_fun(state,  dt, out_8826862781140097716);
}
void car_F_fun(double *state, double dt, double *out_168307771345885420) {
  F_fun(state,  dt, out_168307771345885420);
}
void car_h_25(double *state, double *unused, double *out_2058074491073004099) {
  h_25(state, unused, out_2058074491073004099);
}
void car_H_25(double *state, double *unused, double *out_930344185004733141) {
  H_25(state, unused, out_930344185004733141);
}
void car_h_24(double *state, double *unused, double *out_1129572882791790462) {
  h_24(state, unused, out_1129572882791790462);
}
void car_H_24(double *state, double *unused, double *out_8288334702635623250) {
  H_24(state, unused, out_8288334702635623250);
}
void car_h_30(double *state, double *unused, double *out_1782880428788498210) {
  h_30(state, unused, out_1782880428788498210);
}
void car_H_30(double *state, double *unused, double *out_3597352145122875057) {
  H_30(state, unused, out_3597352145122875057);
}
void car_h_26(double *state, double *unused, double *out_6784553696449343855) {
  h_26(state, unused, out_6784553696449343855);
}
void car_H_26(double *state, double *unused, double *out_2811159133869323083) {
  H_26(state, unused, out_2811159133869323083);
}
void car_h_27(double *state, double *unused, double *out_3748522325808685059) {
  h_27(state, unused, out_3748522325808685059);
}
void car_H_27(double *state, double *unused, double *out_5772115456923299968) {
  H_27(state, unused, out_5772115456923299968);
}
void car_h_29(double *state, double *unused, double *out_1179564544112020693) {
  h_29(state, unused, out_1179564544112020693);
}
void car_H_29(double *state, double *unused, double *out_3087120800808482873) {
  H_29(state, unused, out_3087120800808482873);
}
void car_h_28(double *state, double *unused, double *out_4647760829336667808) {
  h_28(state, unused, out_4647760829336667808);
}
void car_H_28(double *state, double *unused, double *out_8169519817878013447) {
  H_28(state, unused, out_8169519817878013447);
}
void car_h_31(double *state, double *unused, double *out_2040228807206367765) {
  h_31(state, unused, out_2040228807206367765);
}
void car_H_31(double *state, double *unused, double *out_3437367236102674559) {
  H_31(state, unused, out_3437367236102674559);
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
