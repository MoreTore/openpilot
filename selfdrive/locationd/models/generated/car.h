#pragma once
#include "rednose/helpers/ekf.h"
extern "C" {
void car_update_25(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void car_update_24(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void car_update_30(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void car_update_26(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void car_update_27(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void car_update_29(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void car_update_28(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void car_update_31(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void car_err_fun(double *nom_x, double *delta_x, double *out_6562100346234391855);
void car_inv_err_fun(double *nom_x, double *true_x, double *out_1658496494082039444);
void car_H_mod_fun(double *state, double *out_7914662064038449803);
void car_f_fun(double *state, double dt, double *out_404635307910563028);
void car_F_fun(double *state, double dt, double *out_8418439081398380399);
void car_h_25(double *state, double *unused, double *out_4330158913158332300);
void car_H_25(double *state, double *unused, double *out_4391681414048958126);
void car_h_24(double *state, double *unused, double *out_3656148445092037640);
void car_H_24(double *state, double *unused, double *out_2978653166010549289);
void car_h_30(double *state, double *unused, double *out_692709384904309950);
void car_H_30(double *state, double *unused, double *out_1873348455541709499);
void car_h_26(double *state, double *unused, double *out_6310053318888755829);
void car_H_26(double *state, double *unused, double *out_8133184732923014350);
void car_h_27(double *state, double *unused, double *out_4258003768646509108);
void car_H_27(double *state, double *unused, double *out_350245615642233718);
void car_h_29(double *state, double *unused, double *out_4533197830931014997);
void car_H_29(double *state, double *unused, double *out_1363117111227317315);
void car_h_28(double *state, double *unused, double *out_8310454817504327420);
void car_H_28(double *state, double *unused, double *out_6445516128296847889);
void car_h_31(double *state, double *unused, double *out_4605352975442838189);
void car_H_31(double *state, double *unused, double *out_8759392835156365826);
void car_predict(double *in_x, double *in_P, double *in_Q, double dt);
void car_set_mass(double x);
void car_set_rotational_inertia(double x);
void car_set_center_to_front(double x);
void car_set_center_to_rear(double x);
void car_set_stiffness_front(double x);
void car_set_stiffness_rear(double x);
}