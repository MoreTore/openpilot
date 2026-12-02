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
void car_err_fun(double *nom_x, double *delta_x, double *out_2805878631757832843);
void car_inv_err_fun(double *nom_x, double *true_x, double *out_5929054462429676156);
void car_H_mod_fun(double *state, double *out_3149674235787527196);
void car_f_fun(double *state, double dt, double *out_2198601690984693557);
void car_F_fun(double *state, double dt, double *out_5507412491800022747);
void car_h_25(double *state, double *unused, double *out_8438673296932589783);
void car_H_25(double *state, double *unused, double *out_6672722874432892344);
void car_h_24(double *state, double *unused, double *out_4680166683560039290);
void car_H_24(double *state, double *unused, double *out_861337243410115379);
void car_h_30(double *state, double *unused, double *out_8293153472711934812);
void car_H_30(double *state, double *unused, double *out_4154389915925643717);
void car_h_26(double *state, double *unused, double *out_4404979351502752634);
void car_H_26(double *state, double *unused, double *out_8032517880402603048);
void car_h_27(double *state, double *unused, double *out_3437000029271744138);
void car_H_27(double *state, double *unused, double *out_1930795844741700500);
void car_h_29(double *state, double *unused, double *out_3150827897204551025);
void car_H_29(double *state, double *unused, double *out_3644158571611251533);
void car_h_28(double *state, double *unused, double *out_1788907186563580809);
void car_H_28(double *state, double *unused, double *out_8726557588680782107);
void car_h_31(double *state, double *unused, double *out_6370621248522939483);
void car_H_31(double *state, double *unused, double *out_6642076912555931916);
void car_predict(double *in_x, double *in_P, double *in_Q, double dt);
void car_set_mass(double x);
void car_set_rotational_inertia(double x);
void car_set_center_to_front(double x);
void car_set_center_to_rear(double x);
void car_set_stiffness_front(double x);
void car_set_stiffness_rear(double x);
}