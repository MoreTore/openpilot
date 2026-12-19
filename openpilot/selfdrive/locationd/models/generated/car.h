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
void car_err_fun(double *nom_x, double *delta_x, double *out_4080780442296227007);
void car_inv_err_fun(double *nom_x, double *true_x, double *out_162961230253103315);
void car_H_mod_fun(double *state, double *out_3060227418250108187);
void car_f_fun(double *state, double dt, double *out_8467734148037234369);
void car_F_fun(double *state, double dt, double *out_3582484397085892159);
void car_h_25(double *state, double *unused, double *out_5539929959271384930);
void car_H_25(double *state, double *unused, double *out_4364566528442079807);
void car_h_24(double *state, double *unused, double *out_4618788503767954273);
void car_H_24(double *state, double *unused, double *out_6537216127447579373);
void car_h_30(double *state, double *unused, double *out_7262749283953766829);
void car_H_30(double *state, double *unused, double *out_2552123813049536948);
void car_h_26(double *state, double *unused, double *out_6982867822632032556);
void car_H_26(double *state, double *unused, double *out_8106069847316136031);
void car_h_27(double *state, double *unused, double *out_6367479792122341749);
void car_H_27(double *state, double *unused, double *out_377360501249112037);
void car_h_29(double *state, double *unused, double *out_1395785464698330692);
void car_H_29(double *state, double *unused, double *out_1336002225620438996);
void car_h_28(double *state, double *unused, double *out_3330693740678009064);
void car_H_28(double *state, double *unused, double *out_6418401242689969570);
void car_h_31(double *state, double *unused, double *out_5222021402014799059);
void car_H_31(double *state, double *unused, double *out_4333920566565119379);
void car_predict(double *in_x, double *in_P, double *in_Q, double dt);
void car_set_mass(double x);
void car_set_rotational_inertia(double x);
void car_set_center_to_front(double x);
void car_set_center_to_rear(double x);
void car_set_stiffness_front(double x);
void car_set_stiffness_rear(double x);
}