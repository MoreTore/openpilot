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
void car_err_fun(double *nom_x, double *delta_x, double *out_6132166346450154366);
void car_inv_err_fun(double *nom_x, double *true_x, double *out_4367608666664113666);
void car_H_mod_fun(double *state, double *out_5725175027932602250);
void car_f_fun(double *state, double dt, double *out_8826862781140097716);
void car_F_fun(double *state, double dt, double *out_168307771345885420);
void car_h_25(double *state, double *unused, double *out_2058074491073004099);
void car_H_25(double *state, double *unused, double *out_930344185004733141);
void car_h_24(double *state, double *unused, double *out_1129572882791790462);
void car_H_24(double *state, double *unused, double *out_8288334702635623250);
void car_h_30(double *state, double *unused, double *out_1782880428788498210);
void car_H_30(double *state, double *unused, double *out_3597352145122875057);
void car_h_26(double *state, double *unused, double *out_6784553696449343855);
void car_H_26(double *state, double *unused, double *out_2811159133869323083);
void car_h_27(double *state, double *unused, double *out_3748522325808685059);
void car_H_27(double *state, double *unused, double *out_5772115456923299968);
void car_h_29(double *state, double *unused, double *out_1179564544112020693);
void car_H_29(double *state, double *unused, double *out_3087120800808482873);
void car_h_28(double *state, double *unused, double *out_4647760829336667808);
void car_H_28(double *state, double *unused, double *out_8169519817878013447);
void car_h_31(double *state, double *unused, double *out_2040228807206367765);
void car_H_31(double *state, double *unused, double *out_3437367236102674559);
void car_predict(double *in_x, double *in_P, double *in_Q, double dt);
void car_set_mass(double x);
void car_set_rotational_inertia(double x);
void car_set_center_to_front(double x);
void car_set_center_to_rear(double x);
void car_set_stiffness_front(double x);
void car_set_stiffness_rear(double x);
}