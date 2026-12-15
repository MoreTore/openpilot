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
void car_err_fun(double *nom_x, double *delta_x, double *out_4078307981276934831);
void car_inv_err_fun(double *nom_x, double *true_x, double *out_4979309399403266671);
void car_H_mod_fun(double *state, double *out_230125604765041968);
void car_f_fun(double *state, double dt, double *out_5124430349481743272);
void car_F_fun(double *state, double dt, double *out_3247168155662043151);
void car_h_25(double *state, double *unused, double *out_937783759770845238);
void car_H_25(double *state, double *unused, double *out_3753106254754533645);
void car_h_24(double *state, double *unused, double *out_6999214501237024037);
void car_H_24(double *state, double *unused, double *out_1580456655749034079);
void car_h_30(double *state, double *unused, double *out_7708618986121196174);
void car_H_30(double *state, double *unused, double *out_7776947477463401216);
void car_h_26(double *state, double *unused, double *out_2142517802060686309);
void car_H_26(double *state, double *unused, double *out_11602935880477421);
void car_h_27(double *state, double *unused, double *out_4063889507890000407);
void car_H_27(double *state, double *unused, double *out_1449003995810868664);
void car_h_29(double *state, double *unused, double *out_7925572984318502059);
void car_H_29(double *state, double *unused, double *out_264358731058682369);
void car_h_28(double *state, double *unused, double *out_2373441673154319447);
void car_H_28(double *state, double *unused, double *out_1699271540506643882);
void car_h_31(double *state, double *unused, double *out_512847632858037929);
void car_H_31(double *state, double *unused, double *out_3783752216631494073);
void car_predict(double *in_x, double *in_P, double *in_Q, double dt);
void car_set_mass(double x);
void car_set_rotational_inertia(double x);
void car_set_center_to_front(double x);
void car_set_center_to_rear(double x);
void car_set_stiffness_front(double x);
void car_set_stiffness_rear(double x);
}