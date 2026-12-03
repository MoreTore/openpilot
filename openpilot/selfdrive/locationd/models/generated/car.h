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
void car_err_fun(double *nom_x, double *delta_x, double *out_519884750691157351);
void car_inv_err_fun(double *nom_x, double *true_x, double *out_7943834142077091725);
void car_H_mod_fun(double *state, double *out_7008945044716920772);
void car_f_fun(double *state, double dt, double *out_4144487196729297115);
void car_F_fun(double *state, double dt, double *out_6623378841154955463);
void car_h_25(double *state, double *unused, double *out_8904278420040685317);
void car_H_25(double *state, double *unused, double *out_7914750390347265696);
void car_h_24(double *state, double *unused, double *out_486315093592446534);
void car_H_24(double *state, double *unused, double *out_5742100791341766130);
void car_h_30(double *state, double *unused, double *out_8747091751689556172);
void car_H_30(double *state, double *unused, double *out_8013660724855037293);
void car_h_26(double *state, double *unused, double *out_6662866270575662759);
void car_H_26(double *state, double *unused, double *out_7227467713601485319);
void car_h_27(double *state, double *unused, double *out_2505236902626836171);
void car_H_27(double *state, double *unused, double *out_5790066653671094076);
void car_h_29(double *state, double *unused, double *out_6142686430880858521);
void car_H_29(double *state, double *unused, double *out_7503429380540645109);
void car_h_28(double *state, double *unused, double *out_6476732269380004594);
void car_H_28(double *state, double *unused, double *out_5860915676099375933);
void car_h_31(double *state, double *unused, double *out_2771630427318515363);
void car_H_31(double *state, double *unused, double *out_3455318432850468667);
void car_predict(double *in_x, double *in_P, double *in_Q, double dt);
void car_set_mass(double x);
void car_set_rotational_inertia(double x);
void car_set_center_to_front(double x);
void car_set_center_to_rear(double x);
void car_set_stiffness_front(double x);
void car_set_stiffness_rear(double x);
}