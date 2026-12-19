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
void car_err_fun(double *nom_x, double *delta_x, double *out_6070429677349080038);
void car_inv_err_fun(double *nom_x, double *true_x, double *out_5254217444617454555);
void car_H_mod_fun(double *state, double *out_2753213587733790340);
void car_f_fun(double *state, double dt, double *out_1238221425877735545);
void car_F_fun(double *state, double dt, double *out_1531923848641777928);
void car_h_25(double *state, double *unused, double *out_605244668037095229);
void car_H_25(double *state, double *unused, double *out_7894430002407225818);
void car_h_24(double *state, double *unused, double *out_3852229374659559738);
void car_H_24(double *state, double *unused, double *out_7423972520363887094);
void car_h_30(double *state, double *unused, double *out_2055876060665978396);
void car_H_30(double *state, double *unused, double *out_7765091055263985748);
void car_h_26(double *state, double *unused, double *out_1360397228983091620);
void car_H_26(double *state, double *unused, double *out_8551284066517537722);
void car_h_27(double *state, double *unused, double *out_3547215364608230803);
void car_H_27(double *state, double *unused, double *out_5590327743463560837);
void car_h_29(double *state, double *unused, double *out_3223619861742120133);
void car_H_29(double *state, double *unused, double *out_8275322399578377932);
void car_h_28(double *state, double *unused, double *out_4585540572383090349);
void car_H_28(double *state, double *unused, double *out_8207791402565847433);
void car_h_31(double *state, double *unused, double *out_6308807353768057599);
void car_H_31(double *state, double *unused, double *out_7925075964284186246);
void car_predict(double *in_x, double *in_P, double *in_Q, double dt);
void car_set_mass(double x);
void car_set_rotational_inertia(double x);
void car_set_center_to_front(double x);
void car_set_center_to_rear(double x);
void car_set_stiffness_front(double x);
void car_set_stiffness_rear(double x);
}